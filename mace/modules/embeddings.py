from typing import Any, Dict, Optional

import torch
from torch import nn


class GenericJointEmbedding(nn.Module):
    """
    Simple concat‐fusion of any set of node‐ or graph‐level features
    with a base embedding.  All features are embedded (via Embedding or small MLP),
    then concatenated onto `species_emb`, passed through SiLU+Linear.
    """

    def __init__(
        self,
        *,
        base_dim: int,
        embedding_specs: Optional[Dict[str, Any]],
        out_dim: Optional[int] = None,
    ):
        super().__init__()
        self.base_dim = base_dim
        self.specs = dict(embedding_specs.items())
        self.out_dim = out_dim or base_dim

        # build one embedder per feature
        self.embedders = nn.ModuleDict()
        for name, spec in self.specs.items():
            E = spec["emb_dim"]
            use_bias = spec.get("use_bias", True)
            if spec["type"] == "categorical":
                self.embedders[name] = nn.Embedding(spec["num_classes"], E)
            elif spec["type"] == "continuous":
                self.embedders[name] = nn.Sequential(
                    nn.Linear(spec["in_dim"], E, bias=use_bias),
                    nn.SiLU(),
                    nn.Linear(E, E, bias=use_bias),
                )
            else:
                raise ValueError(f"Unknown type {spec['type']} for feature {name}")

        # build the single concat→SiLU→Linear head
        total_dim = sum(spec["emb_dim"] for spec in self.specs.values())
        self.project = nn.Sequential(
            nn.Linear(total_dim, self.out_dim, bias=False),
            nn.SiLU(),
        )

    def forward(
        self,
        batch: torch.Tensor,  # [N_nodes,] graph indices
        features: Dict[str, torch.Tensor],
    ) -> torch.Tensor:
        """
        features[name] is either [N_graphs, …] or [N_nodes, …]
        and we upsample any per‐graph ones via feat[batch].
        Returns: [N_nodes, out_dim]
        """
        embs = []
        for name, spec in self.specs.items():
            feat = features[name]
            if spec["per"] == "graph":
                feat = feat[batch].unsqueeze(-1)  # now [N_nodes, …]
            if spec["type"] == "categorical":
                feat = (feat + spec.get("offset", 0)).long().squeeze(-1)  # [N_nodes, 1]
            emb = self.embedders[name](feat)
            embs.append(emb)
        x = torch.cat(embs, dim=-1)
        return self.project(x)


class EdgeFiLM(nn.Module):
    def __init__(self, ctx_dim: int, edge_dim: int, hidden_dim: int = None):
        super().__init__()
        if hidden_dim is None:
            hidden_dim = 2 * edge_dim # default

        self.mlp = nn.Sequential(
            nn.Linear(ctx_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 2 * edge_dim),
        )

        self.mlp[-1].weight.data.zero_()
        self.mlp[-1].bias.data[:edge_dim] = 1.0   # gamma ≈ 1
        self.mlp[-1].bias.data[edge_dim:] = 0.0   # beta ≈ 0

    def forward(self, edge_vecs: torch.Tensor, 
                ctx: torch.Tensor, 
                edge_batch: torch.Tensor) -> torch.Tensor: 
        """
        edge_vecs:  [n_edges, edge_dim]
        ctx:        [n_graphs, ctx_dim]   e.g. total_charge, num_atoms, etc.
        edge_batch: [n_edges] with graph index for each edge
        """
        gamma_beta = self.mlp(ctx) 
        gamma, beta = torch.chunk(gamma_beta, 2, dim=-1)
        gamma_edges = gamma[edge_batch]
        beta_edges = beta[edge_batch]

        return gamma_edges * edge_vecs + beta_edges 


class NodeFiLM(nn.Module):
    def __init__(self, ctx_dim: int, node_dim: int, hidden_dim: int = None):
        super().__init__()
        self.node_dim = node_dim

        if hidden_dim is None:
            hidden_dim = 2 * node_dim # default

        self.mlp = nn.Sequential(
            nn.Linear(ctx_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 2 * node_dim),
        )

        with torch.no_grad():
            self.mlp[-1].weight.data.zero_()
            self.mlp[-1].bias.data[:hidden_dim] = 1.0   # gamma ≈ 1
            self.mlp[-1].bias.data[hidden_dim:] = 0.0   # beta ≈ 0

    def forward(self, node_vecs, ctx, node_batch):
        """
        node_vecs:  [n_nodes, C, D]
        ctx:        [n_graphs, ctx_dim]
        node_batch: [n_nodes]
        """
        n_nodes, C, D = node_vecs.shape

        # 1. Graph-level ctx -> FiLM params per graph
        gamma_beta = self.mlp(ctx)          # [n_graphs, 2*D]

        # 2. Expand to nodes via node_batch
        gamma_beta = gamma_beta[node_batch] # [n_nodes, 2*D]

        # 3. Split into gamma, beta
        gamma, beta = torch.chunk(gamma_beta, 2, dim=-1)  # both [n_nodes, D]

        # 4. Reshape for broadcasting along channel dimension C
        gamma = gamma.view(n_nodes, 1, D)   # [n_nodes, 1, D]
        beta  = beta.view(n_nodes, 1, D)    # [n_nodes, 1, D]

        # 5. Broadcast to [n_nodes, C, D]
        return gamma * node_vecs + beta