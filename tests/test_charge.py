import numpy as np
import torch
import pytest
from mace.tools import AtomicNumberTable, torch_geometric
from mace import data, tools



def _make_config(total_charge=-2):
    return data.Configuration(
        atomic_numbers=np.array([8, 1, 1]),  # Example: H2O molecule
        positions=np.array([[0.0, 0.0, 0.0],
                            [0.0, 0.757, 0.587],
                            [0.0, -0.757, 0.587]]),
        properties={
            "energy": -1.5,
            "forces": np.array([[0.0, 0.0, 0.0],
                                [0.1, 0.2, 0.3],
                                [-0.1, -0.2, -0.3]]),
            "total_charge": int(total_charge)
        }
    )

@pytest.fixture
def z_table():
    return tools.AtomicNumberTable([1,8])

def test_total_charge_present_in_atomicdata(z_table=z_table()):
    cfg = _make_config(total_charge=1)
    ad = data.AtomicData.from_configuration(cfg, z_table, cutoff=3.0)
    assert "charge" in ad
    tc = ad["charge"]
    assert isinstance(tc, torch.Tensor)
    assert tc.shape == (1,)
    assert torch.isfinite(tc).all()
    assert torch.allclose(tc, torch.tensor([1.0]), dtype=tc.dtype)

def test_total_charge_batches_correctly(z_table):
    cfg1 = _make_config(total_charge=-2.0)
    cfg2 = _make_config(total_charge=-1.0)
    ad1 = data.AtomicData.from_config(cfg1, z_table=z_table, cutoff=3.0)
    ad2 = data.AtomicData.from_config(cfg2, z_table=z_table, cutoff=3.0)

    loader = torch_geometric.dataloader.DataLoader(
        dataset=[ad1, ad2], batch_size=2, shuffle=False, drop_last=False
    )
    batch = next(iter(loader))
    assert "total_charge" in batch
    # After batching, structure-wise scalars should be (batch_size,)
    assert batch["total_charge"].shape == (2,)
    assert torch.allclose(batch["total_charge"],
                          torch.tensor([-2.0, -1.0], dtype=batch["total_charge"].dtype))

def test_per_atom_charges_can_coexist(z_table):
    cfg = data.Configuration(
        atomic_numbers=np.array([8, 1, 1]),
        positions=np.zeros((3, 3)),
        properties={
            "energy": 0.0,
            "forces": np.zeros((3, 3)),
            "total_charge": -2.0,
            "charges": np.array([-1.0, +1.0, 0.0], dtype=float),
        },
        property_weights={"energy": 1.0, "forces": 1.0},
    )
    ad = data.AtomicData.from_config(cfg, z_table=z_table, cutoff=3.0)
    assert "total_charge" in ad and "charges" in ad
    assert ad["total_charge"].shape == (1,)
    assert ad["charges"].shape[0] == 3


def test_missing_total_charge_raises(z_table):
    cfg = data.Configuration(
        atomic_numbers=np.array([8, 1, 1]),
        positions=np.zeros((3, 3)),
        properties={"energy": 0.0, "forces": np.zeros((3, 3))},
        property_weights={"energy": 1.0, "forces": 1.0},
    )
    with pytest.raises(KeyError):
        data.AtomicData.from_config(cfg, z_table=z_table, cutoff=3.0)

