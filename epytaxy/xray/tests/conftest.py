from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import pytest

matplotlib.use("Agg")

DATA_DIR = Path(__file__).parents[3] / "XRD analysis" / "data"


def sample_file(name):
    """Path of one of the measured files kept in the repository."""
    path = DATA_DIR / name
    if not path.exists():
        pytest.skip(f"{path} is not available")
    return path.as_posix()


@pytest.fixture(scope="session")
def ras_rsm():
    """2theta-omega vs omega map around STO (002), Rigaku .ras."""
    return sample_file("P0142OP_RSM_002.ras")


@pytest.fixture(scope="session")
def xrdml_rsm():
    """Map around STO (003), PANalytical .xrdml."""
    return sample_file("P0031bCL_RSM_003_phi_0.xrdml")


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")
