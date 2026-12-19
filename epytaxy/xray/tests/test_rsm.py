"""
Tests for ReciprocalSpaceMap.

The numbers for the two measured maps were produced by the code as it stood
before the 2026 refactor (commit f1cfdc9), so they pin the results down.
"""

import matplotlib.pyplot as plt
import numpy as np
import pytest
import xrayutilities as xu

from epytaxy.xray import ReciprocalSpaceMap
from epytaxy.xray.tests import synthetic


def make_rsm(filepath=None, ref=(0, 0, 2), substrate="STO", **kwargs):
    return ReciprocalSpaceMap(
        ref_hkl=ref,
        ip_hkl=(0, 1, 0),
        oop_hkl=(0, 0, 1),
        substrate_mat=substrate,
        filepath=filepath,
        **kwargs,
    )


def peak_q(rsm, i=0):
    """(qy, qz) of the most intense point in dataset `i`, as it is plotted."""
    n = np.argmax(rsm.data[i].ravel())
    return rsm.qy[i].ravel()[n], rsm.qz[i].ravel()[n]


@pytest.fixture(scope="module")
def ras(ras_rsm):
    return make_rsm(ras_rsm)


@pytest.fixture(scope="module")
def xrdml(xrdml_rsm):
    return make_rsm(xrdml_rsm, ref=(0, 0, 3))


# -- loading the substrate map --------------------------------------------------


def test_ras_substrate(ras):
    assert ras.omega[0].shape == ras.tt[0].shape == ras.data[0].shape == (181, 41)
    assert ras.filename == "P0142OP_RSM_002"
    assert ras.delta == pytest.approx((0.01418, 0.05336), abs=1e-5)
    assert ras.data[0].max() == pytest.approx(230275.073, abs=1e-3)


def test_xrdml_substrate(xrdml):
    assert xrdml.omega[0].shape == xrdml.tt[0].shape == xrdml.data[0].shape == (169, 108)
    assert xrdml.filename == "P0031bCL_RSM_003_phi_0"
    assert xrdml.delta == pytest.approx((0.02500, 0.03476), abs=1e-5)
    assert xrdml.data[0].max() == pytest.approx(1033.36773, abs=1e-5)


@pytest.mark.parametrize("name, order", [("ras", 2), ("xrdml", 3)])
def test_substrate_peak_sits_on_the_expected_reflection(name, order, request):
    """Alignment moves the strongest peak onto the substrate's (00l) position."""
    qy, qz = peak_q(request.getfixturevalue(name))
    assert qy == pytest.approx(0, abs=2e-3)
    assert qz == pytest.approx(order * 2 * np.pi / 3.905, abs=5e-3)


@pytest.mark.parametrize("fixture, order", [("ras_rsm", 2), ("xrdml_rsm", 3)])
def test_film_lands_on_the_substrate(fixture, order, request):
    """The same file loaded as substrate and film must give the same map."""
    path = request.getfixturevalue(fixture)
    rsm = make_rsm(path, ref=(0, 0, order))
    rsm.load_film(path)
    assert len(rsm.data) == 2
    np.testing.assert_array_equal(rsm.data[0], rsm.data[1])
    np.testing.assert_allclose(rsm.qy[0], rsm.qy[1])
    np.testing.assert_allclose(rsm.qz[0], rsm.qz[1])
    assert peak_q(rsm, 1) == pytest.approx(peak_q(rsm, 0))


def test_rasx_substrate_and_film(tmp_path):
    """A made-up .rasx map of a peak placed on STO (002)."""
    omega, two_theta = 22.5 + 0.05 * np.arange(21), 45.5 + 0.1 * np.arange(21)
    tt, om0 = np.meshgrid(two_theta, omega, indexing="ij")
    om = om0 + (tt - two_theta[0]) / 2
    counts = 1 + 1e4 * np.exp(
        -(((om - 23.3) / 0.05) ** 2) - ((tt - 46.5) / 0.1) ** 2
    )
    path = synthetic.write_rasx(
        tmp_path / "map.rasx", counts.T, two_theta[0], 0.1, omegas=omega
    )
    rsm = make_rsm(path)
    rsm.load_film(path)
    for i in (0, 1):
        assert peak_q(rsm, i) == pytest.approx((0, 4 * np.pi / 3.905), abs=0.01)

def test_empty_map_has_a_substrate_but_no_data():
    rsm = make_rsm()
    assert rsm.data == []
    assert rsm.substrate.a == pytest.approx(3.905)


# -- plotting ---------------------------------------------------------------------


def test_plotq(ras):
    fig, ax = ras.plotQ(40, 60, 3, 0, nlev=20)
    assert ax.figure is fig
    assert ax.get_xlabel() == "$q_{[010]}$"
    assert ax.get_ylabel() == "$q_{[001]}$"
    assert ras.gridder.data.shape == (40, 60)


def test_plotq_options(ras):
    fig, ax = plt.subplots()
    out = ras.plotQ(
        20, 20, 3, 0, fig=fig, ax=ax, nlev=5, show_title=True, axlabels="ipoop"
    )
    assert out == (fig, ax)
    assert ax.get_title() == "P0142OP_RSM_002"
    assert ax.get_xlabel() == "$q_{ip}$"


# -- substrates -----------------------------------------------------------------


@pytest.mark.parametrize(
    "name, d002",
    [
        ("STO", 1.9525),
        ("LAO", 1.8920),
        ("LSAT", 1.9333),
        ("YAO", 3.6850),
        ("DSO", 3.9515),
        ("TSO", 3.9585),
        ("GSO", 3.9660),
        ("SSO", 3.9825),
        ("NSO", 4.0015),
        ("LNO", 6.9316),
    ],
)
def test_substrate_plane_spacing(name, d002):
    assert make_rsm(substrate=name).substrate.planeDistance(0, 0, 2) == pytest.approx(
        d002, abs=1e-4
    )


def test_unknown_substrate():
    with pytest.raises(ValueError, match="Unknown substrate 'XYZ'.*DSO.*STO"):
        make_rsm(substrate="XYZ")


def test_own_crystal_as_substrate(xrdml_rsm, xrdml):
    crystal = xu.materials.Crystal("mine", xu.materials.SGLattice(221, 3.905))
    rsm = make_rsm(xrdml_rsm, ref=(0, 0, 3), substrate=crystal)
    assert rsm.delta == pytest.approx(xrdml.delta, abs=1e-6)
