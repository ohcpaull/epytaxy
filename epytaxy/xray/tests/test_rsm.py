"""
Tests for ReciprocalSpaceMap.

The numbers for the two measured maps were produced by the code as it stood
before the 2026 refactor (commit f1cfdc9), so they pin the results down.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest
import xrayutilities as xu

from epytaxy.xray import ReciprocalSpaceMap
from epytaxy.xray.rsm import _q_label
from epytaxy.xray.rsm_files import RSMData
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


def test_second_substrate_map_is_aligned_to_its_own_peak(ras_rsm, xrdml_rsm):
    rsm = make_rsm(xrdml_rsm, ref=(0, 0, 3))
    first = rsm.qz[0].copy()
    rsm.load_sub(ras_rsm)
    np.testing.assert_array_equal(rsm.qz[0], first)
    assert rsm.qz[1].shape == rsm.data[1].shape == (181, 41)


def test_fixed_offset(xrdml_rsm):
    assert make_rsm(xrdml_rsm, ref=(0, 0, 3), delta=(0.1, 0.2)).delta == (0.1, 0.2)


def test_realign_with_another_fit_range(xrdml_rsm, xrdml):
    rsm = make_rsm(xrdml_rsm, ref=(0, 0, 3), delta=(0.1, 0.2))
    p, (_, qy, qz) = rsm.align_sub_peak(frange=(0.05, 0.05))
    assert rsm.delta == pytest.approx(xrdml.delta, abs=2e-3)
    assert rsm.p is p
    np.testing.assert_array_equal(rsm.qy[0], qy)
    np.testing.assert_array_equal(rsm.qz[0], qz)


def test_verbose_prints_and_plots_the_alignment(xrdml_rsm, capsys):
    make_rsm(xrdml_rsm, ref=(0, 0, 3), verbose=True)
    assert "theoretical 2theta" in capsys.readouterr().out
    assert len(plt.get_fignums()) == 1


def test_film_needs_an_offset(ras_rsm):
    rsm = make_rsm()
    with pytest.raises(ValueError, match="Load the substrate first"):
        rsm.load_film(ras_rsm)
    assert rsm.data == []
    rsm.load_film(ras_rsm, delta=(0, 0))
    assert len(rsm.data) == 1


def test_path_objects_and_relative_paths(ras_rsm, monkeypatch):
    path = Path(ras_rsm)
    assert make_rsm(path).filename == "P0142OP_RSM_002"
    monkeypatch.chdir(path.parent)
    assert make_rsm(f"../{path.parent.name}/{path.name}").filename == "P0142OP_RSM_002"


def test_wavelength():
    assert make_rsm().hxrd.wavelength == pytest.approx(1.5398, abs=1e-4)
    assert make_rsm(wavelength="CuKa1").hxrd.wavelength == pytest.approx(1.54059, abs=1e-5)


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


def test_plotq_range_covers_every_map(xrdml_rsm):
    """The film here extends past the substrate map on both sides."""
    rsm = make_rsm(xrdml_rsm, ref=(0, 0, 3))
    rsm.omega.append(rsm.omega[0])
    rsm.data.append(rsm.data[0])
    for q in (rsm.qx, rsm.qy, rsm.qz):
        q.append(2 * q[0] - q[0].mean())
    rsm.plotQ(20, 20, 3, 0)
    for axis, q in ((rsm.gridder.xaxis, rsm.qy[1]), (rsm.gridder.yaxis, rsm.qz[1])):
        assert (axis[0], axis[-1]) == pytest.approx((q.min(), q.max()))


def test_plotq_in_plane_uses_qx(xrdml_rsm):
    rsm = make_rsm(xrdml_rsm, ref=(0, 0, 3))
    rsm.qx[0] = rsm.qz[0] - 4  # coplanar maps have qx = 0, so make up something
    rsm.plotQ(20, 20, 3, 0, in_plane=True)
    assert rsm.gridder.yaxis[0] == pytest.approx(rsm.qx[0].min())


def test_labels_have_bars_over_negative_indices():
    rsm = ReciprocalSpaceMap((1, 0, 3), (-1, 1, 0), (0, 0, 1), "STO")
    assert _q_label(rsm.iHKL) == r"$q_{[\bar{1}10]}$"


def test_plot2d_on_given_axes(ras):
    fig, ax = plt.subplots()
    assert ras.plot2d(ax=ax, levels=5) is ax
    assert ax.get_xlabel() == r"$\omega$"


# -- peak fitting and export ------------------------------------------------------

PEAK = dict(centre=(0.10, 3.20), sigma=(0.02, 0.03), amplitude=500.0, background=2.0)


@pytest.fixture
def gaussian_map():
    """A map with one Gaussian peak at known coordinates, and a brighter one outside."""
    y, z = np.meshgrid(np.linspace(-0.3, 0.3, 61), np.linspace(3, 3.6, 61))

    def gauss(centre, sigma, amplitude):
        return amplitude * np.exp(
            -(((y - centre[0]) / sigma[0]) ** 2 + ((z - centre[1]) / sigma[1]) ** 2) / 2
        )

    intensity = (
        PEAK["background"]
        + gauss(PEAK["centre"], PEAK["sigma"], PEAK["amplitude"])
        + gauss((-0.2, 3.5), (0.02, 0.02), 5000)
    )
    rsm = make_rsm()
    rsm._add(RSMData(y, z, intensity, q=(np.zeros_like(y), y, z)))
    return rsm


def check_fit(ax, rsm, result):
    contours, p, cov = result
    assert contours.axes is ax
    assert p[:2] == pytest.approx(PEAK["centre"], abs=1e-4)
    assert np.abs(p[2:4]) == pytest.approx(PEAK["sigma"], rel=1e-2)
    assert p[4] == pytest.approx(PEAK["amplitude"], rel=1e-2)
    assert p[5] == pytest.approx(PEAK["background"], abs=0.1)
    assert cov.shape == (7, 7)
    assert rsm.p is p
    assert ax.get_xlim() == (0.0, 0.2)  # the zoom is left alone


def test_fit_visible_peak_in_q(gaussian_map):
    _, ax = gaussian_map.plotQ(61, 61, 4, 0)
    ax.set(xlim=(0.0, 0.2), ylim=(3.05, 3.35))
    check_fit(ax, gaussian_map, gaussian_map.fit_zoom_Qpeak(ax))


def test_fit_visible_peak_in_angles(gaussian_map):
    """The fit does not care about units, so the same map serves as angles."""
    ax = gaussian_map.plot2d()
    ax.set(xlim=(0.0, 0.2), ylim=(3.05, 3.35))
    check_fit(ax, gaussian_map, gaussian_map.fit_zoom_peak(ax))


def test_fit_measured_substrate_peak(xrdml):
    """The brightest peak of the plotted map is the aligned substrate."""
    _, ax = xrdml.plotQ(120, 120, 4, 0)
    qz = 3 * 2 * np.pi / 3.905
    ax.set(xlim=(-0.05, 0.05), ylim=(qz - 0.05, qz + 0.05))
    _, p, _ = xrdml.fit_zoom_Qpeak(ax)
    assert p[:2] == pytest.approx((0, qz), abs=2e-3)


def test_fit_needs_a_plot_and_some_points(gaussian_map):
    ax = gaussian_map.plot2d()
    with pytest.raises(ValueError, match="Call plotQ first"):
        gaussian_map.fit_zoom_Qpeak(ax)
    ax.set(xlim=(0.1, 0.1001), ylim=(3.2, 3.2001))
    with pytest.raises(ValueError, match="Too few points"):
        gaussian_map.fit_zoom_peak(ax)


def test_to_csv(ras, tmp_path, monkeypatch):
    ras.to_csv(tmp_path / "map.csv")
    with open(tmp_path / "map.csv") as f:
        assert f.readline().strip() == "omega,two_theta,intensity"
    columns = np.loadtxt(tmp_path / "map.csv", delimiter=",", skiprows=1).T
    for column, original in zip(columns, (ras.omega, ras.tt, ras.data)):
        np.testing.assert_allclose(column, original[0].ravel())

    monkeypatch.chdir(tmp_path)
    ras.to_csv()
    assert (tmp_path / "P0142OP_RSM_002_CSVoutput.csv").exists()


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
