"""Tests for the X-ray file readers. See `synthetic.py` for the made-up formats."""

import datetime
import io
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest
from matplotlib.backend_bases import MouseEvent

import epytaxy.xray
from epytaxy.xray import BRMLFile, RigakuFileRASX, ras_file, xrdml_file, xrd
from epytaxy.xray.tests import synthetic
from epytaxy.xray.tests.conftest import sample_file

COUNTS = np.arange(1.0, 8.0)


def test_import_has_no_side_effects():
    """Importing must not change plot settings, and must not need Tk."""
    code = (
        "import sys, matplotlib as mpl; mpl.use('Agg'); before = dict(mpl.rcParams)\n"
        "import epytaxy.xray\n"
        "assert dict(mpl.rcParams) == before, 'rcParams changed'\n"
        "assert 'tkinter' not in sys.modules, 'tkinter imported'\n"
    )
    subprocess.run([sys.executable, "-W", "ignore", "-c", code], check=True)


def test_old_module_still_exports_everything():
    for name in ("ReciprocalSpaceMap", "RigakuFileRASX", "BRMLFile", "ras_file"):
        assert getattr(xrd, name) is getattr(epytaxy.xray, name)


# -- 1D scans ---------------------------------------------------------------------


def test_ras_file():
    d = ras_file(sample_file("P0142OP_2theta_15-115deg_83mins.ras"))
    assert d["scan_axis"] == "TwoThetaOmega"
    assert len(d["2theta"]) == len(d["counts"]) == d["length"]
    assert d["2theta"][0] == pytest.approx(15)
    assert d["2theta"][-1] == pytest.approx(115)


def test_xrdml_file():
    d = xrdml_file(sample_file("P0137cOP_BFO10k_STO100_2theta.xrdml"))
    assert len(d["2Theta"]) == len(d["detector"])


def test_brml_file(tmp_path):
    two_theta = 40 + 0.1 * np.arange(7)
    path = synthetic.write_brml(tmp_path / "s.brml", two_theta, two_theta / 2, COUNTS)
    f = BRMLFile(path)
    np.testing.assert_allclose(f.two_theta, two_theta)
    np.testing.assert_allclose(f.omega, two_theta / 2)
    np.testing.assert_allclose(f.counts, COUNTS)
    assert f.fixed_params == {"Phi": "12.5"}


# -- Rigaku .rasx -------------------------------------------------------------------


@pytest.fixture
def rasx(tmp_path):
    return synthetic.write_rasx(
        tmp_path / "s.rasx", [COUNTS, COUNTS[::-1]], 40.0, 0.1, attenuation=2.0
    )


def test_rasx_scan_contents(rasx):
    f = RigakuFileRASX(rasx)
    assert len(f.scans) == 2
    scan = f.scans[0]
    assert scan.metadata["sample_name"] == "sample"
    assert scan.metadata["data_type"] == "RAS_2D"
    assert scan.scan_information["axis"] == "TwoThetaOmega"
    assert scan.scan_information["unequally_spaced"] is False
    assert scan.scan_information["start_time"] == datetime.datetime(2024, 1, 2, 3, 4, 5)
    assert scan.hardware.goniometer == "SmartLab"
    assert scan.axes["Omega"].state == "Fixed"
    np.testing.assert_allclose(scan.x(), 40 + 0.1 * np.arange(7))
    np.testing.assert_allclose(scan.y(), COUNTS)
    np.testing.assert_allclose(scan.y(xlim=(40.15, 40.35)), COUNTS[2:4])


def test_rasx_accepts_path_and_bytes(rasx):
    for source in (Path(rasx), io.BytesIO(Path(rasx).read_bytes())):
        np.testing.assert_allclose(RigakuFileRASX(source).scans[0].y(), COUNTS)
    with pytest.raises(TypeError):
        RigakuFileRASX(3)


def test_rasx_rsm_metadata(tmp_path):
    path = synthetic.write_rasx(
        tmp_path / "r.rasx", [COUNTS, COUNTS], 40.0, 0.1, omegas=[20.0, 20.5]
    )
    f = RigakuFileRASX(path)
    assert f.rsm_metadata["step_axis_name"] == "Omega"
    assert f.rsm_metadata["scan_relative"] is False
    assert f.rsm_metadata["step_relative"] is True
    assert [s.axes["Omega"].position for s in f.scans] == [20.0, 20.5]


def test_rasx_summary(rasx):
    title, header, *rows = str(RigakuFileRASX(rasx)).splitlines()
    assert title == "Rigaku RASX File: s.rasx"
    assert header.split() == ["Scan", "#", "Comment", "Scan", "Axis"]
    assert [row.split() for row in rows] == [
        [str(i), "a", "comment", "TwoThetaOmega"] for i in (0, 1)
    ]


def test_rasx_missing_entry_is_named(rasx, tmp_path):
    broken = tmp_path / "broken.rasx"
    with zipfile.ZipFile(rasx) as old, zipfile.ZipFile(broken, "w") as new:
        for name in old.namelist():
            new.writestr(name, old.read(name).replace(b"Speed>", b"Velocity>"))
    with pytest.raises(ValueError, match="no entry for 'speed'"):
        RigakuFileRASX(broken)


@pytest.fixture
def sample_map(tmp_path):
    """A map of 2 x 2 points, of which the first three have been measured."""
    points = [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0)]
    path = synthetic.write_rasx_map(tmp_path / "map.rasx", points)
    scans = tmp_path / "scans"
    scans.mkdir()
    for i, (x, y) in enumerate(points[:3]):
        synthetic.write_rasx(
            scans / f"m_{i}.rasx",
            COUNTS * (i + 1),
            40.0,
            0.1,
            positions={"X": x, "Y": y},
            head="XY-4inch",
        )
    f = RigakuFileRASX(path)
    f.load_map_scans(scans)
    return f


def test_rasx_sample_map(sample_map):
    points = sample_map.map.sampling_points
    assert [p["masked"] for p in points] == [False, False, False, True]
    assert [p["executed"] for p in points] == [False, True, True, True]
    np.testing.assert_allclose(points[2]["scan"].y(), COUNTS * 3)
    assert str(sample_map).endswith("Sample map of 4 points")


def test_rasx_plot_over_image(sample_map):
    """Any key can be plotted, and points without a value are left blank."""
    for point in sample_map.map.sampling_points[:3]:
        point["total"] = point["scan"].y().sum()
    _, ax = sample_map.map.plot_over_image("total")
    assert ax.images[0].get_extent() == [-1.0, 1.0, -0.8, 0.8]
    z = sample_map.map.masked_map["z"]
    np.testing.assert_allclose(z.compressed(), COUNTS.sum() * np.array([1, 2, 3]))
    np.testing.assert_array_equal(z.mask, [[False, False], [False, True]])

def test_plotkb_lines_follow_the_cursor(rasx):
    fig, ax = RigakuFileRASX(rasx).plotkb()
    fig.canvas.draw()
    x, y = ax.transData.transform((40.3, 3.0))
    MouseEvent("motion_notify_event", fig.canvas, x, y)._process()
    k_alpha1, k_alpha2 = (line.get_xdata()[0] for line in ax.lines[1:3])
    assert k_alpha1 == pytest.approx(40.3)
    # Bragg's law: the same planes, seen with the K-alpha2 wavelength
    expected = 2 * np.degrees(np.arcsin(1.544414 / 1.540593 * np.sin(np.radians(40.3 / 2))))
    assert k_alpha2 == pytest.approx(expected)
