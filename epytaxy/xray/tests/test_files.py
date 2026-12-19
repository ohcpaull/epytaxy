"""Tests for the X-ray file readers. See `synthetic.py` for the made-up formats."""

import datetime
import io
from pathlib import Path

import numpy as np
import pytest

from epytaxy.xray.tests import synthetic
from epytaxy.xray.tests.conftest import sample_file
from epytaxy.xray.xrd import BRMLFile, RigakuFileRASX, ras_file, xrdml_file

COUNTS = np.arange(1.0, 8.0)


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


def test_rasx_sample_map(tmp_path):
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
    assert [p["masked"] for p in f.map.sampling_points] == [False, False, False, True]
    np.testing.assert_allclose(f.map.sampling_points[2]["scan"].y(), COUNTS * 3)
