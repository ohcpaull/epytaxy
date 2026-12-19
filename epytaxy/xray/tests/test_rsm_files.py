"""Tests for the reciprocal space map readers."""

import numpy as np
import pytest

from epytaxy.xray.rsm_files import RSMData, read_rsm
from epytaxy.xray.tests import synthetic

OMEGA = 23.0 + 0.1 * np.arange(5)  # one line scan for each
TWO_THETA = 46.0 + 0.2 * np.arange(7)  # points along each line scan
COUNTS = 10 + np.arange(35.0).reshape(7, 5)


@pytest.fixture
def write_rasx(tmp_path):
    def write(scan_axis):
        return synthetic.write_rasx(
            tmp_path / "map.rasx",
            COUNTS.T,
            TWO_THETA[0],
            0.2,
            omegas=OMEGA,
            scan_axis=scan_axis,
            speed=2.0,
        )

    return write


def test_ras_layout(ras_rsm):
    """Rows follow the line scan; omega moves with 2theta at half the speed."""
    scan = read_rsm(ras_rsm)
    assert scan.intensity.shape == (181, 41)
    np.testing.assert_allclose(scan.two_theta[:, 0], 41 + 0.05 * np.arange(181))
    np.testing.assert_allclose(np.ptp(scan.two_theta, axis=1), 0)
    np.testing.assert_allclose(np.diff(scan.omega, axis=0), 0.025)
    assert scan.metadata["scan_axis"] == "TwoThetaOmega"


def test_xrdml_layout(xrdml_rsm):
    scan = read_rsm(xrdml_rsm)
    assert scan.intensity.shape == (169, 108)
    assert np.all(np.diff(scan.two_theta, axis=0) > 0)


def test_rasx_coupled_scan(write_rasx):
    scan = read_rsm(write_rasx("TwoThetaOmega"))
    np.testing.assert_allclose(scan.two_theta, np.tile(TWO_THETA, (5, 1)).T)
    np.testing.assert_allclose(scan.omega[0], OMEGA)
    np.testing.assert_allclose(np.diff(scan.omega, axis=0), 0.1)
    # divided by the duration of a line scan: 7 points * 0.2 deg / (2 deg/min)
    np.testing.assert_allclose(scan.intensity, COUNTS / 0.7)


def test_rasx_detector_scan(write_rasx):
    """Omega stands still if only the detector moves."""
    scan = read_rsm(write_rasx("TwoTheta"))
    np.testing.assert_allclose(scan.omega, np.tile(OMEGA, (7, 1)))
    np.testing.assert_allclose(scan.intensity, COUNTS / 0.7)


def test_omega_line_scans_are_refused(write_rasx):
    with pytest.raises(ValueError, match="series of omega scans"):
        read_rsm(write_rasx("Omega"))


def test_rasx_without_a_map(tmp_path):
    path = synthetic.write_rasx(tmp_path / "line.rasx", COUNTS[0], 46.0, 0.2)
    with pytest.raises(ValueError, match="does not contain a reciprocal space map"):
        read_rsm(path)


def test_text_layout_and_q(tmp_path):
    path = synthetic.write_rsm_text(
        tmp_path / "map.txt", OMEGA, TWO_THETA, COUNTS, origin=1
    )
    scan = read_rsm(path)
    np.testing.assert_allclose(scan.omega, np.tile(OMEGA, (7, 1)))
    np.testing.assert_allclose(scan.intensity, COUNTS)
    assert scan.metadata["axis type"] == ["Omega", "TwoTheta"]
    _, qy, qz = scan.q
    np.testing.assert_allclose(
        np.hypot(qy, qz), 4 * np.pi / 1.54 * np.sin(np.radians(scan.two_theta / 2))
    )


def test_unsupported_extension():
    with pytest.raises(ValueError, match="Supported file types: .ras, .rasx"):
        read_rsm("map.csv")


def test_mismatched_arrays_are_refused():
    with pytest.raises(ValueError, match="same shape"):
        RSMData(COUNTS.T, COUNTS, COUNTS)
