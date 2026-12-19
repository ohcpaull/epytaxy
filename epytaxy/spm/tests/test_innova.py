"""
Tests for the Bruker Innova ``.flt`` reader.

There is no ``.flt`` file in the repository, so these build one: the format is a
plain-text ``key=value`` header followed by ``float32`` pixel data starting at
the byte offset given by the ``data_offset`` entry.
"""

import numpy as np
import pytest
from numpy.testing import assert_allclose

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from epytaxy.spm import Innova, load_spm

HEADER_LINES = [
    "[Info]",
    "program=SPMLab",
    "version=7.00",
    "[Data]",
    "type=Image",
    "creationtime=2021-03-04 11:22:33",
    "dataname=Height",
    "dataID=0",
    "scan_range_X=5 um",
    "scan_range_Y=2.5 um",
    "offsetX=0 um",
    "offsetY=0 um",
    "rotation=0 deg",
    "scan_rate=1 Hz",
    "resolutionX=8",
    "resolutionY=4",
    "scan_direction=Down",
    "z_transfer_coeff=0.5 um/V",
    "leveling=Line",
    "mode=Contact",
    "setpoint=1.5",
]


def write_flt(path, data, header_lines=HEADER_LINES, offset=None):
    """Write a synthetic Innova ``.flt`` file and return its path."""
    lines = list(header_lines)
    # data_offset has to be in the header, and its own value changes the header
    # length, so pad the header out to a fixed offset.
    body = ("\r\n".join(lines) + "\r\ndata_offset=%d\r\n") % 0
    offset = offset or (len(body.encode()) + 64)
    header = ("\r\n".join(lines) + f"\r\ndata_offset={offset}\r\n").encode()
    padding = b"\x00" * (offset - len(header))

    with open(path, "wb") as handle:
        handle.write(header)
        handle.write(padding)
        handle.write(np.asarray(data, dtype="float32").tobytes())
    return path


@pytest.fixture
def flt(tmp_path):
    # A ramp in volts; the file says 0.5 um per volt.
    volts = np.arange(32, dtype="float32").reshape(4, 8) / 32.0
    path = write_flt(tmp_path / "scan.flt", volts)
    return path, volts


def test_innova_reads_metadata(flt):
    path, _ = flt
    scan = Innova(path)

    assert scan.metadata["program"] == "SPMLab"
    assert scan.metadata["resolutionX"] == 8
    assert scan.metadata["resolutionY"] == 4
    assert scan.metadata["dataname"] == "Height"
    # values carrying a unit are split out
    assert scan.metadata["scan_range_X_value"] == pytest.approx(5.0)
    assert scan.metadata["scan_range_X_unit"] == "um"


def test_innova_data_is_in_metres(flt):
    path, volts = flt
    scan = Innova(path)

    assert scan.data.shape == (4, 8)
    # 0.5 um/V, so the data is volts * 0.5e-6 metres
    assert_allclose(scan.data, volts * 0.5e-6, rtol=1e-6)
    assert scan["Topography"].display_units == "nm"
    assert_allclose(scan["Topography"].display, volts * 500.0, rtol=1e-6)


def test_innova_scan_size(flt):
    path, _ = flt
    scan = Innova(path)

    assert scan.x_size == pytest.approx(5e-6)
    assert scan.y_size == pytest.approx(2.5e-6)
    assert scan.pos_max == pytest.approx(5.0)
    assert (scan.n_rows, scan.n_cols) == (4, 8)


def test_innova_header_order_does_not_matter(tmp_path):
    """
    Nanoscope reorders the header when it re-saves a file.

    The original reader read the header by line position and produced garbage
    (or raised) for such files.
    """
    shuffled = list(reversed(HEADER_LINES))
    volts = np.ones((4, 8), dtype="float32")
    path = write_flt(tmp_path / "shuffled.flt", volts, header_lines=shuffled)

    scan = Innova(path)
    assert scan.data.shape == (4, 8)
    assert scan.metadata["dataname"] == "Height"
    assert scan.x_size == pytest.approx(5e-6)


def test_innova_inherits_the_scan_api(flt):
    path, _ = flt
    scan = Innova(path)

    # methods from SPMScan are available through the wrapped scan
    assert scan.keys() == ["Topography"]
    assert scan.roughness()["Rq"] > 0
    low, high = scan.get_map_range(method="minmax")
    assert low < high

    fig, ax, im = scan.plot(zrange=(low, high))
    assert im.get_array().shape == (4, 8)
    plt.close(fig)

    fig, ax, im = scan.plot()  # the auto z-range path
    plt.close(fig)

    assert "Innova" in repr(scan)
    assert "Topography" in str(scan)


def test_innova_fft_and_level(flt):
    path, _ = flt
    scan = Innova(path)

    assert scan.fft("Topography").key == "FFT_Topography"
    levelled = scan.level("Topography", order=1)
    # the synthetic data is an exact plane, so levelling flattens it to within
    # floating point noise
    assert np.abs(levelled.data).max() < 1e-6 * np.ptp(scan.data)


def test_load_spm_dispatches_to_innova(flt):
    path, _ = flt
    assert isinstance(load_spm(path), Innova)


def test_innova_without_data_offset(tmp_path):
    path = tmp_path / "bad.flt"
    path.write_bytes(b"[Info]\r\nprogram=SPMLab\r\n" + b"\x00" * 16)
    with pytest.raises(ValueError, match="no 'data_offset' entry"):
        Innova(path)


def test_innova_truncated_data(tmp_path):
    volts = np.ones(4, dtype="float32")  # 4 points, header claims 8 x 4
    path = write_flt(tmp_path / "short.flt", volts)
    with pytest.raises(ValueError, match="expected 32"):
        Innova(path)
