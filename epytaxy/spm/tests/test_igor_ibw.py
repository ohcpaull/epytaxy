"""
Tests for :mod:`epytaxy.spm.igor_ibw`.

There is no ``.ibw`` file in the repository and :mod:`igor2` cannot write one
(``igor2.binarywave.save`` raises ``NotImplementedError``), so the array
handling is checked against a stub built to the exact shape ``igor2`` returns.
The note and label parsing is exercised directly with realistic input taken from
an Asylum Cypher file.
"""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from epytaxy.spm import channel_labels, is_ibw_file, parse_note
from epytaxy.spm import igor_ibw
from epytaxy.spm.scanningprobe import _asylum_scan_size, _build_channels

# An abbreviated Asylum note: CR separated "key: value" pairs.
NOTE = (
    b"ScanSize: 1e-05\r"
    b"FastScanSize: 1e-05\r"
    b"SlowScanSize: 5e-06\r"
    b"ScanPoints: 256\r"
    b"ScanLines: 128\r"
    b"ImagingMode: PFM Mode\r"
    b"DualACMode: 1\r"
    b"DriveFrequency: 382730\r"
    b"ScanRate: 1.5024\r"
    b"MicroscopeModel: Cypher\r"
    b"VerDate: NaN\r"
    b"a line with no colon\r"
    b"Date: 2020-10-22\r"
)


def make_wave(labels, data, note=NOTE):
    """A stand-in for the dict :func:`igor2.binarywave.load` returns."""
    return {
        "version": 5,
        "wave": {
            "wData": data,
            "note": note,
            # igor2 returns one list of labels per dimension; the leading empty
            # entry is how a real Asylum file looks.
            "labels": [[], [], [b""] + [label.encode() for label in labels], [], []],
            "wave_header": {
                "bname": b"P0125OP0000",
                "creationDate": 3373459566,
                "modDate": 3686246887,
            },
        },
    }


@pytest.fixture
def stub_loader(monkeypatch):
    """Make :func:`read_ibw` read a wave dict instead of a file."""

    def install(wave):
        monkeypatch.setattr(igor_ibw, "_load_igor", lambda path: wave)

    return install


# ----------------------------------------------------------------------
# note parsing
# ----------------------------------------------------------------------
def test_parse_note_coerces_types():
    parameters = parse_note(make_wave([], None)["wave"])

    assert parameters["ScanPoints"] == 256
    assert isinstance(parameters["ScanPoints"], int)
    assert parameters["ScanRate"] == pytest.approx(1.5024)
    assert parameters["FastScanSize"] == pytest.approx(1e-5)
    assert parameters["ImagingMode"] == "PFM Mode"
    assert parameters["Date"] == "2020-10-22"


def test_parse_note_keeps_nan_and_skips_junk():
    parameters = parse_note(make_wave([], None)["wave"])
    assert np.isnan(parameters["VerDate"])
    assert "a line with no colon" not in parameters


def test_parse_note_includes_the_wave_header():
    parameters = parse_note(make_wave([], None)["wave"])
    assert parameters["bname"] == "P0125OP0000"
    assert parameters["creationDate"] == 3373459566


def test_parse_note_handles_latin1():
    """Older AR software writes notes that are not valid UTF-8."""
    wave = make_wave([], None, note="Comment: 50 \xb5m tip\rScanPoints: 4\r".encode(
        "ISO-8859-1"
    ))["wave"]
    parameters = parse_note(wave)
    assert parameters["ScanPoints"] == 4
    assert "tip" in parameters["Comment"]


def test_parse_note_of_an_empty_note():
    assert parse_note({"note": b""}) == {}


# ----------------------------------------------------------------------
# label parsing
# ----------------------------------------------------------------------
def test_channel_labels_drops_empty_entries():
    wave = make_wave(["HeightRetrace", "Amplitude1Retrace"], None)["wave"]
    assert channel_labels(wave) == ["HeightRetrace", "Amplitude1Retrace"]


def test_channel_labels_trims_a_trailing_tail():
    wave = make_wave(["HeightRetraceXX"], None)["wave"]
    assert channel_labels(wave) == ["HeightRetrace"]


def test_is_ibw_file():
    assert is_ibw_file("scan.ibw")
    assert is_ibw_file("SCAN.IBW")
    assert not is_ibw_file("scan.h5")


# ----------------------------------------------------------------------
# read_ibw
# ----------------------------------------------------------------------
def test_read_ibw_image_orientation(stub_loader):
    """
    ``wData`` is stored ``[X, Y, channel]`` and must come back as ``[Y, X]``.

    A non-square image with a marker at a known place catches a transpose.
    """
    data = np.zeros((256, 128, 2), dtype=np.float32)  # [X, Y, channel]
    data[200, 30, 0] = 1.0  # x = 200, y = 30
    data[:, :, 1] = 7.0
    stub_loader(make_wave(["HeightRetrace", "Phase1Retrace"], data))

    channels, metadata, kind = igor_ibw.read_ibw("stub.ibw")

    assert kind == "image"
    assert list(channels) == ["HeightRetrace", "Phase1Retrace"]
    height = channels["HeightRetrace"]
    assert height.shape == (128, 256)  # [Y, X] = [rows, cols]
    assert height[30, 200] == 1.0
    assert height.sum() == 1.0
    assert_allclose(channels["Phase1Retrace"], 7.0)
    assert metadata["ScanPoints"] == 256


def test_read_ibw_force_curve(stub_loader):
    data = np.arange(20, dtype=np.float32).reshape(10, 2)  # [Z, channel]
    stub_loader(make_wave(["ZSnsr", "Defl"], data))

    channels, _, kind = igor_ibw.read_ibw("stub.ibw")

    assert kind == "force"
    assert channels["ZSnsr"].shape == (10,)
    assert_allclose(channels["ZSnsr"], data[:, 0])


def test_read_ibw_drops_a_leading_null_label(stub_loader):
    """Older AR software writes one label more than there are channels."""
    data = np.zeros((8, 8, 2), dtype=np.float32)
    wave = make_wave(["Bogus", "HeightRetrace", "Phase1Retrace"], data)
    stub_loader(wave)

    channels, _, _ = igor_ibw.read_ibw("stub.ibw")
    assert list(channels) == ["HeightRetrace", "Phase1Retrace"]


def test_read_ibw_pads_missing_labels(stub_loader):
    """An unlabelled channel is kept under a placeholder name, not dropped."""
    data = np.zeros((8, 8, 3), dtype=np.float32)
    stub_loader(make_wave(["HeightRetrace"], data))

    channels, _, _ = igor_ibw.read_ibw("stub.ibw")
    assert list(channels) == ["HeightRetrace", "Channel_1", "Channel_2"]


def test_read_ibw_rejects_a_bad_shape(stub_loader):
    stub_loader(make_wave(["HeightRetrace"], np.zeros(8, dtype=np.float32)))
    with pytest.raises(ValueError, match="unexpected wave shape"):
        igor_ibw.read_ibw("stub.ibw")


# ----------------------------------------------------------------------
# how a read feeds into a scan
# ----------------------------------------------------------------------
def test_build_channels_keys_and_units(stub_loader):
    data = np.zeros((8, 8, 4), dtype=np.float32)
    stub_loader(
        make_wave(
            ["HeightRetrace", "Amplitude1Retrace", "Phase1Retrace", "Amplitude2Retrace"],
            data,
        )
    )
    raw, _, _ = igor_ibw.read_ibw("stub.ibw")
    channels = _build_channels(raw)

    assert list(channels) == ["Topography", "Amplitude_1", "Phase_1", "Amplitude_2"]
    assert channels["Amplitude_2"].harmonic == 2
    assert channels["Phase_1"].display_units == "deg"
    assert channels["Topography"].display_units == "nm"


def test_build_channels_keeps_both_scan_directions(stub_loader):
    data = np.zeros((8, 8, 2), dtype=np.float32)
    data[:, :, 1] = 1.0
    stub_loader(make_wave(["HeightRetrace", "HeightTrace"], data))
    raw, _, _ = igor_ibw.read_ibw("stub.ibw")
    channels = _build_channels(raw)

    assert list(channels) == ["Topography", "Topography_Trace"]
    assert channels["Topography"].direction == "Retrace"
    assert channels["Topography_Trace"].direction == "Trace"
    # nothing was overwritten
    assert channels["Topography"].data.sum() == 0.0
    assert channels["Topography_Trace"].data.sum() == 64.0


def test_scan_size_prefers_the_per_axis_entries():
    metadata = parse_note(make_wave([], None)["wave"])
    assert _asylum_scan_size(metadata) == (1e-5, 5e-6)


def test_scan_size_falls_back_to_scansize():
    assert _asylum_scan_size({"ScanSize": 2e-5}) == (2e-5, 2e-5)


def test_scan_size_ignores_junk_values():
    assert _asylum_scan_size({"ScanSize": "NaN", "FastScanSize": 0}) == (None, None)


def test_read_ibw_without_igor2(monkeypatch):
    """The error message should say what to install."""
    import builtins

    real_import = builtins.__import__

    def no_igor(name, *args, **kwargs):
        if name.startswith("igor"):
            raise ImportError(f"no module named {name}")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_igor)
    with pytest.raises(ImportError, match="igor2"):
        igor_ibw._load_igor("scan.ibw")
