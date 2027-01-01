"""Tests for :mod:`epytaxy.spm`."""

import os
import shutil

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.backend_bases import MouseEvent
from numpy.testing import assert_allclose

from epytaxy.spm import (
    AsylumDART,
    AsylumScan,
    AsylumSF,
    Channel,
    SPMScan,
    canonical_key,
    load_files,
    load_spm,
    parse_channel_name,
    read_usid_h5,
)

# A real Asylum Cypher DART scan converted with the old translator; used to check
# that previously converted data stays readable.
DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "..", "sample_data")
DART_FILE = "P0142OP0001.h5"

requires_data = pytest.mark.skipif(
    not os.path.isfile(os.path.join(DATA_DIR, DART_FILE)),
    reason=f"test data {DART_FILE} not available",
)


@pytest.fixture
def dart():
    return AsylumDART(DART_FILE, data_dir=DATA_DIR)


@pytest.fixture
def synthetic():
    """A two-channel scan with known content, 1 um across, 64x64 px."""
    rows, cols = np.mgrid[:64, :64]
    height = 1e-9 * (0.5 * cols + 0.2 * rows + 3.0)
    phase = np.where(cols < 32, 10.0, 190.0)
    return SPMScan(
        channels={
            "Topography": Channel(name="HeightRetrace", data=height),
            "Phase_1": Channel(name="Phase1Retrace", data=phase),
        },
        metadata={"ImagingMode": "PFM Mode"},
        x_size=1e-6,
        y_size=1e-6,
        filename="synthetic.ibw",
    )


def click(fig, ax, x, y):
    """Send a real button-press event at data coordinates ``(x, y)``."""
    px, py = ax.transData.transform((x, y))
    MouseEvent("button_press_event", fig.canvas, px, py)._process()


# ----------------------------------------------------------------------
# channel naming
# ----------------------------------------------------------------------
@pytest.mark.parametrize(
    "label, expected",
    [
        ("HeightRetrace", ("Topography", None, "Retrace")),
        ("HeightTrace", ("Topography", None, "Trace")),
        ("Height", ("Topography", None, None)),
        ("Amplitude1Retrace", ("Amplitude", 1, "Retrace")),
        ("Amplitude2Trace", ("Amplitude", 2, "Trace")),
        ("Phase2Retrace", ("Phase", 2, "Retrace")),
        ("FrequencyRetrace", ("Frequency", None, "Retrace")),
        ("ZSensorRetrace", ("ZSensor", None, "Retrace")),
        # A trailing digit that is part of the name, not a harmonic.
        ("UserIn0Retrace", ("UserIn0", None, "Retrace")),
    ],
)
def test_parse_channel_name(label, expected):
    assert parse_channel_name(label) == expected


def test_canonical_key():
    assert canonical_key("Topography") == "Topography"
    assert canonical_key("Amplitude", 2) == "Amplitude_2"


def test_channel_units_inferred_from_name():
    channel = Channel(name="Amplitude1Retrace", data=np.ones((4, 4)) * 1e-12)
    assert channel.quantity == "Amplitude"
    assert channel.harmonic == 1
    assert channel.units == "m"
    assert channel.display_units == "pm"
    assert channel.key == "Amplitude_1"
    assert_allclose(channel.display, np.ones((4, 4)))
    assert channel.label == "Amplitude 1 (pm)"


def test_channel_rejects_non_2d():
    with pytest.raises(ValueError, match="should be 2D"):
        Channel(name="HeightRetrace", data=np.ones(8))


def test_channel_is_array_like():
    channel = Channel(name="HeightRetrace", data=np.ones((3, 3)))
    assert np.asarray(channel).shape == (3, 3)


# ----------------------------------------------------------------------
# SPMScan behaviour, on data with known content
# ----------------------------------------------------------------------
def test_scan_geometry(synthetic):
    assert (synthetic.n_rows, synthetic.n_cols) == (64, 64)
    assert synthetic.pos_max == pytest.approx(1.0)  # micrometres
    assert synthetic.axis_length == 64
    assert_allclose(synthetic.x_vec[[0, -1]], [0.0, 1.0])


def test_scan_mapping_interface(synthetic):
    assert synthetic.keys() == ["Topography", "Phase_1"]
    assert len(synthetic) == 2
    assert "Topography" in synthetic
    assert "Nonsense" not in synthetic
    assert synthetic["Topography"].quantity == "Topography"
    assert list(synthetic) == ["Topography", "Phase_1"]


def test_channel_lookup_accepts_aliases(synthetic):
    # canonical key, microscope label, lowercase, and un-numbered quantity
    for name in ("Phase_1", "Phase1Retrace", "phase_1", "Phase"):
        assert synthetic.channel(name).key == "Phase_1"


def test_channel_lookup_rejects_unknown(synthetic):
    with pytest.raises(KeyError, match="unknown channel"):
        synthetic.channel("Deflection")
    with pytest.raises(TypeError):
        synthetic.channel(3)


def test_channels_exposed_as_attributes(synthetic):
    assert_allclose(synthetic.topography, synthetic["Topography"].data)
    assert_allclose(synthetic.phase_1, synthetic["Phase_1"].data)
    with pytest.raises(AttributeError):
        synthetic.no_such_channel


def test_scan_rejects_mismatched_shapes():
    with pytest.raises(ValueError, match="inconsistent shapes"):
        SPMScan(
            channels={
                "Topography": Channel(name="HeightRetrace", data=np.ones((4, 4))),
                "Phase_1": Channel(name="Phase1Retrace", data=np.ones((8, 8))),
            }
        )


def test_scan_needs_a_channel():
    with pytest.raises(ValueError, match="at least one data channel"):
        SPMScan(channels={})


# ----------------------------------------------------------------------
# z-range selection
# ----------------------------------------------------------------------
# The synthetic topography ramps from 3 nm to 0.5 * 63 + 0.2 * 63 + 3 = 47.1 nm.
RAMP_MIN, RAMP_MAX = 3.0, 47.1


def test_get_map_range_methods(synthetic):
    low, high = synthetic.get_map_range("Topography", method="minmax")
    assert (low, high) == pytest.approx((RAMP_MIN, RAMP_MAX))

    low, high = synthetic.get_map_range("Topography", method="percentile")
    assert RAMP_MIN <= low < high <= RAMP_MAX


def test_get_map_range_is_in_display_units(synthetic):
    """The range comes back in nm, not in the metres the data is stored in."""
    low, high = synthetic.get_map_range("Topography", method="minmax")
    assert (low, high) == pytest.approx((RAMP_MIN, RAMP_MAX))
    assert synthetic["Topography"].data.max() == pytest.approx(RAMP_MAX * 1e-9)


def test_get_map_range_never_exceeds_the_data(synthetic):
    low, high = synthetic.get_map_range("Topography", nsig=50)
    data = synthetic["Topography"].display
    assert low >= data.min() and high <= data.max()


def test_get_map_range_falls_back_when_the_fit_fails(synthetic):
    """A fit that cannot run warns and falls back instead of raising."""
    from epytaxy.spm import line  # takes two parameters, not the four expected

    with pytest.warns(RuntimeWarning, match="histogram fit failed"):
        low, high = synthetic.get_map_range("Topography", func=line)

    expected = synthetic.get_map_range("Topography", method="percentile")
    assert (low, high) == pytest.approx(expected)


def test_get_map_range_handles_a_constant_channel(synthetic):
    """A flat channel has no contrast; a usable range is still returned."""
    synthetic.add_channel(
        Channel(name="HeightTrace", data=np.zeros((64, 64))), key="Flat"
    )
    low, high = synthetic.get_map_range("Flat")
    assert low < high


def test_get_map_range_amplitude_is_never_negative():
    rng = np.random.default_rng(0)
    scan = SPMScan(
        channels={
            "Amplitude_1": Channel(
                name="Amplitude1Retrace",
                data=np.abs(rng.normal(1e-12, 1e-13, size=(64, 64))),
            )
        },
        x_size=1e-6,
        y_size=1e-6,
    )
    low, _ = scan.get_map_range("Amplitude_1", nsig=10)
    assert low >= 0.0


def test_get_map_range_rejects_bad_method(synthetic):
    with pytest.raises(ValueError, match="method should be"):
        synthetic.get_map_range("Topography", method="nonsense")


# ----------------------------------------------------------------------
# processing
# ----------------------------------------------------------------------
def test_level_removes_a_tilt(synthetic):
    before = synthetic.roughness("Topography")["Rq"]
    levelled = synthetic.level("Topography", order=1)
    after = synthetic.roughness(levelled.key)["Rq"]
    assert levelled.key == "Topography_levelled"
    assert after < before / 100
    assert_allclose(levelled.data, 0.0, atol=1e-18)


def test_level_by_lines_removes_row_offsets():
    rng = np.random.default_rng(1)
    rows, cols = np.mgrid[:32, :32]
    # a per-row offset on top of a fixed pattern
    data = 1e-9 * (np.sin(cols / 3.0) + rng.normal(0, 5, size=(32, 1)))
    scan = SPMScan(
        channels={"Topography": Channel(name="HeightRetrace", data=data)},
        x_size=1e-6,
        y_size=1e-6,
    )
    before = scan.roughness("Topography")["Rq"]
    levelled = scan.level("Topography", order=0, lines=True)
    after = scan.roughness(levelled.key)["Rq"]
    assert after < before / 5


def test_level_keeps_channel_metadata(synthetic):
    levelled = synthetic.level("Topography", order=2)
    assert levelled.quantity == "Topography"
    assert levelled.display_units == "nm"
    assert levelled.metadata["order"] == 2


def test_fft_adds_a_channel(synthetic):
    fft = synthetic.fft("Topography")
    assert fft.key == "FFT_Topography"
    assert "FFT_Topography" in synthetic
    assert fft.data.shape == (64, 64)
    assert np.all(fft.data >= 0)


def test_fft_of_a_sinusoid_peaks_at_its_period():
    """A stripe pattern of 8 px period gives a peak 64/8 = 8 bins from centre."""
    _, cols = np.mgrid[:64, :64]
    data = 1e-9 * np.sin(2 * np.pi * cols / 8.0)
    scan = SPMScan(
        channels={"Topography": Channel(name="HeightRetrace", data=data)},
        x_size=1e-6,
        y_size=1e-6,
    )
    magnitude = scan.fft("Topography").data
    row = magnitude[32]
    assert int(np.argmax(row)) in (24, 40)  # +/- 8 bins from the centre at 32


def test_derived_channels_do_not_collide_with_their_source(synthetic):
    """A levelled copy must not report the key of the channel it came from."""
    levelled = synthetic.level("Topography")
    synthetic.edge_detection("Topography", sigma=1.0)
    synthetic.edge_detection(levelled, sigma=1.0)
    assert sorted(synthetic.channel_edges) == ["Topography", "Topography_levelled"]


def test_edge_detection_finds_a_step(synthetic):
    mask = synthetic.edge_detection("Phase_1", sigma=1.0)
    assert np.ma.isMaskedArray(mask)
    edges = ~mask.mask
    assert edges.any()
    # the step in the synthetic phase channel is at column 32
    columns = np.unique(np.nonzero(edges)[1])
    assert set(columns).issubset({30, 31, 32, 33})


def test_roughness(synthetic):
    values = synthetic["Topography"].display
    stats = synthetic.roughness("Topography")
    assert stats["Rz"] == pytest.approx(values.max() - values.min())
    assert stats["Rq"] == pytest.approx(np.std(values))
    assert stats["Ra"] <= stats["Rq"]


def test_add_channel_checks_the_shape(synthetic):
    with pytest.raises(ValueError, match="does not match scan shape"):
        synthetic.add_channel(Channel(name="HeightTrace", data=np.ones((8, 8))))


# ----------------------------------------------------------------------
# plotting
# ----------------------------------------------------------------------
def test_plot_uses_display_units(synthetic):
    fig, ax, im = synthetic.plot("Topography", zrange=(0, 50))
    assert im.get_clim() == (0, 50)
    # the drawn array is in nm, i.e. of order 10, not the 1e-8 it is stored as
    assert np.nanmax(im.get_array()) == pytest.approx(RAMP_MAX)
    plt.close(fig)


def test_plot_unit_override(synthetic):
    fig, ax, im = synthetic.plot(
        "Topography", units="pm", zrange=(0, 50000), show_cbar=False
    )
    assert np.nanmax(im.get_array()) == pytest.approx(RAMP_MAX * 1000)
    plt.close(fig)


def test_plot_rescales_colour_limits_with_the_image(synthetic):
    """
    ``plot_map`` divides the image by a power of ten when the values are large.

    The colour limits have to be divided by the same factor, otherwise the
    contrast of the plot silently does not match the requested z-range.
    """
    fig, ax, im = synthetic.plot("Topography", units="pm", zrange=(0, RAMP_MAX * 1000))
    assert np.nanmax(im.get_array()) == pytest.approx(im.get_clim()[1])
    plt.close(fig)


def test_plot_rejects_unknown_units(synthetic):
    with pytest.raises(ValueError, match="unknown units"):
        synthetic.plot("Topography", units="furlongs")


def test_plot_auto_zrange_matches_get_map_range(synthetic):
    expected = synthetic.get_map_range("Topography")
    fig, ax, im = synthetic.plot("Topography")
    assert im.get_clim() == pytest.approx(expected)
    plt.close(fig)


def test_plot_accepts_a_bare_array(synthetic):
    fig, ax, im = synthetic.plot(synthetic.topography * 2)
    assert im.get_array().shape == (64, 64)
    plt.close(fig)


def test_plot_channels_and_aliases(synthetic):
    fig, axes = synthetic.plot_channels(["Topography", "Phase_1"])
    assert len(axes) == 2
    assert axes[0].get_title() == "Topography (nm)"
    plt.close(fig)

    fig, axes = synthetic.multi_image_plot(["Topography", "Phase_1"])
    assert len(axes) == 2
    plt.close(fig)

    fig, ax, im = synthetic.single_image_plot("Topography")
    plt.close(fig)


def test_plot_channels_defaults_to_every_channel(synthetic):
    fig, axes = synthetic.plot_channels()
    assert len(axes) == len(synthetic)
    plt.close(fig)


def test_plot_channels_zrange_per_channel(synthetic):
    fig, axes = synthetic.plot_channels(
        ["Topography", "Phase_1"], zrange={"Topography": (0, 10), "Phase_1": (0, 360)}
    )
    assert axes[0].images[0].get_clim() == (0, 10)
    assert axes[1].images[0].get_clim() == (0, 360)
    plt.close(fig)


def test_plot_channels_rejects_wrong_number_of_ranges(synthetic):
    with pytest.raises(ValueError, match="z-ranges for"):
        synthetic.plot_channels(["Topography", "Phase_1"], zrange=[(0, 1)])


# ----------------------------------------------------------------------
# line profiles
# ----------------------------------------------------------------------
def test_line_profile_orientation():
    """
    A profile drawn down a column must cross a horizontal stripe.

    This is the axis convention the old implementation got tangled: it held
    channels as [X, Y] but handed them to a profile routine expecting [Y, X].
    """
    data = np.zeros((64, 64))
    data[10, :] = 1.0  # a stripe at row (Y) = 10
    scan = SPMScan(
        channels={"Topography": Channel(name="HeightRetrace", data=data, scale=1.0)},
        x_size=64e-6,
        y_size=64e-6,
    )

    fig, axes = scan.line_profile("Topography", width=1.0)
    click(fig, axes[0], 30, 0)   # straight down the column x = 30
    click(fig, axes[0], 30, 40)

    profile = scan.line_slices["Topography"].line_profile
    assert profile.max() == pytest.approx(1.0, abs=0.05)
    # the stripe is a quarter of the way along a 0 -> 40 profile
    assert int(np.argmax(profile)) == pytest.approx(len(profile) * 10 / 40, abs=1)
    plt.close(fig)


def test_line_profile_length_and_width(synthetic):
    fig, axes = synthetic.line_profile("Topography", width=100.0)
    click(fig, axes[0], 0, 0)
    click(fig, axes[0], 32, 0)

    profile = synthetic.line_slices["Topography"]
    # 100 nm at (1 um / 64 px) = 15.6 nm per pixel -> 6 px
    assert profile.px_width == 6
    # half the 1 um scan
    assert profile.s_dist[-1] == pytest.approx(0.5, abs=0.02)
    assert len(axes[1].lines) == 1
    plt.close(fig)


def test_line_profile_third_click_clears(synthetic):
    fig, axes = synthetic.line_profile("Topography")
    click(fig, axes[0], 5, 5)
    click(fig, axes[0], 40, 40)
    assert len(axes[1].lines) == 1
    click(fig, axes[0], 10, 10)
    assert len(axes[1].lines) == 0
    plt.close(fig)


def test_line_profile_ignores_clicks_outside_the_image(synthetic):
    fig, axes = synthetic.line_profile("Topography")
    click(fig, axes[1], 0.5, 0.5)  # the profile panel, not the image
    assert "Topography" not in synthetic.line_slices
    plt.close(fig)


# ----------------------------------------------------------------------
# HDF5 output
# ----------------------------------------------------------------------
def test_hdf5_round_trip(synthetic, tmp_path):
    synthetic.fft("Topography")
    path = synthetic.to_hdf5(tmp_path / "scan.h5")

    back = SPMScan.from_hdf5(path)
    assert back.keys() == synthetic.keys()
    assert back.x_size == synthetic.x_size
    assert back.metadata["ImagingMode"] == "PFM Mode"
    for key, channel in synthetic.channels.items():
        assert_allclose(back[key].data, channel.data)
        assert back[key].display_units == channel.display_units
        assert back[key].scale == channel.scale
        assert back[key].key == key


def test_hdf5_will_not_overwrite(synthetic, tmp_path):
    path = synthetic.to_hdf5(tmp_path / "scan.h5")
    with pytest.raises(FileExistsError):
        synthetic.to_hdf5(path)
    synthetic.to_hdf5(path, overwrite=True)


def test_load_spm_reads_our_own_hdf5(synthetic, tmp_path):
    path = synthetic.to_hdf5(tmp_path / "scan.h5")
    back = load_spm(path)
    assert isinstance(back, SPMScan)
    assert back.keys() == synthetic.keys()


def test_from_hdf5_rejects_a_foreign_file(tmp_path):
    import h5py

    path = tmp_path / "other.h5"
    with h5py.File(path, "w") as handle:
        handle["data"] = np.zeros(4)
    with pytest.raises(ValueError, match="not written by SPMScan.to_hdf5"):
        SPMScan.from_hdf5(path)


def test_load_spm_rejects_unknown_extensions(tmp_path):
    path = tmp_path / "scan.txt"
    path.write_text("not a scan")
    with pytest.raises(ValueError, match="unsupported file type"):
        load_spm(path)


# ----------------------------------------------------------------------
# real Asylum files converted by the old pyUSID translator
# ----------------------------------------------------------------------
@requires_data
def test_read_usid_h5_identifies_channels_by_quantity():
    channels, metadata = read_usid_h5(os.path.join(DATA_DIR, DART_FILE))
    assert set(channels) == {
        "HeightRetrace",
        "Amplitude1Retrace",
        "Amplitude2Retrace",
        "Phase1Retrace",
        "Phase2Retrace",
        "FrequencyRetrace",
    }
    assert all(array.shape == (256, 256) for array in channels.values())
    assert metadata["ScanLines"] == 256
    assert metadata["ImagingMode"] == "PFM Mode"


@requires_data
def test_dart_file_channels(dart):
    assert dart.keys() == [
        "Topography",
        "Amplitude_1",
        "Amplitude_2",
        "Phase_1",
        "Phase_2",
        "Frequency",
    ]
    # the label from the file is kept, so the mapping can be checked
    assert dart["Amplitude_2"].name == "Amplitude2Retrace"
    assert dart["Phase_1"].name == "Phase1Retrace"
    assert dart["Phase_1"].units == "deg"
    assert dart["Amplitude_1"].units == "m"


@requires_data
def test_dart_scan_size_from_metadata(dart):
    assert dart.pos_max == pytest.approx(10.0)  # um
    assert dart.x_size == pytest.approx(1e-5)
    assert dart.y_size == pytest.approx(1e-5)
    assert (dart.n_rows, dart.n_cols) == (256, 256)


@requires_data
def test_dart_mode_detection(dart):
    assert dart.is_dart
    assert dart.drive_frequencies == (383080.0, 393080.0)


@requires_data
def test_dart_values_are_si(dart):
    # topography of order nanometres, phase of order degrees
    assert 1e-10 < np.abs(dart.topography).max() < 1e-6
    assert 1.0 < np.abs(dart.phase_1).max() < 400.0
    assert dart["Topography"].display.std() == pytest.approx(
        dart.topography.std() / 1e-9
    )


@requires_data
def test_asylum_sf_rejects_a_dart_file():
    with pytest.raises(ValueError, match="dual-frequency"):
        AsylumSF(DART_FILE, data_dir=DATA_DIR)


@requires_data
def test_load_spm_picks_the_dart_class():
    scan = load_spm(DART_FILE, data_dir=DATA_DIR)
    assert isinstance(scan, AsylumDART)


@requires_data
def test_asylum_scan_rejects_unknown_extension(tmp_path):
    path = tmp_path / "scan.txt"
    path.write_text("not a scan")
    with pytest.raises(ValueError, match="unsupported Asylum file type"):
        AsylumScan(path)


@requires_data
def test_load_files_reads_the_directory(tmp_path):
    for name in ("b.h5", "a.h5"):
        shutil.copy(os.path.join(DATA_DIR, DART_FILE), tmp_path / name)
    (tmp_path / "notes.txt").write_text("not a scan")
    scans, names = load_files(tmp_path)
    assert len(scans) == len(names) == 2
    assert all(isinstance(scan, AsylumScan) for scan in scans)
    assert names == sorted(names)


@requires_data
def test_str_and_repr(dart):
    text = str(dart)
    assert "AsylumDART" in text and "Topography" in text and "10" in text
    assert "256x256" in repr(dart)


@requires_data
def test_plot_real_data(dart):
    fig, axes = dart.plot_channels(["Topography", "Amplitude_1", "Phase_1"])
    assert len(axes) == 3
    plt.close(fig)


@requires_data
def test_convert_to_h5_is_deprecated(tmp_path):
    from epytaxy.spm import convert_to_h5

    with pytest.deprecated_call():
        written = convert_to_h5(tmp_path)
    assert written == []
