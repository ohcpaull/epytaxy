"""
Tests for the interactive widgets.

These do not check what is drawn, only that building a widget and driving its
controls runs the callbacks without raising -- which is what used to break: the
old ``edge_detection_widget`` raised ``UnboundLocalError`` the first time a
slider moved.
"""

import numpy as np
import pytest

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from epytaxy.spm import Channel, SPMScan, edge_detection_widget, file_preview

pytest.importorskip("ipywidgets")


@pytest.fixture
def scan():
    rows, cols = np.mgrid[:32, :32]
    return SPMScan(
        channels={
            "Topography": Channel(
                name="HeightRetrace",
                data=1e-9 * (np.where(cols < 16, 0.0, 5.0) + 0.05 * rows),
            ),
            "Phase_1": Channel(
                name="Phase1Retrace", data=np.where(cols < 16, 10.0, 190.0)
            ),
        },
        x_size=1e-6,
        y_size=1e-6,
        filename="synthetic.ibw",
    )


def sliders(control):
    return {
        child.description: child
        for child in control.children
        if getattr(child, "description", "")
    }


def test_edge_detection_widget_builds(scan):
    control = edge_detection_widget(scan, "Topography")
    assert set(sliders(control)) == {"sigma", "low threshold", "high threshold"}
    assert "Topography" in scan.channel_edges
    plt.close("all")


def test_edge_detection_widget_responds_to_sliders(scan):
    """Moving a slider must re-run the detection rather than raise."""
    control = edge_detection_widget(scan, "Topography")
    found = sliders(control)

    found["sigma"].value = 2.0
    first = scan.channel_edges["Topography"].mask.copy()

    found["sigma"].value = 0.5
    second = scan.channel_edges["Topography"].mask
    assert second.shape == (32, 32)
    assert not np.array_equal(first, second)  # a different sigma finds different edges
    plt.close("all")


def test_edge_detection_widget_slider_range_is_the_zrange(scan):
    control = edge_detection_widget(scan, "Topography", zrange=(-1.0, 9.0))
    found = sliders(control)
    assert (found["low threshold"].min, found["low threshold"].max) == (-1.0, 9.0)
    plt.close("all")


def test_edge_detection_widget_accepts_the_old_argument_names(scan):
    control = edge_detection_widget(
        scan,
        "Phase_1",
        sigmainit=1.0,
        lowthresinit=50.0,
        highthresinit=150.0,
    )
    found = sliders(control)
    assert found["sigma"].value == 1.0
    assert found["low threshold"].value == 50.0
    assert found["high threshold"].value == 150.0
    plt.close("all")


def test_edge_detection_widget_works_on_any_scan_class(tmp_path):
    """The old code needed a separate function for Innova scans."""
    from epytaxy.spm.tests.test_innova import write_flt
    from epytaxy.spm import Innova

    volts = np.linspace(0, 1, 32, dtype="float32").reshape(4, 8)
    innova = Innova(write_flt(tmp_path / "scan.flt", volts))
    control = edge_detection_widget(innova)
    assert "Topography" in innova.channel_edges
    plt.close("all")


def test_file_preview_lists_and_switches_files(tmp_path, scan):
    scan.to_hdf5(tmp_path / "a.h5")
    scan.to_hdf5(tmp_path / "b.h5")

    preview = file_preview(tmp_path)
    files, channels = preview.children[0].children
    assert list(files.options) == ["a.h5", "b.h5"]
    assert "All" in channels.options
    assert "Channel 1" in channels.options  # Phase_1 has harmonic 1

    channels.value = "Topography"
    files.value = "b.h5"
    plt.close("all")


def test_file_preview_needs_files(tmp_path):
    with pytest.raises(FileNotFoundError, match="no "):
        file_preview(tmp_path)
