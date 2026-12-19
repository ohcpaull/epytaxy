"""Tests of the RHEED and ARPES classes, on made-up files."""

import matplotlib.pyplot as plt
import numpy as np
import pytest

from epytaxy.electron import RHEEDOscillator

TIME = np.arange(0, 10, 0.5)


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


@pytest.fixture
def oscillator(tmp_path):
    """Two regions of interest, one after the other as the KsA software saves them."""
    intensity = np.concatenate([10 + TIME, 20 + TIME])
    data = np.column_stack([np.tile(TIME, 2), intensity])
    np.savetxt(tmp_path / "osc.txt", data, delimiter="\t")
    return RHEEDOscillator("osc.txt", num_roi=2, file_dir=tmp_path)


# -- RHEED ------------------------------------------------------------------------


def test_oscillator_clip(oscillator):
    clipped = oscillator.clip_data(5, start_time=2)
    np.testing.assert_allclose(clipped["time"], [2.5, 3, 3.5, 4, 4.5])
    np.testing.assert_allclose(clipped["roi_1"], 20 + clipped["time"])


@pytest.mark.parametrize("average", [None, 3])
def test_oscillator_plot(oscillator, average):
    """One region or several, with or without a running average."""
    _, ax = oscillator.plot(1, average=average)
    skip = 0 if average is None else average - 1
    expected = 20 + TIME[skip:] - skip / 4
    np.testing.assert_allclose(ax.lines[0].get_ydata()[skip:], expected)

    _, ax = oscillator.plot([0, 1], average=average)
    assert len(ax.lines) == 2
    np.testing.assert_allclose(ax.lines[1].get_ydata()[skip:], expected)
    assert [text.get_text() for text in ax.get_legend().get_texts()] == ["roi0", "roi1"]
