"""Tests of the RHEED and ARPES classes, on made-up files."""

import matplotlib.pyplot as plt
import numpy as np
import pytest

from epytaxy.electron import ARPESMap, RHEEDOscillator, pol_correction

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


# -- ARPES ------------------------------------------------------------------------


def test_arpes_map(tmp_path):
    """51 steps of 0.1 from -15: adding them up as floats used to give 52 values."""
    axes = {"width": (4, 16.0, 0.05), "height": (51, -15.0, 0.1), "depth": (2, 0, 1)}
    with open(tmp_path / "map.ini", "w") as f:
        f.write("[viewer]\n")
        for name, (size, offset, delta) in axes.items():
            f.write(f"{name}={size}\n{name}offset={offset}\n{name}delta={delta}\n")
    values = np.arange(2 * 51 * 4, dtype="float32")
    values.tofile(tmp_path / "map.bin")

    data = ARPESMap("map.bin", data_dir=tmp_path).data
    assert data.dims == ("thy", "thx", "energy")
    np.testing.assert_allclose(data["thx"], np.linspace(-15, -10, 51))
    np.testing.assert_allclose(data["energy"], [16.0, 16.05, 16.1, 16.15])
    np.testing.assert_array_equal(data.values.ravel(), values)


def test_polarisation_correction(capsys):
    """With S = 0.5, a measured difference is half of the real one."""
    up, down = pol_correction(np.array([600.0, 500.0]), np.array([400.0, 500.0]), S=0.5)
    np.testing.assert_allclose(up, [700, 500])
    np.testing.assert_allclose(down, [300, 500])
    assert capsys.readouterr().out == ""
