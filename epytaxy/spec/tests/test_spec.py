"""Tests of the photoemission and THz classes, on made-up files (see synthetic.py)."""

import datetime

import matplotlib.pyplot as plt
import numpy as np
import pytest
from lmfit.models import ConstantModel, GaussianModel

from epytaxy.spec import PolarTHz, THz, UVSpec, XPSpec
from epytaxy.spec.tests import synthetic

ENERGY = 0.1 * np.arange(60)
PEAK = 3.0  # eV above the start of the scan
COUNTS = 10 + 100 * np.exp(-((ENERGY - PEAK) ** 2) / (2 * 0.4**2))


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


@pytest.fixture(params=["xps", "ups"])
def spectrum(request, tmp_path):
    """A spectrum and the energy at which it starts."""
    if request.param == "xps":
        path = synthetic.write_xps(tmp_path / "a.vms", COUNTS, start=900.0)
        return XPSpec(path), 900.0
    path = synthetic.write_ups(tmp_path / "a.vms", COUNTS, excitation=21.22)
    return UVSpec("a.vms", data_dir=tmp_path), 21.22


def gaussian(centre):
    model = GaussianModel() + ConstantModel()
    return model, model.make_params(amplitude=80, center=centre, sigma=0.3, c=5)


# -- photoemission ----------------------------------------------------------------


def test_energies_and_metadata(spectrum):
    spec, start = spectrum
    excitation = spec.metadata["excitation_energy"]
    assert spec.metadata["date"] == datetime.date(2023, 5, 16)
    assert spec.metadata["work_function"] == 4.5
    assert spec.metadata["energy_units"] == "eV"
    np.testing.assert_allclose(spec.data["Counts"], COUNTS)
    np.testing.assert_allclose(spec.data["Kinetic Energy"], start + ENERGY)
    np.testing.assert_allclose(
        spec.data["Binding Energy"], start + ENERGY - excitation, atol=1e-9
    )
    assert spec.kinetic_energy(spec.binding_energy(5.0)) == pytest.approx(5.0)


@pytest.mark.parametrize("xunits", ["KE", "BE"])
def test_fit_and_plot(spectrum, xunits):
    spec, start = spectrum
    centre = start + PEAK
    if xunits == "BE":
        centre -= spec.metadata["excitation_energy"]

    spec.fit(*gaussian(centre + 0.1), xunits=xunits)
    spec.fit(
        *gaussian(centre + 0.1),
        fit_region=(centre - 1, centre + 1),
        fit_ID="narrow",
        xunits=xunits,
    )
    assert list(spec.fitting) == ["fit_0", "narrow"]
    for fit in spec.fitting.values():
        best = fit["res"].params
        assert best["center"].value == pytest.approx(centre, abs=1e-3)
        assert best["sigma"].value == pytest.approx(0.4, abs=1e-3)
        assert best["c"].value == pytest.approx(10, abs=0.1)
    assert spec.fitting["narrow"]["res"].ndata < len(ENERGY)

    _, ax = spec.plot(xunits=xunits)
    # The data, then for both fits the sum and its two components
    assert len(ax.lines) == 1 + 2 * 3
    np.testing.assert_allclose(ax.lines[1].get_ydata(), COUNTS, atol=0.1)


def test_plot_on_given_axes(spectrum):
    fig, ax = plt.subplots()
    assert spectrum[0].plot(ax=ax) == (fig, ax)


def test_unknown_energy_units(spectrum):
    with pytest.raises(ValueError, match="Units not recognised"):
        spectrum[0].plot(xunits="eV")


# -- THz --------------------------------------------------------------------------

TIME = np.linspace(0, 5, 101)


def test_thz_angles(tmp_path):
    """Half the sum and half the difference of both field directions."""
    for sign, name in ((1, "pos"), (-1, "neg")):
        (tmp_path / name).mkdir()
        for i in range(3):
            field = (i + 1) * (np.sin(8 * TIME) * sign + 0.1 * np.cos(8 * TIME))
            synthetic.write_thz(tmp_path / name / f"a{i}.dat", TIME, field)
    polar = PolarTHz(tmp_path / "pos", tmp_path / "neg", angle_step=10)
    assert list(polar.theta) == [0, 10, 20]
    np.testing.assert_allclose(polar.magnetic(10), 2 * np.sin(8 * TIME), atol=1e-12)
    np.testing.assert_allclose(
        polar.nonmagnetic(20), 0.3 * np.cos(8 * TIME), atol=1e-12
    )
    magnetic, nonmagnetic = polar.polar()
    np.testing.assert_allclose(magnetic / magnetic[0], [1, 2, 3])
    np.testing.assert_allclose(nonmagnetic / nonmagnetic[0], [1, 2, 3])
    with pytest.raises(ValueError, match="not in measured angles"):
        polar.magnetic(5)


def test_thz_by_number(tmp_path):
    synthetic.write_thz(tmp_path / "run_12.dat", TIME, np.sin(TIME))
    np.testing.assert_allclose(THz(12, tmp_path).data["Efield"], np.sin(TIME))


def test_thz_fft(tmp_path):
    """Two pulses with different frequencies: the bounds select which one is seen."""
    time = 0.05 * np.arange(200)
    field = np.where(time < 4.99, np.sin(2 * np.pi * 2 * time), 0)
    field += np.where(time > 4.99, 3 * np.sin(2 * np.pi * 4 * time), 0)
    synthetic.write_thz(tmp_path / "a.dat", time, field)
    thz = THz("a.dat", data_dir=tmp_path)

    def strongest(bounds):
        frequency, intensity = thz.fixed_fft(bounds)
        assert len(frequency) == len(intensity)
        return frequency[np.abs(intensity).argmax()]

    assert strongest((0, 4.99)) == pytest.approx(2000)  # GHz
    assert strongest((4.99, 10)) == pytest.approx(4000)
    assert strongest(None) == pytest.approx(4000)
    assert thz.fft["frequency"][0] == pytest.approx(1e3 / 10)  # one period in 10 ps
