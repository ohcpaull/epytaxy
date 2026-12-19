"""Tests of the TAIPAN and BT4 classes, on made-up files (see synthetic.py)."""

import os

import matplotlib.pyplot as plt
import numpy as np
import pytest
from lmfit import Parameter

from epytaxy.neutron import (
    NIST_RSM,
    NIST_TripleAxis,
    TaipanNexus,
    TaipanRSM,
    catalogue,
    nist_datafile_number,
)
from epytaxy.neutron.linescans import average_neighbour_difference
from epytaxy.neutron.taipan import Cycloid
from epytaxy.neutron.tests import synthetic

X = np.linspace(0.45, 0.55, 11)
STEPS = np.linspace(0.48, 0.52, 5)


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


def counts(i):
    """Counts of the line scan with index i."""
    return 100 * (i + 1) + 10 * np.arange(len(X))


def load_map(instrument, folder):
    if instrument == "taipan":
        return TaipanRSM(folder)
    return NIST_RSM(folder, prefix="mgtrn", files=sorted(os.listdir(folder)))


def make_map(instrument, folder, lengths=(11, 11, 11, 11, 11), x=X, steps=STEPS):
    """Write one file per line scan, along the first Q axis, and load them as a map."""
    write, first = {
        "taipan": (synthetic.write_taipan, 100),
        "bt4": (synthetic.write_bt4, 43),
    }[instrument]
    for i, (n, step) in enumerate(zip(lengths, steps)):
        write(folder, first + i, x[:n], step, counts(i)[:n])
    return load_map(instrument, folder)


both_instruments = pytest.mark.parametrize("instrument", ["taipan", "bt4"])


# -- maps -------------------------------------------------------------------------


@both_instruments
def test_map_has_one_row_per_scan(instrument, tmp_path):
    rsm = make_map(instrument, tmp_path)
    x, y, z = (rsm.data[axis] for axis in rsm.Q_AXES)
    assert len(rsm) == 5
    np.testing.assert_allclose(x, np.tile(X, (5, 1)), atol=1e-6)
    np.testing.assert_allclose(y, 0)
    np.testing.assert_allclose(z, np.tile(STEPS[:, None], (1, 11)), atol=1e-6)
    np.testing.assert_allclose(rsm.data["cts"], [counts(i) for i in range(5)])
    assert "q_h \t (0.450, 0.550)" in str(rsm)


@both_instruments
def test_map_sorts_by_position(instrument, tmp_path):
    rsm = make_map(instrument, tmp_path, steps=STEPS[::-1])
    axis = rsm.Q_AXES[2]
    rsm.sort_by(axis)
    np.testing.assert_allclose(rsm.data[axis][:, 0], STEPS, atol=1e-6)
    np.testing.assert_allclose(rsm.data["cts"][0], counts(4))


@both_instruments
def test_short_scan_is_filled_in(instrument, tmp_path):
    """Positions continue with the same step, counts are the mean of both neighbours."""
    with pytest.warns(UserWarning, match="Incomplete linescan"):
        rsm = make_map(instrument, tmp_path, lengths=(11, 11, 7, 11, 11))
    np.testing.assert_allclose(rsm.data[rsm.Q_AXES[0]][2], X, atol=1e-6)
    np.testing.assert_allclose(rsm.data["cts"][2, :7], counts(2)[:7])
    np.testing.assert_allclose(
        rsm.data["cts"][2, 7:], (counts(1)[7:] + counts(3)[7:]) / 2
    )


@both_instruments
def test_first_scan_can_be_the_short_one(instrument, tmp_path):
    with pytest.warns(UserWarning, match="Incomplete linescan"):
        rsm = make_map(instrument, tmp_path, lengths=(7, 11, 11, 11, 11))
    assert rsm.data.shape == (5, 11)
    np.testing.assert_allclose(rsm.data["cts"][0, 7:], 0)


@both_instruments
def test_map_plot(instrument, tmp_path):
    rsm = make_map(instrument, tmp_path)
    fig, ax = rsm.plot(rsm.Q_AXES[0], rsm.Q_AXES[2], log=True)
    assert (ax.get_xlabel(), ax.get_ylabel()) == (rsm.Q_AXES[0], rsm.Q_AXES[2])
    assert len(fig.axes) == 2  # the map and its colour bar


def test_taipan_file_range(tmp_path):
    make_map("taipan", tmp_path)
    rsm = TaipanRSM(tmp_path, file_range=(101, 103))
    np.testing.assert_allclose(rsm.data["cts"][:, 0], [200, 300, 400])


# -- single scans -----------------------------------------------------------------


def test_taipan_scan(tmp_path):
    path = synthetic.write_taipan(tmp_path, 7, X, 0.5, counts(0), time=2.0)
    scan = TaipanNexus(str(path))
    assert scan.scan_axis == ["qh"]
    line = scan.plot()[1].lines[0]
    np.testing.assert_allclose(line.get_xdata(), X)
    np.testing.assert_allclose(line.get_ydata(), counts(0) / 2.0)


def test_taipan_catalogue(tmp_path):
    make_map("taipan", tmp_path)
    table = catalogue(101, 103, str(tmp_path))
    assert list(table["filename"]) == [f"TPN0000{n}.nx.hdf" for n in (101, 102, 103)]
    np.testing.assert_allclose(table["dqh"], 0.1)


def test_bt4_scan(tmp_path):
    path = synthetic.write_bt4(tmp_path, 43, X, 0.5, counts(0))
    scan = NIST_TripleAxis(str(path))
    assert scan.scan_axis == ["qx"]
    assert scan.instrument == "BT4"
    np.testing.assert_allclose(scan.cts, counts(0))
    np.testing.assert_allclose(scan.q_mag, np.hypot(X, 0.5))
    np.testing.assert_allclose(scan.cat.T_act, 300)


# -- step size --------------------------------------------------------------------


@pytest.mark.parametrize(
    "values, step", [([0, 1, 5], 2.5), ([5, 1, 0], -2.5), ([3.0], 0)]
)
def test_average_step(values, step):
    assert average_neighbour_difference(np.array(values)) == step


@both_instruments
def test_descending_scans(instrument, tmp_path):
    """The scan axis is found, and a short scan continues downwards."""
    with pytest.warns(UserWarning, match="Incomplete linescan"):
        rsm = make_map(instrument, tmp_path, lengths=(11, 11, 7, 11, 11), x=X[::-1])
    axis = rsm.Q_AXES[0]
    assert all(scan.scan_axis == [axis] for scan in rsm.scans)
    np.testing.assert_allclose(rsm.data[axis][2], X[::-1], atol=1e-6)


def test_uneven_steps_do_not_matter(tmp_path):
    """Only the last step used to count, so this axis looked as if it had not moved."""
    x = np.append(X[:-1], X[-2])
    path = synthetic.write_taipan(tmp_path, 7, x, 0.5, counts(0))
    assert TaipanNexus(str(path)).scan_axis == ["qh"]


@pytest.mark.parametrize("steps", [STEPS, STEPS[::-1], -STEPS])
@both_instruments
def test_step_axis_is_what_changes_between_scans(instrument, tmp_path, steps):
    """Angles and energies that stay the same for the whole map are not listed."""
    rsm = make_map(instrument, tmp_path, steps=steps)
    assert rsm.step_axis == [rsm.Q_AXES[2]]


# -- file names -------------------------------------------------------------------


@both_instruments
def test_map_sorts_by_file_name(instrument, tmp_path):
    rsm = make_map(instrument, tmp_path)
    rsm.scans = rsm.scans[::-1]
    rsm.sort_by("filename")
    np.testing.assert_allclose(rsm.data["cts"], [counts(i) for i in range(5)])


def test_file_numbers_sort_as_numbers(tmp_path):
    """Run 100 comes after run 99, also without a prefix."""
    files = [
        synthetic.write_bt4(tmp_path, n, X, 0.5, np.full(11, n)).name for n in (100, 99)
    ]
    rsm = NIST_RSM(tmp_path, files=files)
    rsm.sort_by("filename")
    np.testing.assert_allclose(rsm.data["cts"][:, 0], [99, 100])


@both_instruments
def test_unknown_sort_axis(instrument, tmp_path):
    with pytest.raises(ValueError, match="Cannot sort by 'temperature'"):
        make_map(instrument, tmp_path).sort_by("temperature")


@pytest.mark.parametrize(
    "name, options, number",
    [
        ("mgtrn043.bt4", {}, 43),
        ("data/mgtrn12345.bt4", {}, 12345),
        ("bfo7.ng5", {"prefix": "bfo", "filetype": ".ng5"}, 7),
        ("other043.bt4", {}, None),
    ],
)
def test_nist_datafile_number(name, options, number):
    assert nist_datafile_number(name, **options) == number


# -- reading BT4 files ------------------------------------------------------------


def test_bt4_data_dir(tmp_path):
    synthetic.write_bt4(tmp_path, 43, X, 0.5, counts(0))
    scan = NIST_TripleAxis("mgtrn043.bt4", data_dir=tmp_path)
    np.testing.assert_allclose(scan.cts, counts(0))


def edit_lines(path, change):
    lines = path.read_text().splitlines()
    change(lines)
    path.write_text("\n".join(lines) + "\n")


def test_bt4_without_temperature(tmp_path):
    path = synthetic.write_bt4(tmp_path, 43, X, 0.5, counts(0), minutes=0.5)

    def drop_temperature(lines):
        for i in range(-len(X), 0):
            lines[i] = lines[i].replace(" 300.0 ", " ")

    edit_lines(path, drop_temperature)
    scan = NIST_TripleAxis(str(path))
    assert np.isnan(scan.cat.T_act).all()
    np.testing.assert_allclose(scan.cat.mins, 0.5)
    np.testing.assert_allclose(scan.cts, counts(0))


def test_bt4_lines_without_data(tmp_path):
    """Blank and incomplete lines do not become measured points."""
    path = synthetic.write_bt4(tmp_path, 43, X, 0.5, counts(0))
    edit_lines(path, lambda lines: lines.extend(["", "0.56 0.0"]))
    with pytest.warns(UserWarning, match="Skipped a line with 2 columns in mgtrn043"):
        scan = NIST_TripleAxis(str(path))
    np.testing.assert_allclose(scan.q_x, X)
    np.testing.assert_allclose(scan.cts, counts(0))


def test_bt4_plot_shows_counts_per_second(tmp_path):
    path = synthetic.write_bt4(tmp_path, 43, X, 0.5, counts(0), minutes=0.5)
    _, ax = NIST_TripleAxis(str(path)).plot()
    np.testing.assert_allclose(ax.lines[0].get_xdata(), X)
    np.testing.assert_allclose(ax.lines[0].get_ydata(), counts(0) / 30)
    assert (ax.get_xlabel(), ax.get_ylabel()) == ("qx", "Counts/sec")


# -- plotting on existing axes ----------------------------------------------------


@both_instruments
def test_plots_use_the_given_axes(instrument, tmp_path):
    rsm = make_map(instrument, tmp_path)
    fig, (left, right) = plt.subplots(1, 2)
    assert rsm.scans[0].plot(ax=left) == (fig, left)
    assert rsm.plot(rsm.Q_AXES[0], rsm.Q_AXES[2], ax=right) == (fig, right)
    assert left.lines and right.collections

    fig = plt.figure()
    _, ax = rsm.scans[0].plot(fig=fig)
    assert fig.axes == [ax]


# -- cycloid ----------------------------------------------------------------------


def test_cycloid_parameters():
    """Numbers and Parameters can be mixed, and the rest keeps its default."""
    amplitude = Parameter(name="AMP", value=10.0)
    cycloid = Cycloid(
        620, (0.5, 0.5), params={"AMP": amplitude, "BACKGROUND": 0.0, "SIGMAX": 0.002}
    )
    assert cycloid.params["AMP"] is amplitude
    assert cycloid.params["SIGMAX"].value == 0.002
    assert cycloid.params["SIGMAX"].min == 1e-5
    assert cycloid.params["SIGMAY"].value == 0.01

    # Far from the peaks nothing is left but the background
    x, y = np.array([cycloid.satellite_1, cycloid.satellite_2, (2.0, 2.0)]).T
    z = cycloid.simulate_datapoint(x, y)
    assert z[0] == pytest.approx(z[1])
    assert z[0] >= 10
    assert z[2] == pytest.approx(0, abs=1e-9)


def test_cycloid_unknown_parameter():
    with pytest.raises(ValueError, match="Unknown parameters: SIGMA"):
        Cycloid(620, (0.5, 0.5), params={"SIGMA": 0.1})
