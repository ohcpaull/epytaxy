"""Reciprocal space maps that are made of a series of line scans."""

import warnings
from operator import attrgetter

import matplotlib.pyplot as plt
import numpy as np


class LinescanRSM:
    """
    What `TaipanRSM` and `NIST_RSM` have in common.

    Subclasses set the class attributes below, and pass the scans to `__init__`. A scan
    needs the counts as `cts`, the names of the axes that move as `scan_axis`, and its
    catalogue as `cat`.

    Parameters
    ----------
    scans : list
        The line scans, in the order in which they make up the map

    Attributes
    ----------
    scans : list
        The line scans
    step_axis : list of str
        Axes that change from one line scan to the next
    data : np.ndarray
        Structured array with a field for each of `Q_AXES` and for the counts ("cts").
        Each has one row per line scan.
    """

    Q_AXES = ()  # the three reciprocal space coordinates, as named in the catalogue
    STEP_AXES = ()  # axes that may change between the line scans
    SORT_AXES = ()  # axes that the line scans can be sorted by
    PLOT_AXES = ()  # what `plot` shows by default

    def __init__(self, scans):
        self.scans = scans
        self.step_axis = self._find_step_axes()
        n_points = max(len(scan.cts) for scan in scans)
        self.data = np.empty(
            [len(scans), n_points],
            dtype=[(name, "f4") for name in (*self.Q_AXES, "cts")],
        )
        self._load_files()

    def __len__(self):
        return len(self.scans)

    def __str__(self):
        ranges = "\n".join(
            f"{label} \t ({self.data[axis].min():.3f}, {self.data[axis].max():.3f})"
            for label, axis in zip(("q_h", "q_k", "q_l"), self.Q_AXES)
        )
        return (
            f"{len(self)} TPN files in reciprocal space map.\n"
            "-------------------------------------\n"
            f"Q ranges:\n{ranges}"
        )

    def _find_step_axes(self):
        step_axes = []
        for axis in self.STEP_AXES:
            if any(axis in scan.scan_axis for scan in self.scans):
                continue
            averages = [getattr(scan, f"average_{axis}") for scan in self.scans]
            if max(averages) - min(averages) > 1e-4:
                step_axes.append(axis)
        return step_axes

    def sort_by(self, axis):
        """
        Sort files by attribute. Useful if your RSM files aren't measured in
        succession in reciprocal space.

        Parameters
        ----------
        axis : str
            One of `SORT_AXES`, or "filename"
        """
        if axis == "filename":
            key = self._file_number
        elif axis in self.SORT_AXES:
            key = attrgetter(f"average_{axis}")
        else:
            options = ", ".join((*self.SORT_AXES, "filename"))
            raise ValueError(f"Cannot sort by {axis!r}. Choose from {options}")

        self.scans = sorted(self.scans, key=key)
        self._load_files()

    def _load_files(self):
        for idx, scan in enumerate(self.scans):
            if len(scan.cts) < self.data.shape[1]:
                self._load_short_scan(idx)
                continue
            for axis in self.Q_AXES:
                self.data[axis][idx] = getattr(scan.cat, axis)
            self.data["cts"][idx] = scan.cts

    def _load_short_scan(self, idx):
        """
        Load a line scan that was stopped early, and fill in the rest of it.

        The positions continue with the same step. The counts are the average of the
        neighbouring line scans, or zero for the first and last line scan.
        """
        warnings.warn(
            "Incomplete linescan detected. Attempting to fill in gaps by averaging."
        )
        scan = self.scans[idx]
        n_measured = len(scan.cts)
        n_missing = self.data.shape[1] - n_measured

        for axis in self.Q_AXES:
            q = getattr(scan.cat, axis)
            step = average_neighbour_difference(q)
            rest = np.linspace(q[-1] + step, q[-1] + n_missing * step, n_missing)
            self.data[axis][idx] = np.append(q, rest)

        missing = np.zeros(n_missing)
        if 0 < idx < len(self.scans) - 1:
            neighbours = self.scans[idx - 1].cts, self.scans[idx + 1].cts
            for i in range(n_missing):
                # A neighbour can itself have been stopped early
                counts = [c[n_measured + i] for c in neighbours if len(c) > n_measured + i]
                missing[i] = np.average(counts) if counts else 0
        self.data["cts"][idx] = np.append(scan.cts, missing)

    def plot(self, axis_1=None, axis_2=None, fig=None, ax=None, log=False, **kwargs):
        """
        Plot RSM quickly

        Parameters
        ----------
        axis_1, axis_2 : str, optional
            Which of `Q_AXES` to show along x and y
        fig, ax : matplotlib Figure and Axes, optional
            Where to plot. By default, a new figure is made.
        log : bool
            Plot the logarithm of the counts
        **kwargs
            Passed on to `contourf`

        Returns
        -------
        fig, ax
        """
        axis_1 = axis_1 or self.PLOT_AXES[0]
        axis_2 = axis_2 or self.PLOT_AXES[1]
        fig, ax = get_axes(fig, ax)
        z = np.log10(self.data["cts"]) if log else self.data["cts"]

        cs = ax.contourf(self.data[axis_1], self.data[axis_2], z, **kwargs)
        ax.set(xlabel=axis_1, ylabel=axis_2)
        fig.colorbar(cs, label="Counts", ax=ax, shrink=0.9)

        return fig, ax


def get_axes(fig=None, ax=None):
    """The given axes, or those of the given figure, or else new ones."""
    if ax is None:
        ax = (fig or plt.figure()).gca()
    return ax.figure, ax


def average_neighbour_difference(array):
    """
    Average step between neighbouring elements of a 1D array.

    It is negative if the values decrease, and 0 if there is only one value.
    """
    if len(array) < 2:
        return 0.0
    return np.average(np.diff(array))
