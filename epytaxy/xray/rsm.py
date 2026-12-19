"""X-ray diffraction reciprocal space maps."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import xrayutilities as xu
from matplotlib.colors import ListedColormap

from epytaxy.xray.rsm_files import RSMData, read_rsm
from epytaxy.xray.substrates import get_substrate

# eV. This corresponds to 1.5398 angstrom, slightly below Cu K-alpha1 (1.5406).
DEFAULT_ENERGY = 1240 / 0.154


class ReciprocalSpaceMap:
    """
    X-ray diffraction reciprocal space map.

    Reads Rigaku .ras and .rasx, PANalytical .xrdml and Rigaku text files. To
    construct a map you need to know which reflection was measured, and the in-plane
    and out-of-plane substrate directions that span the scattering plane. The
    substrate material gives the expected position of its peak, which is used to
    correct the experimental offsets in omega and 2theta.

    Parameters
    ----------
    ref_hkl : 3-tuple (h, k, l)
        Reciprocal lattice vector of the reflection that was measured.
    ip_hkl : 3-tuple
        Reciprocal lattice vector of the in-plane substrate direction that is also
        along the x-ray propagation direction.
    oop_hkl : 3-tuple
        Reciprocal lattice vector of the out-of-plane substrate normal direction.
    substrate_mat : str or xrayutilities.materials.Crystal
        Abbreviation of the substrate compound (see `epytaxy.xray.substrates`), or
        your own crystal.
    filepath : str or os.PathLike, optional
        Map to load with `load_sub`. Without it the map starts empty.
    delta : (float, float), optional
        Offset in omega and 2theta to use instead of the fitted one.
    verbose : bool
        Print and plot the result of the alignment.
    geometry : {"hi_lo", "lo_hi", "real"}
        Scattering geometry, see `xrayutilities.HXRD`.
    wavelength : float or str, optional
        Wavelength in angstrom, or a name such as "CuKa1". The default is 1.5398
        angstrom.
    **kwargs
        Passed on to `xrayutilities.HXRD`.

    Attributes
    ----------
    omega, tt, data : list of np.ndarray
        Angles (degrees) and intensities, with one entry for each loaded file. Each
        array has one row per point along a line scan and one column per line scan.
    qx, qy, qz : list of np.ndarray
        The same points in reciprocal space (1/angstrom). qy is in-plane, along
        `ip_hkl`, and qz is out-of-plane, along `oop_hkl`.
    delta : (float, float)
        Experimental offset in omega and 2theta.
    theoOm, theoTT : float
        Expected omega and 2theta of the substrate peak.
    p : sequence
        Parameters of the most recent peak fit: x centre, y centre, x sigma, y sigma,
        amplitude, background, angle.
    meta : dict
        Metadata of the most recently loaded file.
    gridder : xrayutilities.Gridder2D
        The regridded data, after calling `plotQ`.
    substrate, hxrd
        The `xrayutilities` crystal and diffraction experiment.

    Notes
    -----
    Some substrates are orthorhombic, and as such the orthorhombic reciprocal lattice
    vectors must be used.

    Examples
    --------
    >>> rsm = ReciprocalSpaceMap((0, 0, 2), (0, 1, 0), (0, 0, 1), "STO", "map.ras")
    >>> fig, ax = rsm.plotQ(100, 100, 3, 0, nlev=50)
    """

    def __init__(
        self,
        ref_hkl,
        ip_hkl,
        oop_hkl,
        substrate_mat,
        filepath=None,
        delta=None,
        verbose=False,
        geometry="hi_lo",
        wavelength=None,
        **kwargs,
    ):
        self.omega, self.tt, self.data = [], [], []
        self.qx, self.qy, self.qz = [], [], []
        self.meta = {}
        self.delta = None
        self.p = None
        self.gridder = None
        self.filepath = self.filename = None

        self.rsmRef = ref_hkl
        self.iHKL = ip_hkl
        self.oHKL = oop_hkl
        self.substrateMat = substrate_mat
        self.substrate = get_substrate(substrate_mat)
        beam = {"en": DEFAULT_ENERGY} if wavelength is None else {"wl": wavelength}
        self.hxrd = xu.HXRD(
            self.substrate.Q(*(int(i) for i in ip_hkl)),
            self.substrate.Q(*(int(i) for i in oop_hkl)),
            geometry=geometry,
            **beam,
            **kwargs,
        )
        self.theoOm, _, _, self.theoTT = self.hxrd.Q2Ang(self.substrate.Q(ref_hkl))

        if filepath:
            self.load_sub(filepath, delta=delta, verbose=verbose)

    # -- loading ------------------------------------------------------------------

    def load_sub(self, filepath=None, delta=None, verbose=False, frange=None):
        """
        Load a map that contains the substrate peak, and align it to that peak.

        Parameters
        ----------
        filepath : str or os.PathLike, optional
            File to load. Opens a file dialog if it is not given.
        delta : (float, float), optional
            Offset in omega and 2theta to use instead of the fitted one.
        verbose : bool
            Print and plot the result of the alignment.
        frange : (float, float), optional
            Look for the peak within this distance (1/angstrom, in-plane and
            out-of-plane) of its expected position. By default, the fit starts at the
            most intense point.
        """
        filepath = filepath or self.open_dialogue()
        scan = read_rsm(filepath)
        if scan.q is None:
            scan.q = self._align(scan, delta, verbose, frange)
        self.filepath = filepath
        self.filename = Path(filepath).stem
        self._add(scan)

    def load_film(self, filepath=None, delta=None, verbose=False):
        """
        Load a map of the film that was measured separately from the substrate.

        Parameters
        ----------
        filepath : str or os.PathLike, optional
            File to load. Opens a file dialog if it is not given.
        delta : (float, float), optional
            Offset in omega and 2theta. The default is the offset of the substrate.
        verbose : bool
            Print the shape of the map.

        Returns
        -------
        omega, two_theta, intensity : np.ndarray
        """
        scan = read_rsm(filepath or self.open_dialogue())
        if scan.q is None:
            delta = self.delta if delta is None else delta
            if delta is None:
                raise ValueError(
                    "The angular offset is not known yet. Load the substrate first with "
                    "load_sub, or pass delta=(omega offset, 2theta offset)."
                )
            scan.q = self.hxrd.Ang2Q(scan.omega, scan.two_theta, delta=delta)
        if verbose:
            print(f"Loaded {scan.intensity.shape[1]} scans of {len(scan.omega)} points")
        self._add(scan)
        return scan.omega, scan.two_theta, scan.intensity

    def _add(self, scan):
        self.meta = scan.metadata
        self.omega.append(scan.omega)
        self.tt.append(scan.two_theta)
        self.data.append(scan.intensity)
        for stored, new in zip((self.qx, self.qy, self.qz), scan.q):
            stored.append(new)

    def open_dialogue(self):
        """Ask for a file with a dialog window and return its path."""
        # Imported here so that the package also works where Tk is not installed
        import tkinter as tk
        from tkinter import filedialog

        root = tk.Tk()
        root.withdraw()
        filepath = filedialog.askopenfilename()
        root.destroy()
        if not filepath:
            raise ValueError("No file was selected")
        return filepath

    # -- alignment ----------------------------------------------------------------

    def align_sub_peak(self, frange=None, delta=None, verbose=False):
        """
        Redo the alignment of the first map, for example with another `frange`.

        See `load_sub` for the parameters. This updates the first map and the offset
        used for films that are loaded afterwards. Films that are already loaded keep
        the offset they were loaded with.

        Returns
        -------
        p : sequence
            Parameters of the fitted peak
        (qx, qy, qz) : tuple of np.ndarray
        """
        scan = RSMData(self.omega[0], self.tt[0], self.data[0])
        q = self._align(scan, delta, verbose, frange)
        self.qx[0], self.qy[0], self.qz[0] = q
        return self.p, q

    def _align(self, scan, delta, verbose, frange):
        """Fit the substrate peak, store the offset and return (qx, qy, qz)."""
        if frange is None:
            peak = np.unravel_index(np.argmax(scan.intensity), scan.intensity.shape)
            start = scan.omega[peak], scan.two_theta[peak]
            options = {}
        else:
            start = self.theoOm, self.theoTT
            options = {"frange": frange}

        # The plot that xrayutilities can make itself fails with matplotlib >= 3.10
        om, tt, self.p, _ = xu.analysis.fit_bragg_peak(
            scan.omega,
            scan.two_theta,
            scan.intensity,
            *start,
            self.hxrd,
            plot=False,
            **options,
        )
        self.delta = (om - self.theoOm, tt - self.theoTT) if delta is None else delta

        if verbose:
            print(f"experimental omega = {om}")
            print(f"experimental 2theta = {tt}")
            print(f"theoretical omega = {self.theoOm}")
            print(f"theoretical 2theta = {self.theoTT}")
            print(f"delta = {self.delta}")
            self._plot_alignment(scan)

        return self.hxrd.Ang2Q(scan.omega, scan.two_theta, delta=self.delta)

    def _plot_alignment(self, scan, width=0.03):
        """Plot the fitted substrate peak over the measured one, before correction."""
        _, qy, qz = self.hxrd.Ang2Q(scan.omega, scan.two_theta)
        fig, ax = plt.subplots(layout="tight")
        ax.contourf(qy, qz, xu.maplog(scan.intensity, 4, 0), 35)
        fit = xu.math.Gauss2d(qy, qz, *self.p)
        ax.contour(qy, qz, xu.maplog(fit, 4, 0), 8, colors="k", linestyles="solid")
        ax.set(
            xlim=(self.p[0] - width, self.p[0] + width),
            ylim=(self.p[1] - width, self.p[1] + width),
            xlabel=r"$q_{ip}$ ($\AA^{-1}$)",
            ylabel=r"$q_{oop}$ ($\AA^{-1}$)",
            title="Fit of the substrate peak",
        )

    # -- plotting -----------------------------------------------------------------

    def plot2d(self, ax=None, **kwargs):
        """
        Plot the logarithm of the intensity against omega and 2theta.

        Parameters
        ----------
        ax : matplotlib.axes.Axes, optional
            Axes to plot on. By default, a new figure is made.
        **kwargs
            Passed on to `contourf`.

        Returns
        -------
        ax : matplotlib.axes.Axes
        """
        new_figure = ax is None
        if new_figure:
            _, ax = plt.subplots(layout="tight")

        for omega, tt, data in zip(self.omega, self.tt, self.data):
            ax.contourf(omega, tt, np.log10(data), **kwargs)

        ax.set_xlabel(r"$\omega$")
        ax.set_ylabel(r"2$\theta$-$\omega$")
        if new_figure:
            ax.figure.show()
        return ax

    def plotQ(
        self,
        xGrid,
        yGrid,
        dynLow,
        dynHigh,
        fig=None,
        ax=None,
        nlev=None,
        show_title=False,
        axlabels="hkl",
        in_plane=False,
        **kwargs,
    ):
        """
        Plot the map in reciprocal space.

        The measured points are not on a regular grid in reciprocal space, so they are
        first averaged into the bins of one. All loaded maps are combined.

        Parameters
        ----------
        xGrid, yGrid : int
            Number of bins in x and y
        dynLow : float
            Lower limit of the colour scale, in decades below the maximum intensity
        dynHigh : float
            Upper limit of the colour scale, in decades below the maximum intensity
        fig, ax : matplotlib Figure and Axes, optional
            Where to plot. By default, a new figure is made.
        nlev : int or sequence, optional
            Number of contour levels, or the levels themselves
        show_title : bool
            Use the name of the substrate file as title
        axlabels : {"hkl", "ipoop"}
            Label the axes with the substrate directions, or with "ip" and "oop"
        in_plane : bool
            Plot qx instead of qz on the y axis
        **kwargs
            Passed on to `contourf`

        Returns
        -------
        fig, ax
        """
        if ax is None:
            if fig is None:
                fig = plt.figure(layout="tight")
            ax = fig.add_subplot()
        fig = ax.figure
        if show_title:
            ax.set_title(self.filename)

        kwargs.setdefault("cmap", _white_background_cmap())
        if nlev is not None:
            kwargs["levels"] = nlev

        x, y = self.qy, (self.qx if in_plane else self.qz)
        self.gridder = xu.Gridder2D(xGrid, yGrid)
        self.gridder.KeepData(True)
        self.gridder.dataRange(
            min(q.min() for q in x),
            max(q.max() for q in x),
            min(q.min() for q in y),
            max(q.max() for q in y),
        )
        for x_map, y_map, data in zip(x, y, self.data):
            self.gridder(x_map.ravel(), y_map.ravel(), data.ravel())

        contours = ax.contourf(
            self.gridder.xaxis,
            self.gridder.yaxis,
            xu.maplog(self.gridder.data, dynLow, dynHigh).T,
            **kwargs,
        )
        contours.set_edgecolor("face")

        if axlabels == "ipoop":
            ax.set(xlabel="$q_{ip}$", ylabel="$q_{oop}$")
        else:
            ax.set(xlabel=_q_label(self.iHKL), ylabel=_q_label(self.oHKL))
        return fig, ax

    def find_nearest(self, array, value):
        """The element of `array` that is closest to `value`."""
        array = np.asarray(array)
        return array[np.abs(array - value).argmin()]

    # -- peak fitting -------------------------------------------------------------

    def fit_zoom_peak(self, angPlot, dataset=0):
        """
        Fit a 2D Gaussian to the part of a `plot2d` plot that is currently visible.

        Zoom in on the peak first. The fit is drawn on the plot as contour lines.

        Parameters
        ----------
        angPlot : matplotlib.axes.Axes
            Axes returned by `plot2d`
        dataset : int
            Which of the loaded maps to fit

        Returns
        -------
        contours : matplotlib.contour.QuadContourSet
        params : np.ndarray
            Centre omega, centre 2theta, sigma omega, sigma 2theta, amplitude,
            background and angle. Also stored as `p`.
        cov : np.ndarray
            Covariance matrix of the parameters
        """
        contours, self.p, cov = _fit_visible_peak(
            angPlot,
            self.omega[dataset],
            self.tt[dataset],
            self.data[dataset],
            sigma=0.1,
        )
        return contours, self.p, cov

    def fit_zoom_Qpeak(self, angPlot, verbose=False):
        """
        Fit a 2D Gaussian to the part of a `plotQ` plot that is currently visible.

        Zoom in on the peak first. The fit is drawn on the plot as contour lines.

        The fit uses the binned data, so the widths are only meaningful if the peak is
        several bins wide. Increase xGrid and yGrid in `plotQ` if it is not.

        Parameters
        ----------
        angPlot : matplotlib.axes.Axes
            Axes returned by the most recent `plotQ`
        verbose : bool
            Print the fit parameters

        Returns
        -------
        contours : matplotlib.contour.QuadContourSet
        params : np.ndarray
            Centre x, centre y, sigma x, sigma y, amplitude, background and angle.
            Also stored as `p`.
        cov : np.ndarray
            Covariance matrix of the parameters
        """
        if self.gridder is None:
            raise ValueError("Call plotQ first: the fit uses its regridded data")
        x, y = np.meshgrid(self.gridder.xaxis, self.gridder.yaxis)
        contours, self.p, cov = _fit_visible_peak(
            angPlot, x, y, self.gridder.data.T, sigma=0.01
        )
        if verbose:
            print(f"fit params = {self.p}")
        return contours, self.p, cov

    # -- export -------------------------------------------------------------------

    def to_csv(self, fname=None):
        """
        Save omega, 2theta and intensity as columns of a .csv file.

        All loaded maps are written to the same file, one after the other.

        Parameters
        ----------
        fname : str or os.PathLike, optional
            The default is the name of the substrate file followed by
            "_CSVoutput.csv", in the current directory.
        """
        if fname is None:
            fname = f"{self.filename}_CSVoutput.csv"
        columns = [
            np.concatenate([a.ravel() for a in arrays])
            for arrays in (self.omega, self.tt, self.data)
        ]
        np.savetxt(
            fname,
            np.column_stack(columns),
            delimiter=",",
            header="omega,two_theta,intensity",
            comments="",
        )


def _fit_visible_peak(ax, x, y, z, sigma):
    """
    Fit a 2D Gaussian to the points within the limits of `ax` and draw it there.

    `x`, `y` and `z` are 2D arrays of the same shape, and `sigma` is the first guess
    for both widths. Returns the contours, the parameters and their covariance.
    """
    limits = {"xlim": ax.get_xlim(), "ylim": ax.get_ylim()}
    xlim, ylim = sorted(limits["xlim"]), sorted(limits["ylim"])
    visible = (x > xlim[0]) & (x < xlim[1]) & (y > ylim[0]) & (y < ylim[1])
    if np.count_nonzero(visible) < 8:
        raise ValueError("Too few points are visible to fit a peak. Zoom out a little.")

    peak = np.unravel_index(np.argmax(np.where(visible, z, -np.inf)), z.shape)
    start = [x[peak], y[peak], sigma, sigma, z[peak], 1, 0]
    params, cov = xu.math.fit.fit_peak2d(
        x, y, z, start, [*xlim, *ylim], xu.math.Gauss2d
    )
    contours = ax.contour(
        x, y, xu.math.Gauss2d(x, y, *params), levels=8, colors="k", linestyles="solid"
    )
    ax.set(**limits)  # drawing the contours can change the limits
    return contours, params, cov


def _white_background_cmap():
    """The reversed magma colormap, with the lowest 8 % replaced by white."""
    colours = plt.get_cmap("magma_r", 256)(np.linspace(0, 1, 256))
    colours[:20] = 1
    return ListedColormap(colours)


def _q_label(hkl):
    """Axis label for a direction, with a bar over negative indices."""
    indices = "".join(f"\\bar{{{-i}}}" if i < 0 else str(i) for i in hkl)
    return f"$q_{{[{indices}]}}$"
