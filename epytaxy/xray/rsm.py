"""X-ray diffraction reciprocal space maps."""

import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import xrayutilities as xu
from matplotlib.colors import ListedColormap

from epytaxy.xray.rsm_files import read_rsm
from epytaxy.xray.substrates import get_substrate


class ReciprocalSpaceMap:
    """
    X-ray diffraction reciprocal space map.

    This class reads PANAlytical .xrdml files and Rigaku .ras files. When
    constructing an instance of this object, one needs to know the
    reciprocal lattice reflection that was measured, the in-plane and
    out-of-plane substrate directions to construct the scattering plane, and
    the substrate material to get expected RSM points to correct data for
    experimental omega and 2theta offsets.

    Parameters
    ----------
    ref_hkl         :   3-tuple (h,k,l)
        Reciprocal lattice vector of the reciprocal lattice reflection that is measured.
    ip_hkl          :   3-tuple
        Reciprocal lattice vector of the in-plane substrate direction that is also along
        the x-ray propagation direction.
    oop_hkl         :   3-tuple
        Reciprocal lattice vector of the out-of-plane substrate normal direction.
    substrate_mat   :   str or xrayutilities.materials.Crystal
        Abbreviation of the substrate compound (see `epytaxy.xray.substrates`), or
        your own crystal.
    filepath        :   str, optional
        Filepath for the reciprocal space map file. If None, this loads an empty
        ReciprocalSpaceMap that can be populated with the `self.load_sub`
        function.

    Attributes
    ----------
    omega   :   np.ndarray or list of np.ndarrays



    Notes
    ----------
    Some substrates are orthorhombic, and as such the orthorhombic
    reciprocal lattice vectors must be used.
    """

    def __init__(
        self, ref_hkl, ip_hkl, oop_hkl, substrate_mat, filepath=None, **kwargs
    ):
        # omega 2theta and data arrays. Omega and 2theta are 1D arrays while data is a 2D array with dimensions of omega and 2theta
        self.omega = []
        self.tt = []
        self.data = []
        self.meta = {}
        self.delta = []
        self.theoOm, self.theoTT = [], []
        self.qx, self.qy, self.qz = [], [], []
        self.omCorr, self.ttCorr = [], []
        self.gridder = []
        self.rsmRef = []
        self.iHKL = ip_hkl
        self.oHKL = oop_hkl
        self.h, self.k, self.l = 0, 0, 0
        self.maxInt = 0
        self.p = []
        self.substrateMat = substrate_mat
        self.rsmRef = ref_hkl
        self._num_datasets = 0

        [self.substrate, self.hxrd] = self.initialise_substrate(wl="CuKa12", **kwargs)

        if filepath:
            self.load_sub(filepath, **kwargs)

    def load_sub(self, filepath=None, delta=None, verbose=False, **kwargs):

        self.filepath = filepath
        if filepath is None:
            self.filepath = self.open_dialogue()  # open GUI for user to select file
        self.filename = Path(self.filepath).stem

        scan = read_rsm(self.filepath)
        self.meta = scan.metadata
        self.omega.append(scan.omega)
        self.tt.append(scan.two_theta)
        self.data.append(scan.intensity)
        if scan.q is None:
            self.p, [qx, qy, qz] = self.align_sub_peak(delta=delta, verbose=verbose)
        else:
            qx, qy, qz = scan.q
        self._update_q_ranges(qx, qy, qz)
        self.qx.append(qx)
        self.qy.append(qy)
        self.qz.append(qz)
        self._num_datasets += 1

    def load_film(self, filepath=None, delta=None, verbose=False):
        """
        Load film RSM file separately from substrate

        Applies same experimental offset as substrate file

        Parameters
        ----------
        filepath    :   str
                filepath to film RSM file
        """
        self.multi_file = True

        if delta is None:
            delta = self.delta

        if filepath is None:
            filepath = self.open_dialogue()

        scan = read_rsm(filepath)
        self.meta = scan.metadata
        self.omega.append(scan.omega)
        self.tt.append(scan.two_theta)
        self.data.append(scan.intensity)
        if scan.q is None:
            qx, qy, qz = self.hxrd.Ang2Q(scan.omega, scan.two_theta, delta=delta)
        else:
            qx, qy, qz = scan.q
        self._update_q_ranges(qx, qy, qz)

        self.qx.append(qx)
        self.qy.append(qy)
        self.qz.append(qz)
        self._num_datasets += 1

        return scan.omega, scan.two_theta, scan.intensity

    def plot2d(self, ax=None, **kwargs):
        if ax is None:
            fig, ax = plt.subplots(layout="tight")

        om = np.array(self.omega)
        tt = np.array(self.tt)
        if om.ndim == 1 and tt.ndim == 1:
            om, tt = np.meshgrid(self.omega, self.tt)
        elif om.ndim != tt.ndim:
            print(
                "Error. omega and twotheta arrays must have same dimension. dim(omega) = "
                + str(om.shape)
                + "and dim(tt) = "
                + str(tt.shape)
            )

        for i in range(self._num_datasets):
            a = ax.contourf(self.omega[i], self.tt[i], np.log10(self.data[i]), **kwargs)

        ax.set_xlabel(r"$\omega$")
        ax.set_ylabel(r"2$\theta$-$\omega$")
        fig.show()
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
        Plots X-ray diffraction mesh scan in reciprocal space.
        First needs to nonlinearly regrid the angular data into reciprocal space
        and plot this.

        Parameters
        ----------
        xGrid   :   int
                number of x bins for regridding data
        yGrid   :   int
                number of y bins for regridding data
        dynLow  :   float
                soft lower limit for intensity colorscale. Equivalent to 10^-(dynLow)
        dynHigh :   float
                soft upper limit for intensity colorscale. Equivalent to 10^(dynHigh)
        """

        if ax is None or fig is None:
            fig, ax = plt.subplots(layout="tight")

        if show_title == True:
            ax.set_title(self.filename)

        if "cmap" not in kwargs.keys():
            # Generate new colormap for RSM display
            rainbow = plt.get_cmap("magma_r", 256)
            newcolors = rainbow(np.linspace(0, 1, 256))
            white = np.array([1, 1, 1, 1])
            newcolors[:20, :] = white
            kwargs["cmap"] = ListedColormap(newcolors)

        self.gridder = xu.Gridder2D(xGrid, yGrid)
        self.gridder.KeepData(True)
        self.gridder.dataRange(
            self._gridder_ymin,
            self._gridder_ymax,
            self._gridder_zmin,
            self._gridder_zmax,
        )
        if in_plane:
            # If multiple datasets have been loaded, add each one to gridder
            for d in range(self._num_datasets):
                x = self.qy[d].ravel()
                y = self.qx[d].ravel()
                z = self.data[d].ravel()
                self.gridder(x, y, z)
        else:
            # If multiple datasets have been loaded, add each one to gridder
            for d in range(self._num_datasets):
                x = self.qy[d].ravel()
                y = self.qz[d].ravel()
                z = self.data[d].ravel()
                self.gridder(x, y, z)

        intHigh = np.argmax(self.gridder.data)
        intMin = np.argmin(self.gridder.data)
        dynhigh = np.rint(np.log10(intHigh))

        INT = xu.maplog(self.gridder.data, dynLow, dynHigh)
        im = ax.contourf(
            self.gridder.xaxis, self.gridder.yaxis, np.transpose(INT), nlev, **kwargs
        )
        im.set_edgecolor("face")
        if axlabels == "ipoop":
            xlabel = "$q_{ip}$"
            ylabel = "$q_{oop}$"
            ax.set_xlabel(xlabel)
            ax.set_ylabel(ylabel)
        else:
            xlabel = ["\\bar{" + str(-i) + "}" if i < 0 else str(i) for i in self.iHKL]
            ylabel = ["\\bar{" + str(-i) + "}" if i < 0 else str(i) for i in self.oHKL]
            ax.set_xlabel(
                r"$q_{[" + xlabel[0] + "" + xlabel[1] + "" + xlabel[2] + "]}$"
            )
            ax.set_ylabel(
                r"$q_{[" + ylabel[0] + "" + ylabel[1] + "" + ylabel[2] + "]}$"
            )
            ax.tick_params(axis="both", which="major")

        return fig, ax

    def find_nearest(self, array, value):
        array = np.asarray(array)
        idx = (np.abs(array - value)).argmin()
        return array[idx]

    def initialise_substrate(self, geometry="hi_lo", **kwargs):
        energy = 1240 / 0.154
        substrate = get_substrate(self.substrateMat)
        hxrd = xu.HXRD(
            substrate.Q(int(self.iHKL[0]), int(self.iHKL[1]), int(self.iHKL[2])),
            substrate.Q(int(self.oHKL[0]), int(self.oHKL[1]), int(self.oHKL[2])),
            en=energy,
            geometry=geometry,
            **kwargs,
        )
        return [substrate, hxrd]

    def align_sub_peak(self, frange=None, delta=None, verbose=False, **kwargs):
        nchannel = 255
        chpdeg = (
            nchannel / 2.511
        )  # 2.511 degrees is angular acceptance of xrays to detector
        center_ch = 128

        indexMax = np.argmax(self.data)
        self.maxInt = indexMax

        data = np.array(self.data)
        tupleIndex = np.unravel_index(
            indexMax, (len(self.data[0][:, 0]), len(self.data[0][0, :]))
        )

        [self.theoOm, dummy, dummy, self.theoTT] = self.hxrd.Q2Ang(
            self.substrate.Q(self.rsmRef)
        )
        exp_tt = self.tt[0][tupleIndex[0], tupleIndex[1]]
        exp_om = self.omega[0][tupleIndex[0], tupleIndex[1]]

        plot = False
        if verbose:
            plot = True

        if frange:
            exp_om, exp_tt, p, cov = xu.analysis.fit_bragg_peak(
                self.omega[0],
                self.tt[0],
                self.data[0],
                self.theoOm,
                self.theoTT,
                self.hxrd,
                plot=plot,
                frange=frange,
            )
        else:
            exp_om, exp_tt, p, cov = xu.analysis.fit_bragg_peak(
                self.omega[0],
                self.tt[0],
                self.data[0],
                exp_om,
                exp_tt,
                self.hxrd,
                plot=plot,
            )

        self.hxrd.Ang2Q.init_linear("y+", center_ch, nchannel, chpdeg=chpdeg)

        if delta is None:
            self.delta = (exp_om - self.theoOm, exp_tt - self.theoTT)
        else:
            self.delta = delta

        if verbose:
            print("experimental omega = " + str(exp_om))
            print("experimental tt = " + str(exp_tt))
            print("theoretical omega = " + str(self.theoOm))
            print("theoretical 2theta = " + str(self.theoTT))

            print("delta = " + str(self.delta))

        [qx, qy, qz] = self.hxrd.Ang2Q(self.omega[0], self.tt[0], delta=self.delta)

        return p, [qx, qy, qz]

    def fit_zoom_peak(self, angPlot, *kwargs):

        yminInd = (np.abs(self.tt[:, 0] - angPlot.get_ylim()[0])).argmin()
        ymaxInd = (np.abs(self.tt[:, 0] - angPlot.get_ylim()[1])).argmin()
        xminInd = (np.abs(self.omega[0, :] - angPlot.get_xlim()[0])).argmin()
        xmaxInd = (np.abs(self.omega[0, :] - angPlot.get_xlim()[1])).argmin()

        fitRange = [
            self.data[0, xminInd],
            self.data[0, xmaxInd],
            self.data[yminInd, 0],
            self.data[ymaxInd, 0],
        ]

        tupleIndex = np.unravel_index(
            np.argmax(self.data[yminInd:ymaxInd, xminInd:xmaxInd].flatten()),
            (len(self.data[yminInd:ymaxInd, 0]), len(self.data[0, xminInd:xmaxInd])),
        )

        cropOm = self.omega[yminInd:ymaxInd, xminInd:xmaxInd]
        cropTT = self.tt[yminInd:ymaxInd, xminInd:xmaxInd]
        cropData = self.data[yminInd:ymaxInd, xminInd:xmaxInd]

        xC = cropOm[tupleIndex]
        yC = cropTT[tupleIndex]
        amp = self.data[tupleIndex]
        xSigma = 0.1
        ySigma = 0.1
        angle = 0
        background = 1
        self.p = [xC, yC, xSigma, ySigma, amp, background, angle]

        fitRange = [
            self.omega[0, xminInd],
            self.omega[0, xmaxInd],
            self.tt[yminInd, 0],
            self.tt[ymaxInd, 0],
        ]
        print(fitRange)

        fitParams, cov = xu.math.fit.fit_peak2d(
            self.omega[:, 0],
            self.tt[:, 0],
            self.data,
            self.p,
            fitRange,
            xu.math.Gauss2d,
        )

        cl = angPlot.contour(
            self.omega[0, xminInd:xmaxInd],
            self.tt[yminInd:ymaxInd, 0],
            np.log10(
                xu.math.Gauss2d(
                    self.omega[yminInd:ymaxInd, xminInd:xmaxInd],
                    self.tt[yminInd:ymaxInd, xminInd:xmaxInd],
                    *fitParams,
                )
            ),
            8,
            colors="k",
            linestyles="solid",
        )

        return cl, fitParams, cov

    def fit_zoom_Qpeak(self, angPlot, verbose=False, *kwargs):

        yminInd = (np.abs(self.gridder.yaxis[:] - angPlot.get_ylim()[0])).argmin()
        ymaxInd = (np.abs(self.gridder.yaxis[:] - angPlot.get_ylim()[1])).argmin()
        xminInd = (np.abs(self.gridder.xaxis[:] - angPlot.get_xlim()[0])).argmin()
        xmaxInd = (np.abs(self.gridder.xaxis[:] - angPlot.get_xlim()[1])).argmin()
        crop_qy = self.gridder.xaxis[xminInd:xmaxInd]
        crop_qz = self.gridder.yaxis[yminInd:ymaxInd]
        crop_data = self.gridder.data[xminInd:xmaxInd, yminInd:ymaxInd]

        fitRange = [
            self.gridder.xaxis[xminInd],
            self.gridder.xaxis[xmaxInd],
            self.gridder.yaxis[yminInd],
            self.gridder.yaxis[ymaxInd],
        ]
        print(fitRange)

        max_idx = np.unravel_index(
            np.argmax(crop_data.flatten()), shape=(len(crop_qy), len(crop_qz))
        )

        crop_qy_mesh, crop_qz_mesh = np.meshgrid(crop_qy, crop_qz)
        x_mesh, y_mesh = np.meshgrid(self.gridder.xaxis, self.gridder.yaxis)
        xC = crop_qy[max_idx[0]]
        yC = crop_qz[max_idx[1]]
        amp = self.gridder.data[max_idx]
        xSigma = 0.01
        ySigma = 0.01
        angle = 0
        background = 1
        self.p = [xC, yC, xSigma, ySigma, amp, background, angle]

        pfit, cov = xu.math.fit.fit_peak2d(
            x_mesh, y_mesh, self.gridder.data.T, self.p, fitRange, xu.math.Gauss2d
        )

        if verbose:
            print("------------- DEBUGGING -----------")
            print("QxGrid size = " + str(crop_qy_mesh.shape))
            print("QzGrid size = " + str(crop_qz_mesh.shape))
            print("cropData size = " + str(crop_data.shape))
            print("fit params = " + str(pfit))

        cl = angPlot.contour(
            self.gridder.xaxis,
            self.gridder.yaxis,
            xu.math.Gauss2d(x_mesh, y_mesh, *pfit),
            levels=8,
            colors="k",
            linestyles="solid",
        )

        return cl, pfit, cov

    def _update_q_ranges(self, qx, qy, qz):
        """
        Checks min and max q range of loaded data to see if it exceeds
        previously loaded data (if there is any) and updates global
        min and max

        Parameters
        ----------
        qx  :
        """

        xmin = min(qx.flatten())
        xmax = max(qx.flatten())
        ymin = min(qy.flatten())
        ymax = max(qy.flatten())
        zmin = min(qz.flatten())
        zmax = max(qz.flatten())
        print(ymin)
        print(ymax)
        if self._num_datasets > 0:
            if xmin < self._gridder_xmin:
                self._gridder_xmin = xmin
            elif xmax > self._gridder_xmax:
                self._gridder_xmax = xmax
            if ymin < self._gridder_ymin:
                self._gridder_ymin = ymin
            elif ymax > self._gridder_ymax:
                self._gridder_ymax = ymax
            if zmin < self._gridder_zmin:
                self._gridder_zmin = zmin
            elif zmax > self._gridder_zmax:
                self._gridder_zmax = zmax
        else:
            self._gridder_xmin = xmin
            self._gridder_xmax = xmax
            self._gridder_ymin = ymin
            self._gridder_ymax = ymax
            self._gridder_zmin = zmin
            self._gridder_zmax = zmax

    def open_dialogue(self):
        # Imported here so that the package also works where Tk is not installed
        import tkinter as tk
        from tkinter import filedialog

        root = tk.Tk()
        root.withdraw()
        filepath = filedialog.askopenfilename()
        filename = os.path.basename(filepath)
        return filepath

    def to_csv(self, fname=None):
        if fname is None:
            fname = self.filename + "_CSVoutput.csv"

        tmp = np.array([self.omega.flatten(), self.tt.flatten(), self.data.flatten()])
        np.savetxt(fname, tmp, delimiter=",")
