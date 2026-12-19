import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
import datetime
import pathlib
from matplotlib.widgets import SpanSelector
from scipy.fft import fft, fftfreq
import seaborn as sns


ENERGY_COLUMNS = {"KE": "Kinetic Energy", "BE": "Binding Energy"}


class PhotoemissionSpectrum:
    """
    What `XPSpec` and `UVSpec` have in common: energies, fitting and plotting.

    The two file formats keep their header values on different lines, so each subclass
    reads its own header in `_read_header`.

    Parameters
    ----------
    file : str, os.path
        Filename of the .VMS file
    data_dir : str, os.path
        Directory of the data

    Attributes
    ----------
    metadata : dict
        Date, excitation energy, energy units and work function
    data : pd.DataFrame
        Kinetic energy, binding energy and counts
    fitting : dict
        The fits made with `fit`, by their ID
    """

    def __init__(self, file, data_dir="."):
        with open(os.path.join(data_dir, file)) as f:
            self.metadata, start_energy, energy_step = self._read_header(f)
            data = f.read().splitlines()

        counts = [float(i) for i in data[:-1]]
        energy = start_energy + np.arange(len(counts)) * energy_step
        self.data = pd.DataFrame(
            {
                "Kinetic Energy": energy,
                "Binding Energy": self.binding_energy(energy),
                "Counts": counts,
            }
        )
        self.fitting = {}

    def _read_header(self, f):
        """Return the metadata, start energy and energy step, with `f` at the data."""
        raise NotImplementedError

    def binding_energy(self, kinetic_energy):
        return -self.metadata["excitation_energy"] + kinetic_energy

    def kinetic_energy(self, binding_energy):
        return binding_energy + self.metadata["excitation_energy"]

    def fit(
        self,
        model,
        params,
        fit_region=None,
        method="least_squares",
        fit_ID=None,
        xunits="KE",
    ):
        """
        Fits experimental data to a model and parameters inputted by the user.

        Parameters
        ----------
        model : `lmfit.models.Model`
            Can be a custom-defined model, but more likely a pre-defined standard
            model like `lmfit.models.LorentzianModel` or `lmfit.models.GausianModel`.
        params : `lmfit.parameter.Parameters`
            A set of parameters that are required to fit a model. Should include a
            starting 'guess' value,
        fit_region : (float, float), optional
            Only fit the data between these energies
        method : str
            Fitting method of `lmfit`
        fit_ID : str, optional
            Name of this fit in `fitting`. The default is "fit_0", "fit_1" and so on.
        xunits : {"KE", "BE"}
            Whether `params` and `fit_region` are kinetic or binding energies
        """
        x = self.data[_energy_column(xunits)]
        if fit_ID is None:
            fit_ID = f"fit_{len(self.fitting)}"

        region = slice(None) if fit_region is None else x.between(*fit_region)
        result = model.fit(
            self.data["Counts"][region], params, x=x[region], method=method
        )
        self.fitting[fit_ID] = {
            "model": model,
            "params": params,
            "res": result,
            "fit_components": result.eval_components(x=x),
        }

    def plot(self, fig=None, ax=None, xunits="KE", **kwargs):
        """
        Plot the data, and every fit made with `fit` along with its components.

        Parameters
        ----------
        fig, ax : matplotlib Figure and Axes, optional
            Where to plot. By default, a new figure is made.
        xunits : {"KE", "BE"}
            Show kinetic or binding energy. Use the same as for the fits.
        **kwargs
            Passed on to `Axes.plot` for the data

        Returns
        -------
        fig, ax
        """
        units = _energy_column(xunits)
        if ax is None:
            fig, ax = plt.subplots()
        x = self.data[units]
        ax.plot(x, self.data["Counts"], ".", **kwargs)

        for fit_ID, fit in self.fitting.items():
            result, components = fit["res"], fit["fit_components"]
            # Constant models give a single number, so stretch it over the energies
            best_fit = np.broadcast_to(result.eval(result.params, x=x), len(x))
            ax.plot(x, best_fit, "-", color="red", label=f"{fit_ID} best fit")

            colours = sns.color_palette("colorblind", len(components))
            for colour, (name, y) in zip(colours, components.items()):
                ax.plot(
                    x,
                    np.broadcast_to(y, len(x)),
                    "--",
                    color=colour,
                    markersize=1,
                    label=f"{fit_ID} {name}",
                )

        ax.set(xlabel=units, ylabel="Intensity (a.u.)")
        ax.legend()
        return ax.figure, ax


class XPSpec(PhotoemissionSpectrum):
    """
    Reads X-ray Photoelectron Spectroscopy .VMS files.
    Keeps metadata and calculates kinetic energy and binding energy.

    Contains a wrapper for `lmfit` fitting of the peaks in the data.
    See `PhotoemissionSpectrum` for the parameters and attributes.
    """

    def _read_header(self, f):
        _skip_lines(f, 23)
        date = _read_date(f)
        _skip_lines(f, 13)
        excitation_energy = float(f.readline())
        _skip_lines(f, 8)
        work_function = float(f.readline())
        _skip_lines(f, 9)
        units = f.readline().strip()
        start_energy = float(f.readline())
        energy_step = float(f.readline())
        _skip_lines(f, 14)
        metadata = {
            "date": date,
            "excitation_energy": excitation_energy,
            "energy_units": units,
            "work_function": work_function,
        }
        return metadata, start_energy, energy_step


class UVSpec(PhotoemissionSpectrum):
    """
    Reads Ultraviolet Photoelectron Spectroscopy .VMS files.
    Keeps metadata and calculates kinetic energy and binding energy.

    Contains a wrapper for `lmfit` fitting of the peaks in the data.
    See `PhotoemissionSpectrum` for the parameters and attributes.
    """

    def _read_header(self, f):
        _skip_lines(f, 23)
        date = _read_date(f)
        _skip_lines(f, 21)
        work_function = float(f.readline())
        _skip_lines(f, 9)
        units = f.readline().strip()
        excitation_energy = float(f.readline())
        energy_step = float(f.readline())
        _skip_lines(f, 14)
        metadata = {
            "date": date,
            "excitation_energy": excitation_energy,
            "energy_units": units,
            "work_function": work_function,
        }
        # The scan starts at the excitation energy
        return metadata, excitation_energy, energy_step


def _skip_lines(f, n):
    for _ in range(n):
        f.readline()


def _read_date(f):
    year, month, day = (int(f.readline()) for _ in range(3))
    return datetime.date(year, month, day)


def _energy_column(xunits):
    if xunits not in ENERGY_COLUMNS:
        raise ValueError("Units not recognised!")
    return ENERGY_COLUMNS[xunits]

class THz:
    """
    Reads THz spectroscopy data from the setup of Sylvain Massabeau and
    Henri-Yves Jaffres. Allows to interactively plot the spectrum, select and region
    of the spectrum and subsequently view the FFT of the selected area.
    """

    def __init__(self, fID, data_dir=".", decimal="."):
        """
        This method initializes an instance of the THz class. The method takes
        two arguments: fID and data_dir. fID is an identifier that is used to
        search for a file in the data_dir directory. The method looks for a
        file that has fID in its name and reads it using the pandas read_csv
        function. The data is then stored in the data attribute of the
        class instance.
        """
        if isinstance(fID, str):
            self.data = pd.read_csv(
                os.path.join(data_dir, fID),
                delimiter="\t",
                names=["time", "Efield", "dE/dt"],
                dtype=float,
                decimal=decimal,
            )
        elif isinstance(fID, int):
            for file in os.listdir(data_dir):
                if str(fID) in file and file.endswith(".dat"):
                    self.data = pd.read_csv(
                        os.path.join(data_dir, file),
                        delimiter="\t",
                        names=["time", "Efield", "dE/dt"],
                        dtype=float,
                        decimal=decimal,
                    )
                    print(file)
                    break
        else:
            raise ImportError("fID not identified!")

    def interactive_fft(self):
        """
        This method generates an interactive plot of the Fourier transform of the
        data stored in the data attribute. The method creates a figure with two
        subplots - one for the time-domain signal and one for the frequency-domain
        signal. The time-domain signal is plotted using the data stored in the
        data attribute. The frequency-domain signal is initially empty. The method
        then creates a SpanSelector widget on the time-domain subplot that allows
        the user to select a region of interest. When a region is selected, the
        method calculates the Fourier transform of the selected region using the
        fft function from the numpy module. The frequency-domain signal is then
        updated with the calculated Fourier transform.
        """
        self.fig, self.ax = plt.subplots(2)

        self.ax[0].plot(
            self.data["time"],
            self.data["Efield"],
        )
        self.ax[0].set(xlabel="Time delay (ps)", ylabel="Intensity (a.u.)")
        self.ax[1].set(xlabel="Frequency (GHz)", ylabel="Intensity (a.u.)")

        (self.line,) = self.ax[1].plot([], [], color="red")
        self.ax[1].set_yscale("log")
        self.ax[1].set(xlim=(0, 4000))

        def onselect(vmin, vmax):
            self.idx1, self.idx2 = np.searchsorted(self.data["time"], (vmin, vmax))
            N = self.idx2 - self.idx1

            Ecrop = self.data["Efield"].values[self.idx1 : self.idx2]
            Tcrop = self.data["time"].values[self.idx1 : self.idx2]

            dt = Tcrop[1] - Tcrop[0]

            self.fE = fft(Ecrop)[1 : N // 2]
            self.fT = fftfreq(N, dt / 1e12)[1 : N // 2] / 1e9
            self.line.set_data(self.fT, np.abs(self.fE) / max(np.abs(self.fE)))

            # update figure
            self.ax[1].relim()
            self.ax[1].autoscale_view()
            self.fig.canvas.draw_idle()
            self.fig.canvas.flush_events()

        self.span = SpanSelector(
            self.ax[0],
            onselect,
            "horizontal",
            useblit=True,
            props=dict(alpha=0.5, facecolor="tab:blue"),
            interactive=True,
            drag_from_anywhere=True,
        )

        self.fig.show()

    def fixed_fft(self, bounds=None):
        """
        Fourier transform of the electric field.

        Parameters
        ----------
        bounds : (float, float), optional
            Only use the data between these times (ps). By default, all of it is used.

        Returns
        -------
        frequency : np.ndarray
            Frequencies in GHz
        intensity : np.ndarray
            The complex Fourier components
        """
        time = self.data["time"].values
        self.idx1, self.idx2 = 0, len(time)
        if bounds is not None:
            self.idx1, self.idx2 = np.searchsorted(time, bounds)

        N = self.idx2 - self.idx1
        dt = time[1] - time[0]
        Ecrop = self.data["Efield"].values[self.idx1 : self.idx2]
        self.fft = {
            "frequency": fftfreq(N, dt / 1e12)[1 : N // 2] / 1e9,
            "intensity": fft(Ecrop)[1 : N // 2],
        }
        return (self.fft["frequency"], self.fft["intensity"])


class PolarTHz:
    """
    Class that loads the angle-dependent THz emission of of a sample in positive and
    negative magnetic field
    """

    def __init__(
        self,
        data_dir_posB,
        data_dir_negB,
        angle_step,
        start_angle=0,
        sampleID=None,
        ftype=".dat",
        decimal=".",
    ):
        """
        Loading data here. Requires data for each magnetic field to be in separate folders,
        and that the angle step for each measurement set is the same.

        Parameters
        ----------
        data_dir_posB : str, os.path
            data directory for the angle-dependent measurements in +B magnetic field
        data_dir_negB : str, os.path
            data directory for the angle-dependent measurements in -B magnetic field
        angle_step : int
            angle step in degrees between each measurement of the angle dependence
        start_angle : int, optional
            Optional input of start angle in case you want to align it with a specific axis
        sampleID : str, optional
            The ID of the sample used in the measurement set
        ftype : str, optional
            filetype used to express THz emission data. Default is .dat
        """

        theta = []
        # load data for +B field
        posB_measure = {}
        for idx, filepath in enumerate(pathlib.Path(data_dir_posB).glob(f"*{ftype}")):
            theta.append(int(start_angle + idx * angle_step + 0.5))
            file = os.path.basename(filepath)
            posB_measure[f"{theta[idx]} deg"] = THz(
                file, data_dir=data_dir_posB, decimal=decimal
            )

        self.theta = np.array(theta)

        # load data for -B field
        negB_measure = {}
        for idx, filepath in enumerate(pathlib.Path(data_dir_negB).glob(f"*{ftype}")):
            file = os.path.basename(filepath)
            negB_measure[f"{theta[idx]} deg"] = THz(
                file, data_dir=data_dir_negB, decimal=decimal
            )

        self.measurements = pd.DataFrame({"+B": posB_measure, "-B": negB_measure})

    def magnetic(self, angle):
        """
        Calculates the magnetic signal of THz emission at a specific angle.

        Parameters
        ----------
        angle : int
            Angle of rotation of the sample w.r.t. the incident pump pulse polarisation
        """
        if angle not in self.theta:
            raise ValueError("Provided angle not in measured angles!")
        else:
            return (
                self.measurements["+B"][f"{angle} deg"].data["Efield"]
                - self.measurements["-B"][f"{angle} deg"].data["Efield"]
            ) / 2

    def nonmagnetic(self, angle):
        """
        Calculates the magnetic signal of THz emission at a specific angle.

        Parameters
        ----------
        angle : int
            Angle of rotation of the sample w.r.t. the incident pump pulse polarisation
        """
        if angle not in self.theta:
            raise ValueError("Provided angle not in measured angles!")
        else:
            return (
                self.measurements["+B"][f"{angle} deg"].data["Efield"]
                + self.measurements["-B"][f"{angle} deg"].data["Efield"]
            ) / 2

    def polar(self):
        """
        Calculate the peak-to-trough value of an emitted THz pulse as a function of angle
        """
        self.magnetic_pp = np.zeros(len(self.theta))
        self.nonmagnetic_pp = np.zeros(len(self.theta))

        for idx, a in enumerate(self.theta):
            mag = self.magnetic(a)
            self.magnetic_pp[idx] = max(mag) - min(mag)
            nonmag = self.nonmagnetic(a)
            self.nonmagnetic_pp[idx] = max(nonmag) - min(nonmag)

        return self.magnetic_pp, self.nonmagnetic_pp
