import os
import re

import dateutil.parser
import matplotlib.pyplot as plt
import numpy as np

from epytaxy.neutron.linescans import LinescanRSM, average_neighbour_difference


class NIST_TripleAxis:
    """
    Class to represent a datafile from BT4 or SPINS.


    """

    def __init__(self, file_name, data_dir=None):

        if file_name.endswith(".bt4"):
            self.instrument = "BT4"
        elif file_name.endswith(".ng5"):
            self.instrument = "SPINS"
        else:
            raise ValueError("Wrong filetype. Must end with '.bt4' or 'ng5'.")

        if data_dir:
            self.file_dir = os.path.join(file_name, data_dir)
        else:
            self.file_dir = file_name

        self.cat = NIST_Catalogue(self.file_dir)

        self.scan_axis = []
        self.q_x = self.cat.qx
        self.q_y = self.cat.qy
        self.q_z = self.cat.qz
        self.cts = self.cat.counts
        self.q_mag = np.sqrt(self.cat.qx**2 + self.cat.qy**2 + self.cat.qz**2)

        if self.cat.scan_units == "Q":
            self.average_qx = np.average(self.cat.qx)
            self.average_qy = np.average(self.cat.qy)
            self.average_qz = np.average(self.cat.qz)
        elif self.cat.scan_units == "B":
            self.average_a3 = np.average(self.cat.a3)
            self.average_a4 = np.average(self.cat.a4)

        for axis in ["qx", "qy", "qz"]:
            if abs(average_neighbour_difference(getattr(self.cat, axis))) > 1e-4:
                self.scan_axis.append(axis)

    def plot(self, axis=None, fig=None, ax=None, **kwargs):
        if axis is None:
            axis = self.scan_axis[0]

        fig, ax = plt.subplots()

        ax.plot(getattr(self.cat, axis), self.cts / self.cat.bm2_time, **kwargs)
        ax.set(xlabel=axis, ylabel="Counts/sec")
        return fig, ax


class NIST_Catalogue(object):
    """
    Extract all parts of a BT4 data file
    """

    def __init__(self, file):
        d = {"filename": os.path.basename(file)}

        with open(file) as f:
            # First line of headers
            ln = f.readline().strip("\n")
            ln = ln.split()

            items = []
            for idx, ch in enumerate(ln):
                items.append(ch.strip("'"))

            d["date_time"] = dateutil.parser.parse(
                items[2] + " " + items[1] + " " + items[3] + " " + items[4]
            )
            d["scan_units"] = items[5]
            d["monitor"] = items[6]
            d["num_pts"] = items[9]
            d["type"] = items[10]

            # next two lines are describing the first line and redundant
            f.readline()
            f.readline()

            # Third line describes collimation, mosaic and crystal orientation
            ln = f.readline()
            ln = ln.split()
            d["collimation"] = np.array(
                [float(ln[0]), float(ln[1]), float(ln[2]), float(ln[3])]
            )
            d["mosaic"] = np.array([float(ln[4]), float(ln[5]), float(ln[6])])
            d["oop_dir"] = np.array([int(ln[7]), int(ln[8]), int(ln[9])])
            d["miscut_angle"] = float(ln[10])
            d["ip_dir"] = np.array([int(ln[11]), int(ln[12]), int(ln[13])])
            f.readline()  # line describes previous metadata block

            # Lattice parameters and angles
            ln = f.readline()
            ln = ln.split()
            d["a_pc"] = float(ln[0])
            d["b_pc"] = float(ln[1])
            d["c_pc"] = float(ln[2])
            d["alpha"] = float(ln[3])
            d["beta"] = float(ln[4])
            d["gamma"] = float(ln[5])
            f.readline()  # line describes previous metadata block

            # Energy transfer metadata
            ln = f.readline()
            ln = ln.split()
            d["E_center"] = ln[0]
            d["delta_E"] = ln[1]
            d["E_i"] = ln[2]
            d["M-dsp"] = ln[3]
            d["A-dsp"] = ln[4]
            d["Tmp start"] = ln[5]
            d["Tmp inc"] = ln[6]
            f.readline()  # line describles previous metadata block

            # Scan metadata
            ln = f.readline()
            ln = ln.split()
            d["Q center"] = np.array([float(ln[0]), float(ln[1]), float(ln[2])])
            d["delta Q"] = np.array([float(ln[3]), float(ln[4]), float(ln[5])])
            d["H field"] = ln[6]
            ln = f.readline()

            if d["scan_units"] == "B":
                for idx, mot in enumerate(range(6)):
                    ln = f.readline()
                    ln = ln.split()
                    d[f"a{idx+1}_start"] = ln[1]
                    d[f"a{idx+1}_step"] = ln[2]
                    d[f"a{idx+1}_end"] = ln[3]

                f.readline()

            # Measured data
            ln = f.readline()
            lines = f.readlines()
            q_x = np.empty(len(lines))
            q_y = np.empty(len(lines))
            q_z = np.empty(len(lines))
            E = np.empty(len(lines))
            T_act = np.empty(len(lines))
            mins = np.empty(len(lines))
            counts = np.empty(len(lines))

            for idx, line in enumerate(lines):
                line = line.split()
                if len(line) == 7:
                    q_x[idx] = float(line[0])
                    q_y[idx] = float(line[1])
                    q_z[idx] = float(line[2])
                    E[idx] = float(line[3])
                    T_act[idx] = float(line[4])
                    mins[idx] = float(line[5])
                    counts[idx] = float(line[6])
                elif len(line) == 6:
                    q_x[idx] = float(line[0])
                    q_y[idx] = float(line[1])
                    q_z[idx] = float(line[2])
                    E[idx] = float(line[3])
                    mins[idx] = float(line[4])
                    counts[idx] = float(line[5])

            d["qx"] = q_x
            d["qy"] = q_y
            d["qz"] = q_z
            d["E"] = E
            d["T_act"] = T_act
            d["mins"] = mins
            d["counts"] = counts

            self.cat = d

    def __getattr__(self, item):
        return self.cat[item]


class NIST_RSM(LinescanRSM):
    """
    Reciprocal space map measured by BT4 in a series of linescans.

    Parameters
    ----------
    directory   :   str or os.path-like object
        directory to data files
    prefix      :   str
        Start of the file names, before the run number
    files       :   sequence of str
        Names of the files to load, in the order in which they make up the map
    verbose     :   bool
        Mainly for debugging and checking things
    """

    Q_AXES = ("qx", "qy", "qz")
    STEP_AXES = Q_AXES
    SORT_AXES = ("qx", "qy", "qz", "a3", "a4")
    PLOT_AXES = ("qy", "qz")

    def __init__(self, directory, prefix=None, files=(), verbose=False):
        self.prefix = prefix
        super().__init__(
            [NIST_TripleAxis(os.path.join(directory, file)) for file in files]
        )

    def _file_number(self, scan):
        filetype = os.path.splitext(scan.cat.filename)[1]
        return nist_datafile_number(
            scan.cat.filename, prefix=self.prefix or "", filetype=filetype
        )


def nist_datafile_number(fname, prefix="mgtrn", filetype=".bt4"):
    """
    From a filename figure out what the run number was

    Parameters
    ----------
    fname : str
        The filename to be processed
    prefix : str
        Start of the file name, before the run number
    filetype : str
        Ending of the file name, after the run number

    Returns
    -------
    run_number : int
        The run number

    Examples
    --------
    >>> nist_datafile_number('mgtrn043.bt4')
    43

    """
    r = re.search(
        re.escape(prefix) + "([0-9]+)" + re.escape(filetype), os.path.basename(fname)
    )
    return int(r.group(1)) if r else None
