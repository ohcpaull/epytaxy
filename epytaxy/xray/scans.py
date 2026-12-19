"""One-dimensional X-ray diffraction scans."""

import numpy as np
import xrayutilities as xu


def ras_file(file):
    """
    Reads a 1-dimensional Rigaku RAS file.

    Parameters
    ----------
    file    :   str
        Filepath to the .ras 1D file

    Returns
    ----------
    d   :   dict
        Dictionary with relevant information about the .ras file to plot
        the data.

    """

    # Read RAS data to object
    ras_file = xu.io.rigaku_ras.RASFile(file)

    d = {
        "scan_axis": ras_file.scans[0].scan_axis,
        "step_size": ras_file.scans[0].meas_step,
        "speed": ras_file.scans[0].meas_speed,
        "length": ras_file.scans[0].length,
    }

    # Read raw motor position and intensity data to large 1D arrays

    ax1, data = xu.io.getras_scan(ras_file.filename + "%s", "", d["scan_axis"])

    d["counts"] = np.array(data["int"]) * np.array(data["att"])
    d["2theta"] = np.array(data["TwoThetaOmega"])

    # Read omega data from motor positions at the start of each 2theta-Omega scan
    d["omega"] = np.array(
        [ras_file.scans[i].init_mopo["Omega"] for i in range(len(ras_file.scans))]
    )

    return d


def xrdml_file(file, data_dir="."):
    """
    Reads a PANAlytical XRDML file

    Parameters
    ---------
    file    :   str
        Filename of .xrdml file
    data_dir :  str
        Data directory of the .xrdml file

    Returns
    ---------
    d       :   dict
        A dictionary that holds
            - 2theta
            - omega
            - int
            -
    """
    xrdml_file = xu.io.XRDMLFile(file, path=data_dir)
    d = xrdml_file.scan.ddict

    return d
