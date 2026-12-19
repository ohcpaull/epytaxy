"""
Readers for reciprocal space map files.

Every reader returns an `RSMData` with the same layout, whatever the file format, so
that the rest of the code does not need to know where a map came from.
"""

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import xrayutilities as xu

from epytaxy.xray.rigaku import RigakuFileRASX

# angstrom; used for text files, which do not go through xrayutilities
TEXT_FILE_WAVELENGTH = 1.54


@dataclass
class RSMData:
    """
    One measured reciprocal space map.

    `omega`, `two_theta` and `intensity` have the same shape: one row per point along
    a line scan, and one column per line scan. Angles are in degrees.

    `q` is (qx, qy, qz) if the reader already calculated it, which is only the case
    for text files. Otherwise it is None.
    """

    omega: np.ndarray
    two_theta: np.ndarray
    intensity: np.ndarray
    metadata: dict = field(default_factory=dict)
    q: tuple | None = None

    def __post_init__(self):
        shapes = [np.shape(a) for a in (self.omega, self.two_theta, self.intensity)]
        if len(set(shapes)) != 1 or len(shapes[0]) != 2:
            raise ValueError(
                "omega, two_theta and intensity must be 2D arrays of the same shape, "
                f"but their shapes are {shapes}"
            )


def read_rsm(path):
    """
    Read a reciprocal space map, choosing the reader from the file extension.

    Parameters
    ----------
    path : str or os.PathLike
        A .ras, .rasx, .xrdml or .txt file

    Returns
    -------
    RSMData
    """
    extension = Path(path).suffix.lower()
    if extension not in READERS:
        raise ValueError(
            f"Cannot read {str(path)!r} as a reciprocal space map. "
            f"Supported file types: {', '.join(READERS)}"
        )
    return READERS[extension](str(path))


def _map_angles(scan_axis, scan_positions, omega_starts, step):
    """
    Omega and 2theta at every point of a map that is made of repeated line scans.

    Parameters
    ----------
    scan_axis : str
        Name of the axis that moves during each line scan
    scan_positions : array, shape (N,)
        2theta along a line scan
    omega_starts : array, shape (M,)
        Omega at the start of each line scan
    step : float
        Step of the scan axis

    Returns
    -------
    omega, two_theta : arrays, shape (N, M)
    """
    if scan_axis == "Omega":
        raise ValueError(
            "This map was measured as a series of omega scans, which is not supported. "
            "Each line scan must move 2theta or 2theta-omega."
        )
    two_theta, omega = np.meshgrid(scan_positions, omega_starts, indexing="ij")
    if scan_axis == "TwoThetaOmega":
        # Omega moves along with 2theta, at half the speed
        omega = omega + np.arange(len(scan_positions))[:, np.newaxis] * step / 2
    return omega, two_theta


def read_ras(path):
    """
    Read a Rigaku .ras map.

    Intensities are divided by (points per scan) / (scan speed). That is proportional
    to counts per second, but not equal to it.
    """
    scans = xu.io.rigaku_ras.RASFile(path).scans
    first = scans[0]
    omega, two_theta = _map_angles(
        first.scan_axis,
        first.data[first.scan_axis],
        [scan.init_mopo["Omega"] for scan in scans],
        first.meas_step,
    )
    counts = np.stack([scan.data["int"] * scan.data["att"] for scan in scans], axis=1)
    return RSMData(
        omega,
        two_theta,
        counts / (first.length / first.meas_speed),
        metadata={
            "scan_axis": first.scan_axis,
            "step_size": first.meas_step,
            "speed": first.meas_speed,
            "length": first.length,
        },
    )


def read_rasx(path):
    """
    Read a Rigaku .rasx map.

    Intensities are divided by the duration of one line scan. That is proportional to
    counts per second, but not equal to it.
    """
    file = RigakuFileRASX(path)
    first = file.scans[0]
    if not hasattr(file, "rsm_metadata"):
        raise ValueError(f"{path!r} does not contain a reciprocal space map")
    info = first.scan_information
    step_axis = file.rsm_metadata["step_axis_name"]
    omega, two_theta = _map_angles(
        info["axis"],
        first.scan[info["axis"]],
        [scan.axes[step_axis].position for scan in file.scans],
        info["step"],
    )
    counts = np.stack(
        [scan.scan["intensity"] * scan.scan["attenuator"] for scan in file.scans],
        axis=1,
    )
    return RSMData(
        omega,
        two_theta,
        counts / (len(counts) * info["step"] / info["speed"]),
        metadata={
            "scan_axis": info["axis"],
            "step_size": info["step"],
            "speed": info["speed"],
            "length": len(counts),
            **file.rsm_metadata,
        },
    )


def read_xrdml(path):
    """Read a PANalytical .xrdml map. Intensities are in counts per second."""
    contents = xu.io.XRDMLFile(path).scan.ddict
    intensity = contents["detector"]

    def per_point(angle):
        # An axis that stands still during the line scans has one value per scan
        return np.broadcast_to(angle.reshape(len(intensity), -1), intensity.shape)

    return RSMData(
        per_point(contents["Omega"]).T,
        per_point(contents["2Theta"]).T,
        intensity.T,
        metadata={
            key: value
            for key, value in contents.items()
            if key not in ("Omega", "2Theta", "detector")
        },
    )


def read_text(path):
    """
    Read a 2D map that the Rigaku software exported as text.

    The file starts with a title, followed by `# key : value` lines and then by
    tab-separated columns: first axis (relative), 2theta, intensity. The first axis is
    either omega or, for a 2D detector, chi.

    These files are converted to reciprocal space here, without aligning them to the
    substrate peak.
    """
    metadata = {}
    rows = []
    with open(path) as f:
        next(f)  # title
        for line in f:
            if "#" in line and ":" in line:
                key, value = line.split(":", 1)
                values = value.split()
                metadata[key.strip()[2:]] = values if len(values) > 1 else value.strip()
            elif line.strip():
                rows.append([float(x) for x in line.split("\t")[:3]])

    n_first, n_two_theta = (int(n) for n in metadata["number of data"])
    first, two_theta, intensity = (
        column.reshape(n_two_theta, n_first) for column in np.array(rows).T
    )
    first = first + float(metadata["gonio origin"][0])

    k = 2 * np.pi / TEXT_FILE_WAVELENGTH
    if "Chi" in metadata["axis type"][0]:
        # 2D detector: the first axis is the angle around the beam
        q = 2 * k * np.sin(np.radians(two_theta / 2))
        qy = q * np.sin(np.radians(first))
        qz = q * np.cos(np.radians(first))
    else:
        exit_angle = np.radians(two_theta - first)
        qy = k * (np.cos(exit_angle) - np.cos(np.radians(first)))
        qz = k * (np.sin(exit_angle) + np.sin(np.radians(first)))
    return RSMData(
        first, two_theta, intensity, metadata, q=(np.zeros_like(qy), qy, qz)
    )


READERS = {
    ".ras": read_ras,
    ".rasx": read_rasx,
    ".xrdml": read_xrdml,
    ".txt": read_text,
}
