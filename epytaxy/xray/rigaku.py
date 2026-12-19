"""Rigaku .rasx files: single scans, reciprocal space maps and sample (XY) maps."""

import datetime
import io
import os
import xml.etree.ElementTree as et
import zipfile

import imageio.v2 as iio
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RSM_DATA_TYPE = "RAS_3DE_RSM"

# Emission lines shown by RigakuFileRASX.plotkb:
# (label, wavelength in angstrom, colour, opacity, relative height of the label)
# Tungsten L alpha lines from https://xdb.lbl.gov/Section1/Table_1-2.pdf
EMISSION_LINES = (
    (r"K$\alpha$1", 1.540593, "red", 1.0, 1.0),
    (r"K$\alpha$2", 1.544414, "red", 0.5, 0.7),
    (r"WL$\alpha$1", 1.476424, "blue", 0.5, 0.7),
    (r"WL$\alpha$2", 1.487477, "blue", 0.5, 1.0),
    (r"K$\beta$", 1.392246, "red", 0.5, 1.0),
)


class RigakuAxis:
    """
    Axis information in Rigaku .rasx files
    """

    def __init__(self, parameters):

        self.name = parameters["Name"]
        self.unit = parameters["Unit"]
        self.offset = float(parameters["Offset"])
        self.position = float(parameters["Position"])
        self.state = parameters["State"]
        self.resolution = float(parameters["Resolution"])

    def __repr__(self):
        return f"RigakuAxis(name : {self.name}, position : {self.position}, state : {self.state})"

    def __str__(self):
        return (
            "## Axis parameters:\n"
            f"Name: {self.name}\n"
            f"Position : {self.position}\n"
            f"Mode : {self.state}\n"
        )

    def to_dict(self):
        return {
            "name": self.name,
            "unit": self.unit,
            "offset": self.offset,
            "position": self.position,
            "state": self.state,
            "resolution": self.resolution,
        }


class RigakuHardware:
    """
    Hardware information in Rigaku .rasx files
    """

    def __init__(self, parameters):
        self.goniometer = parameters["gonio"]["SelectedUnit"]
        self.attachment_head = parameters["head"]["SelectedUnit"]
        self.attachment_stage = parameters["stage"]["SelectedUnit"]
        self.detector = parameters["detector"]["SelectedUnit"]
        self.detector_mono = parameters["detector_mono"]["SelectedUnit"]
        self.receiving_atten = parameters["rec_atten"]["SelectedUnit"]

    def __repr__(self):
        return f"RigakuHardware( gonio : {self.goniometer}, head : {self.attachment_head}, detector : {self.detector}, atten : {self.receiving_atten})"

    def to_dict(self):
        return {
            "goniometer": self.goniometer,
            "attachment_head": self.attachment_head,
            "attachment_stage": self.attachment_stage,
            "detector": self.detector,
            "detector_mono": self.detector_mono,
            "receiving_atten": self.receiving_atten,
        }


class RigakuFileRASX:
    """
    Represents a Rigaku .rasx X-ray diffraction file. There can
    be multiple scans per file, and different scan axes in each
    scan.

    Map files contain an image of the sample and a set of
    sampling points, but the scans for each point need to be loaded
    separately using `RigakuFileRASX.load_map_scans`. Be warned that
    once this is done, the scans will not be in `RigakuFileRASX.scans`
    but in the `RigakuMapRASX.sampling_points` dictionary.

    Parameters
    ----------
    filename : str, os.PathLike or io.BytesIO
        File name or contents of the data file
    data_directory : str or os.PathLike
        Directory where the file is stored. Only used if `filename` is a str.

    Attributes
    ----------
    file_path : str, os.PathLike or io.BytesIO
        Full path to data file
    scan_metadata : list
        List of dictionaries for each scan within the file. Each
        dictionary contains data related to where different data
        is held within the .rasx file
    scans : list
        List of RigakuScanRASX objects that hold the scan data and
        scan metadata information (such as axis positions and
        hardware information)
    rsm_metadata : dict or None
        Settings of the reciprocal space map, if the file contains one
    map : RigakuMapRASX or None
        The sample image and sampling points, if this is a map file
    """

    def __init__(self, filename, data_directory="."):
        if isinstance(filename, str):
            self.file_path = os.path.join(data_directory, filename)
        elif isinstance(filename, (io.BytesIO, os.PathLike)):
            self.file_path = filename
        else:
            raise TypeError(f"File is {type(filename)}")

        self.data_directory = data_directory
        self.scan_metadata = []
        self.scans = []
        self.rsm_metadata = None
        self.map = None

        root = _read_xml(self.file_path, "root.xml")
        first = root.find("Data0")
        if first is None:
            raise ValueError("No data inside rasx file!")

        if first.attrib["Type"] == "SampleImage":
            self.map_metadata = _contents(first)
            self.map = RigakuMapRASX(self.file_path, self.map_metadata)

        # Either one or more individual scans, or a reciprocal space map
        elif first.attrib["Type"] == "Profile":
            while (entry := root.find(f"Data{len(self.scans)}")) is not None:
                self.scan_metadata.append(_contents(entry))
                self.scans.append(
                    RigakuScanRASX(self.file_path, self.scan_metadata[-1])
                )
            if self.scans[0].metadata["data_type"] == RSM_DATA_TYPE:
                self.rsm_metadata = self.scans[0].rsm_metadata

    def __str__(self):
        if isinstance(self.file_path, io.BytesIO):
            name = "(read from memory)"
        else:
            name = os.path.basename(self.file_path)
        title = f"Rigaku RASX File: {name}"
        if self.map is not None:
            return f"{title}\nSample map of {len(self.map.sampling_points)} points"
        table = pd.DataFrame(
            {
                "Scan #": range(len(self.scans)),
                "Comment": [scan.metadata["comment"] for scan in self.scans],
                "Scan Axis": [scan.scan_information["axis"] for scan in self.scans],
            }
        )
        return f"{title}\n{table.to_string(index=False)}"

    def load_map_scans(self, data_directory="."):
        """
        If RigakuFileRASX is a XY map file, we need to load
        all the datasets for each XY point into the class.

        Important: This function assumes there is a folder
        which ONLY contains all the scan files in the map.

        TODO: Need to make this more general in case there
        are multiple scans within a single .rasx file.

        Parameters
        ---------
        data_directory : str or os.PathLike
            Folder that contains the scans
        """
        for fname in sorted(os.listdir(data_directory)):
            path = os.path.join(data_directory, fname)
            entry = _read_xml(path, "root.xml").find("Data0")
            if entry is None:
                raise ValueError(f"No data inside {path}")
            self.scan_metadata.append(_contents(entry))
            scan = RigakuScanRASX(path, self.scan_metadata[-1])
            position = scan.axes["X"].position, scan.axes["Y"].position

            for point in self.map.sampling_points:
                if (point["x_pos"], point["y_pos"]) == position:
                    point["scan"] = scan
                    point["masked"] = False

    def plotkb(self, scan_num=0, scale="log", **kwargs):
        """
        Plot a scan, with lines that help to identify peaks from other wavelengths.

        Move the mouse to a peak: the lines show where the same lattice planes would
        diffract Cu K-alpha2, Cu K-beta and the tungsten L-alpha lines, if the peak at
        the mouse position comes from Cu K-alpha1.

        Parameters
        ----------
        scan_num : int
            Which scan in the file to plot
        scale : str
            Scale of the y axis
        **kwargs
            Passed on to `Axes.set`

        Returns
        -------
        fig, ax
        """
        scan = self.scans[scan_num]

        fig, ax = plt.subplots(layout="tight")
        ax.plot(scan.x(), scan.y())
        ax.set(
            ylabel="Intensity (a.u.)",
            xlabel=f"{scan.scan_information['axis']}",
            yscale=scale,
            **kwargs,
        )

        lines = [
            ax.axvline(0, color=colour, alpha=alpha)
            for _, _, colour, alpha, _ in EMISSION_LINES
        ]
        top = ax.get_ylim()[1]
        labels = [ax.text(0, top, label) for label, *_ in EMISSION_LINES]
        k_alpha1 = EMISSION_LINES[0][1]

        def on_move_x(event):
            if event.xdata is None:
                return
            # Bragg's law for the same plane spacing: sin(theta) scales with wavelength
            sin_theta = np.sin(np.radians(event.xdata / 2))
            for (_, wavelength, _, _, height), line, label in zip(
                EMISSION_LINES, lines, labels
            ):
                x = 2 * np.degrees(np.arcsin(sin_theta * wavelength / k_alpha1))
                line.set_xdata([x, x])
                label.set_position((x, top * height))

            fig.canvas.draw()
            fig.canvas.flush_events()

        fig.canvas.mpl_connect("motion_notify_event", on_move_x)
        plt.show()

        return fig, ax


class RigakuMapRASX:
    """
    Image of a sample, with the points at which scans were measured.

    Parameters
    ----------
    filename : str, os.PathLike or io.BytesIO
        The .rasx map file
    metadata : dict
        Where the map is stored within the file (see `RigakuFileRASX.map_metadata`)

    Attributes
    ----------
    map_information : dict
        Position and scale of the image
    sampling_points : list of dict
        Position of each point. `RigakuFileRASX.load_map_scans` adds the "scan", and
        sets "masked" to False for points that have been measured.
    image : np.ndarray
    """

    INFORMATION = {
        "date": (".//Date", str),
        "x_pixel_size": (".//PixelSizeXmm", float),
        "y_pixel_size": (".//PixelSizeYmm", float),
        "center_x": (".//CenterX", float),
        "center_y": (".//CenterY", float),
        "center_x_px": (".//CenterXInPixels", float),
        "center_y_px": (".//CenterYInPixels", float),
        "center_x_offset_px": (".//CenterXOffsetInPixels", float),
        "center_y_offset_px": (".//CenterYOffsetInPixels", float),
        "lens_ratio": (".//LensRatio", str),
        "index": (".//Index", int),
        "brightness": (".//Brightness", float),
    }

    def __init__(self, filename, metadata):
        container = metadata["container"]
        root = _read_xml(filename, f"{container}/{metadata['scan_name']}")
        self.map_information = _find_all(root, self.INFORMATION)
        self.sampling_points = self._get_sampling_points(root)
        self.image = iio.imread(_read_bytes(filename, f"{container}/Image0.png"))

    def _get_sampling_points(self, root):
        query = {
            "x_pos": (".//Xmm", float),
            "y_pos": (".//Ymm", float),
            "z_pos": (".//Zmm", float),
            "executed": (".//IsExecute", _to_bool),
            "phi_pos": (".//Phi", float),
            "comment": (".//Comment", str),
            "order": (".//OrderInList", int),
        }
        return [
            {**_find_all(sample, query), "masked": True}
            for sample in root.find(".//SamplingPoints")
        ]

    def plot_over_image(self, key=None, ax=None, **kwargs):
        """
        Plots a contourf map over the image of the sample that has been mapped.
        Once you have loaded your scan data into the map, you can analyse each
        scan to obtain some sort of parameter (max intensity, peak position, etc.)
        through simple analysis and add it to the `sampling_points` list of dictionaries.

        This function will take the figure of merit from each dictionary and plot it
        on top of the image. Points that do not have it yet are left blank.

        Parameters
        ----------
        key : str
            Dictionary key of the figure of merit (e.g. "max_int"). Without it, the
            positions of the points are shown.
        ax : matplotlib.axes.Axes
            Optional axes to place the plot
        **kwargs : dict
            extra keyword arguments for `contourf` plotting.

        Returns
        -------
        im : matplotlib.contour.QuadContourSet
            im returned from plot
        ax : matplotlib.axes
        """
        if ax is None:
            _, ax = plt.subplots(layout="tight")
        xpts = np.array([point["x_pos"] for point in self.sampling_points])
        ypts = np.array([point["y_pos"] for point in self.sampling_points])

        ax.imshow(self.image, extent=[*self._extent("x"), *self._extent("y")])
        ax.set(xlabel="X (mm)", ylabel="Y (mm)")

        if key is None:
            return ax.scatter(xpts, ypts), ax

        x, y = np.unique(xpts), np.unique(ypts)
        values = [point.get(key, np.nan) for point in self.sampling_points]
        z = np.ma.masked_invalid(values).reshape(len(y), len(x))
        self.masked_map = dict(x=x, y=y, z=z)
        return ax.contourf(x, y, z, **kwargs), ax

    def _extent(self, axis):
        """Lower and upper edge of the image (mm) along "x" or "y"."""
        info = self.map_information
        centre = info[f"center_{axis}"]
        half_width = (
            info[f"center_{axis}_px"] - info[f"center_{axis}_offset_px"]
        ) * info[f"{axis}_pixel_size"]
        return centre - half_width, centre + half_width


class RigakuScanRASX:
    """
    Reads the new format of Rigaku XRD files - "RASX". These files are zipped
    and contain a .xml file with hardware-related information, as well as a
    .txt file with the scan data. This class reads both for a single scan.

    Parameters
    ----------
    filename : str, os.PathLike or io.BytesIO
        The .rasx file
    metadata : dict
        Where the scan is stored within the file (see `RigakuFileRASX.scan_metadata`)

    Attributes
    ----------
    metadata : dict
        Information about the scan, such as:
        - sample_name              : Sample name (if provided in Rigaku software)
        - comment                  : Comment about the scan (useful for multi-scan files)
        - measurement_package_name : Measurement package name (type of XRD measurement process in software)
        - measurement_part_name    : Measurement part name (specific scan name, e.g. General Scan, )
        - data_type                : Type of data, i.e. reciprocal space map (RAS_3DE_RSM)

    scan_information : dict
        Information about the scan, such as:
            - axis           : str, Name of the scan axis
            - mode           : str, Scan mode
            - start_angle    : float, Angle of scan axis at start of measurement
            - end_angle      : float, Angle of scan axis at end of measurement
            - step           : float, Step angle between adjacent datapoints in measurement
            - resolution     : float, Resolution of the scan axis
            - speed          : float, Speed of scan
            - speed_unit     : str, Units of scan speed (typically degrees/minute)
            - axis_unit      : str, Units of scan axis (typically degrees)
            - intensity_unit : str, Units of intensity (typically cts/sec)
            - start_time     : datetime.datetime, Date and time at start of measurement
            - end_time       : datetime.datetime, Date and time at end of measurement
            - unequally_spaced : bool, Whether the step varies
            - wavelength     : float, K-alpha1 wavelength (angstrom)

    rsm_metadata : dict
        Settings of the reciprocal space map. Only there if the scan is part of one.

    hardware : RigakuHardware

    axes : dict
        A RigakuAxis for each axis of the instrument

    scan : dict
        The measured data: the positions of the scan axis (under the name of that axis),
        "intensity" and "attenuator"
    """

    AXES = (
        "Omega",
        "TwoTheta",
        "TwoThetaTheta",
        "TwoThetaOmega",
        "TwoThetaChi",
        "Chi",
        "Phi",
        "Z",
        "Alpha",
        "Beta",
    )
    # Axes that only exist with a certain attachment
    ATTACHMENT_AXES = {"RxRy": ("Rx", "Ry"), "XY-4inch": ("X", "Y")}

    def __init__(self, filename, metadata):
        container = metadata["container"]
        root = _read_xml(filename, f"{container}/{metadata['config_name']}")

        self.metadata = self._get_scan_metadata(root)
        if self.metadata["data_type"] == RSM_DATA_TYPE:
            self.rsm_metadata = self._get_RSM_metadata(root)
        self.scan_information = self._get_scan_information(root)
        self.hardware = self._get_hardware_information(root)
        self.axes = self._get_axes(root)

        axis = self.scan_information["axis"]
        data = pd.read_csv(
            io.BytesIO(_read_bytes(filename, f"{container}/{metadata['scan_name']}")),
            delimiter="\t",
            names=[axis, "intensity", "attenuator"],
        )
        self.scan = {name: data[name] for name in data.columns}

    def _get_axes(self, root):
        names = self.AXES + self.ATTACHMENT_AXES.get(self.hardware.attachment_head, ())
        return {
            name: RigakuAxis(root.find(f".//*Axis[@Name='{name}']").attrib)
            for name in names
        }

    def _get_scan_information(self, root):
        return _find_all(
            root,
            {
                "axis": (".//*AxisName", str),
                "mode": (".//*Mode", str),
                "start_angle": (".//*Start", float),
                "end_angle": (".//*Stop", float),
                "step": (".//*Step", float),
                "resolution": (".//Resolution", float),
                "speed": (".//Speed", float),
                "speed_unit": (".//SpeedUnit", str),
                "axis_unit": (".//PositionUnit", str),
                "intensity_unit": (".//IntensityUnit", str),
                "start_time": (".//StartTime", _to_datetime),
                "end_time": (".//EndTime", _to_datetime),
                "unequally_spaced": (".//UnequalySpaced", lambda text: text == "True"),
                "wavelength": (".//WavelengthKalpha1", float),
            },
        )

    def _get_hardware_information(self, root):
        categories = {
            "gonio": "Goniometer",
            "head": "AttachmentHead",
            "stage": "AttachmentStage",
            "detector": "Detector",
            "detector_mono": "DetectorMonochromator",
            "rec_atten": "ReceivingAttenuator",
        }
        return RigakuHardware(
            {
                key: root.find(f".//*Category[@Name='{name}']").attrib
                for key, name in categories.items()
            }
        )

    def _get_scan_metadata(self, root):
        metadata_query = {
            "sample_name": "*.//SampleName",
            "comment": "*.//Comment",
            "measurement_package_name": "*.//PackageName",
            "measurement_part_name": "*.//PartName",
            "data_type": "*.//DataType",
        }
        return {key: root.findtext(path) for key, path in metadata_query.items()}

    def _get_RSM_metadata(self, root):
        def is_relative(text):
            return text != "false"

        return _find_all(
            root,
            {
                "scan_relative": (".//*ScanIsRelative", is_relative),
                "step_relative": (".//*StepIsRelative", is_relative),
                "scan_axis_start": (".//*ScanAxisStart", str),
                "scan_axis_stop": (".//*ScanAxisStop", str),
                "scan_axis_step": (".//*ScanAxisStep", str),
                "step_axis_name": (".//*StepAxisName", str),
                "step_axis_start": (".//*StepAxisStart", str),
                "step_axis_stop": (".//*StepAxisStop", str),
                "step_axis_step": (".//*StepAxisStep", str),
                "two_theta_origin": (".//*TwoThetaOrigin", str),
                "omega_origin": (".//*OmegaOrigin", str),
                "chi_origin": (".//*ChiOrigin", str),
                "phi_origin": (".//*PhiOrigin", str),
                "two_theta_chi_origin": (".//*TwoThetaChiOrigin", str),
            },
        )

    def x(self, xlim=None):
        """Positions of the scan axis, optionally only those within `xlim`."""
        return self._within(self.scan[self.scan_information["axis"]], xlim)

    def y(self, xlim=None):
        """Intensities, optionally only those measured within `xlim`."""
        return self._within(self.scan["intensity"], xlim)

    def _within(self, values, xlim):
        lower, upper = xlim or (-np.inf, np.inf)
        x = self.scan[self.scan_information["axis"]]
        return values[x.between(lower, upper)]


def _read_bytes(file, name):
    """Contents of one of the files inside a .rasx file."""
    with zipfile.ZipFile(file) as archive:
        return archive.read(name)


def _read_xml(file, name):
    """Root element of one of the XML files inside a .rasx file."""
    return et.fromstring(_read_bytes(file, name))


def _contents(entry):
    """Names of the files that belong to one of the data entries in root.xml."""
    names = [item.attrib["Name"] for item in entry.findall("ContentHashList")]
    return dict(
        container=entry.tag,
        scan_name=names[0],
        config_name=names[1] if len(names) > 1 else None,
    )


def _find_all(root, query):
    """
    Look up and convert several values.

    `query` maps each key of the result to (XPath, function to convert the text).
    """
    result = {}
    for key, (path, convert) in query.items():
        element = root.find(path)
        if element is None:
            raise ValueError(f"The file has no entry for {key!r} ({path})")
        # Empty elements stay None rather than becoming the text "None"
        result[key] = None if element.text is None else convert(element.text)
    return result


def _to_datetime(text):
    return datetime.datetime.strptime(text, "%Y-%m-%dT%H:%M:%SZ")


def _to_bool(text):
    """Convert the true/false text used in Rigaku XML files."""
    value = text.strip().lower()
    if value in ("true", "1", "yes"):
        return True
    if value in ("false", "0", "no"):
        return False
    raise ValueError(f"Expected true or false, got {text!r}")
