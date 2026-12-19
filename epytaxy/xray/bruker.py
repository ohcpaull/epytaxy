"""Bruker .brml files."""

import xml.etree.ElementTree as et
import zipfile

import numpy as np


class BRMLFile:
    """
    Bruker D8 .brml file reader for 1-dimensional 2theta-omega x-ray data.


    Parameters
    ----------
    file_name : str
        string
    """

    def __init__(self, file_name):
        self.scan_axes = {}

        with zipfile.ZipFile(file_name, "r") as zip_ref:
            zip_ref.printdir()
            c = zip_ref.read("Experiment0/RawData0.xml")

            self.scan_params, self.fixed_params = self.parse_scan(c)

            self.two_theta = self.scan_params.pop("two_theta")
            self.omega = self.scan_params.pop("omega")
            self.counts = self.scan_params.pop("counts")

    def parse_scan(self, xml_file):
        root = et.fromstring(xml_file)

        ns = {
            "brml": "http://www.w3.org/2001/XMLSchema",
            "fixed": "http://www.w3.org/2001/XMLSchema-instance",
        }

        query = {
            "start_time": "TimeStampStarted",
            "end_time": "TimeStampEnded",
            "intensities": "DataRoutes/DataRoute/Datum",
            "twotheta_start": "DataRoutes/DataRoute/ScanInformation/ScanAxes/ScanAxisInfo[@AxisId='TwoTheta']/Start",
            "twotheta_end": "DataRoutes/DataRoute/ScanInformation/ScanAxes/ScanAxisInfo[@VisibleName='2Theta']/Stop",
            "twotheta_incr": "DataRoutes/DataRoute/ScanInformation/ScanAxes/ScanAxisInfo[@VisibleName='2Theta']/Increment",
            "omega_start": "DataRoutes/DataRoute/ScanInformation/ScanAxes/ScanAxisInfo[@VisibleName='Omega']/Start",
            "omega_end": "DataRoutes/DataRoute/ScanInformation/ScanAxes/ScanAxisInfo[@VisibleName='Omega']/Stop",
            "omega_incr": "DataRoutes/DataRoute/ScanInformation/ScanAxes/ScanAxisInfo[@VisibleName='Omega']/Increment",
        }

        scanp = {
            key: [i.text for i in root.findall(value, ns)]
            for key, value in query.items()
        }

        two_theta = np.array(
            [float(point.split(",")[2]) for point in scanp["intensities"]]
        )
        omega = np.array([float(point.split(",")[3]) for point in scanp["intensities"]])
        counts = np.array(
            [float(point.split(",")[-1]) for point in scanp["intensities"]]
        )
        scanp.pop("intensities")
        scanp.update(
            {
                "two_theta": two_theta,
                "omega": omega,
                "counts": counts,
            }
        )

        fixp = {}
        for item in root.findall("FixedInformation/Drives/"):
            motor_name = item.get("LogicName")
            position = item.find("Position")
            pos_val = position.get("Value")
            fixp.update({motor_name: pos_val})

        return scanp, fixp
