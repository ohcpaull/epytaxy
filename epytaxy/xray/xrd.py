"""
The X-ray diffraction code used to live in this one module. It is now split into:

- `epytaxy.xray.rsm` : reciprocal space maps
- `epytaxy.xray.scans` : one-dimensional .ras and .xrdml scans
- `epytaxy.xray.rigaku` : Rigaku .rasx files
- `epytaxy.xray.bruker` : Bruker .brml files

The names stay importable from here, so existing scripts keep working.
"""

from epytaxy.xray.bruker import BRMLFile
from epytaxy.xray.rigaku import (
    RigakuAxis,
    RigakuFileRASX,
    RigakuHardware,
    RigakuMapRASX,
    RigakuScanRASX,
)
from epytaxy.xray.rsm import ReciprocalSpaceMap
from epytaxy.xray.scans import ras_file, xrdml_file

__all__ = [
    "BRMLFile",
    "ReciprocalSpaceMap",
    "RigakuAxis",
    "RigakuFileRASX",
    "RigakuHardware",
    "RigakuMapRASX",
    "RigakuScanRASX",
    "ras_file",
    "xrdml_file",
]
