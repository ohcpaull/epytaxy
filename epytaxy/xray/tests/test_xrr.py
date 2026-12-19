"""Tests for the X-ray reflectometry readers, and for importing without refnx."""

import sys

import numpy as np
import pytest

from epytaxy.xray import (
    parse_ras_file,
    parse_rasx_file,
    parse_xrdml_file,
    reduce_xray,
)
from epytaxy.xray.tests import synthetic
from epytaxy.xray.tests.conftest import sample_file


def test_readme_imports():
    from epytaxy.xray import ReciprocalSpaceMap, ras_file, xrdml_file  # noqa: F401


def test_parse_ras_file():
    d = parse_ras_file(sample_file("P0142OP_XRR.ras"))
    assert len(d["intensities"]) == len(d["twotheta"]) == len(d["omega"])
    np.testing.assert_allclose(d["omega"], d["twotheta"] / 2)
    assert d["wavelength"] == pytest.approx(1.5406, abs=1e-3)


def test_parse_xrdml_file():
    d = parse_xrdml_file(sample_file("P0137aOP_XRR.xrdml"))
    assert len(d["intensities"]) == len(d["twotheta"]) == len(d["omega"])
    assert d["count_time"] > 0


def test_parse_rasx_file(tmp_path):
    counts = np.arange(1.0, 6.0)
    path = synthetic.write_rasx(
        tmp_path / "r.rasx", counts, 1.0, 0.1, speed=2.0, attenuation=3.0
    )
    d = parse_rasx_file(path)
    np.testing.assert_allclose(d["intensities"], 3 * counts)
    np.testing.assert_allclose(d["omega"], d["twotheta"] / 2)
    assert d["count_time"] == pytest.approx(0.1 / 2.0)


def test_reduce_xray_explains_a_missing_refnx(monkeypatch):
    for name in ("refnx", "refnx.util", "refnx.util.ErrorProp"):
        monkeypatch.setitem(sys.modules, name, None)
    with pytest.raises(ImportError, match="pip install refnx"):
        reduce_xray("scan.ras")
