# epytaxy

Python tools to read, plot and analyse the measurements used in epitaxial thin film
research, from lab instruments to national facilities.

- [What it can read](#what-it-can-read)
- [Installation](#installation)
- [Quick start](#quick-start)
- [Example notebooks](#example-notebooks)
- [Development](#development)

## What it can read

### Scanning probe microscopy: `epytaxy.spm`

`load_spm` picks the right class for the file, so you can always start with that.

| Instrument | Files | Class |
| --- | --- | --- |
| Asylum Cypher and MFP-3D, dual-frequency PFM (DART) | `.ibw`, `.h5` | `AsylumDART` |
| Asylum Cypher and MFP-3D, single-frequency PFM | `.ibw`, `.h5` | `AsylumSF` |
| Bruker Multimode AFM and PFM | `.spm` | `BrukerScan` ([needs pySPM](#optional-packages)) |
| Bruker Innova AFM | `.flt` | `Innova` |

### X-ray scattering: `epytaxy.xray`

| Measurement | Files | Use |
| --- | --- | --- |
| Diffraction scan (XRD) | Rigaku `.ras` | `ras_file` |
| | Rigaku `.rasx` | `RigakuFileRASX` |
| | PANalytical `.xrdml` | `xrdml_file` |
| | Bruker `.brml` | `BRMLFile` |
| Reciprocal space map (RSM) | `.ras`, `.rasx`, `.xrdml`, Rigaku `.txt` | `ReciprocalSpaceMap` |
| Reflectometry (XRR) | `.ras`, `.rasx`, `.xrdml` | `reduce_xray` ([needs refnx](#optional-packages)) |

### Neutron scattering: `epytaxy.neutron`

| Instrument | Files | Single scan | Map made of scans |
| --- | --- | --- | --- |
| TAIPAN triple-axis spectrometer (ANSTO) | `.nx.hdf` | `TaipanNexus` | `TaipanRSM` |
| BT4 and SPINS triple-axis spectrometers (NIST) | `.bt4`, `.ng5` | `NIST_TripleAxis` | `NIST_RSM` |

### Electron diffraction and photoemission: `epytaxy.electron`

| Measurement | Files | Use |
| --- | --- | --- |
| RHEED pattern | `.tif` | `RHEEDPattern` |
| RHEED oscillations | tab-separated text | `RHEEDOscillator` |
| ARPES map | `.ini` and `.bin` pair | `ARPESMap` |
| ARPES spectrum | text | `read_arpes_1D` |
| Spin-resolved ARPES | counts you have already loaded | `pol_correction` |

### Spectroscopy: `epytaxy.spec`

| Measurement | Files | Use |
| --- | --- | --- |
| X-ray photoelectron spectroscopy (XPS) | `.vms` | `XPSpec` |
| Ultraviolet photoelectron spectroscopy (UPS) | `.vms` | `UVSpec` |
| Terahertz emission | tab-separated text | `THz` |
| Terahertz emission against sample angle | two folders of `.dat` files | `PolarTHz` |

## Installation

You need [git](https://git-scm.com/downloads) and Python 3.10 or newer. epytaxy is tested
with Python 3.10.

**1. Make a new environment**, so that epytaxy cannot disturb your other packages. With
conda:

```
conda create -n epytaxy python=3.10
conda activate epytaxy
```

**2. Download and install epytaxy.** This also installs everything it depends on,
including Jupyter:

```
git clone https://github.com/ohcpaull/epytaxy.git
cd epytaxy
pip install -e .
```

The `-e` means that Python uses the files in this folder directly. To update epytaxy
later, run `git pull` in the folder.

<details>
<summary>Using <a href="https://docs.astral.sh/uv/">uv</a> instead of conda and pip</summary>

uv makes the environment for you, with the exact package versions in `uv.lock`:

```
git clone https://github.com/ohcpaull/epytaxy.git
cd epytaxy
uv sync --python 3.10
uv run jupyter lab
```

</details>

### Optional packages

Two features need a package that is not installed by default:

| To use | Run this in the `epytaxy` folder |
| --- | --- |
| `reduce_xray` (X-ray reflectometry) | `pip install -e ".[xrr]"` |
| Bruker `.spm` files | `pip install pySPM` |

## Quick start

These examples use measured files that come with the repository. Start Python or
`jupyter lab` in the `epytaxy` folder and they work as they are.

> **In a notebook**, run `%matplotlib widget` first. It lets you zoom, and tools that you
> click on, such as `line_profile`, need it.

### Piezoresponse force microscopy

```python
from epytaxy.spm import load_spm

scan = load_spm("P0125OP0006.h5", data_dir="PFM analysis/data")
print(scan.keys())
# ['Topography', 'Amplitude_1', 'Amplitude_2', 'Phase_1', 'Phase_2', 'Frequency']

fig, axes = scan.plot_channels(["Topography", "Amplitude_1", "Phase_1"])

scan.level("Topography")      # remove the tilt, saved as "Topography_levelled"
scan.roughness("Topography")  # Ra, Rq and Rz in nm
scan.line_profile("Topography", width=100)  # click two points to get a profile
```

![Topography, amplitude and phase of a PFM scan](docs/images/pfm.png)

### X-ray diffraction scan

```python
import matplotlib.pyplot as plt
from epytaxy.xray import ras_file

xrd = ras_file("XRD analysis/data/P0142OP_2theta_15-115deg_83mins.ras")

fig, ax = plt.subplots()
ax.semilogy(xrd["2theta"], xrd["counts"])
ax.set(xlabel="2theta-omega (degrees)", ylabel="Intensity (a.u.)")
```

### Reciprocal space map

Say which reflection you measured, which substrate directions lie in the plane and out of
the plane, and what the substrate is. The map is then aligned to the substrate peak.

```python
from epytaxy.xray import ReciprocalSpaceMap

rsm = ReciprocalSpaceMap(
    ref_hkl=(0, 0, 3),    # the reflection that was measured
    ip_hkl=(0, 1, 0),     # in-plane substrate direction, along the beam
    oop_hkl=(0, 0, 1),    # out-of-plane substrate direction
    substrate_mat="STO",
    filepath="XRD analysis/data/P0031bCL_RSM_003_phi_0.xrdml",
)
fig, ax = rsm.plotQ(100, 100, 3, 0, nlev=50)  # bins in x and y, colour range in decades
```

![Reciprocal space map with a sharp substrate peak above a broader film peak](docs/images/rsm.png)

To get a lattice parameter, zoom in on the film peak and fit it. You can zoom with the
mouse, or set the limits yourself:

```python
import numpy as np

ax.set(xlim=(-0.1, 0.1), ylim=(4.60, 4.72))
contours, params, cov = rsm.fit_zoom_Qpeak(ax)
print(f"c = {3 * 2 * np.pi / params[1]:.3f} angstrom")
# c = 4.061 angstrom
```

- **Substrates:** `STO`, `LAO`, `LSAT`, `LNO`, `YAO`, `DSO`, `TSO`, `GSO`, `SSO` and `NSO`.
  YAO and the scandates (DSO to NSO) are orthorhombic, so use orthorhombic indices for
  them. For anything else, pass your own `xrayutilities` crystal.
- **Film measured in a separate file:** call `rsm.load_film("film.ras")` before `plotQ`.
  It uses the alignment of the substrate.
- **Wavelength:** the default is 1.5398 Å. Pass `wavelength="CuKa1"` for exactly Cu Kα1.

### Neutron map

The repository has no neutron data, so use your own folder and run numbers here:

```python
from epytaxy.neutron import TaipanRSM

rsm = TaipanRSM("path/to/data", file_range=(1200, 1240))  # first and last run number
rsm.sort_by("ql")
fig, ax = rsm.plot("qh", "ql", log=True)
```

### More help

Every class and function describes its options, for example `help(ReciprocalSpaceMap)`,
or `ReciprocalSpaceMap?` in a notebook.

## Example notebooks

| Notebook | Shows how to |
| --- | --- |
| [File preview](PFM%20analysis/File%20preview.ipynb) | browse a folder of scans |
| [Line profile](PFM%20analysis/Line_profile.ipynb) | take a line profile by clicking on an image |
| [Edge detection](PFM%20analysis/Edge%20detection.ipynb) | find edges and draw them over another image |
| [Rigaku scan](XRD%20analysis/ras_2theta-omega.ipynb) | plot a 2theta-omega scan from a `.ras` file |
| [PANalytical scan](XRD%20analysis/xrdml_2theta-omega.ipynb) | plot a 2theta-omega scan from an `.xrdml` file |
| [Reciprocal space maps](XRD%20analysis/Rigaku%20and%20XRDML%20RSM%20plotting.ipynb) | plot maps from both kinds of file |

## Development

**Report a problem** by opening an [issue](https://github.com/ohcpaull/epytaxy/issues). If
a file does not load, say which instrument it came from, and attach it if you can share it
publicly.

**Change the code** by [forking the repository](https://docs.github.com/en/get-started/quickstart/fork-a-repo)
and opening a pull request. Run the tests first, in the `epytaxy` folder:

```
pip install pytest
pytest
```

[WORKLOG.md](WORKLOG.md) lists recent changes, including the ones that affect results.
