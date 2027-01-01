# Worklog

Refactor of epytaxy on the branch `refactor/xrd-rsm`, started 2026-12-19.

There is one entry per commit, oldest first, under the commit's title. Each entry
says what changed, why, and whether any **results** change. "Results" means numbers
or plots that code which already worked would give you.

Results were checked by recording the full output of the original code (commit
`f1cfdc9`) and comparing it, value for value, after each commit that followed:

- **X-ray:** 34 results, from the measured files in `XRD analysis/data` and from
  made-up files for the other formats.
- **Neutron, photoemission and THz:** 28 results, all from made-up files.
- **RHEED and ARPES:** no such comparison, only the new tests.

---

## TEST: track the existing spm tests

- **What:** added `epytaxy/spm/tests/`, unchanged. The folder existed but was never
  committed.
- **Why:** these tests guard `epytaxy.spm`, and other modules import from it.
- **Results:** no change.

## TEST: pin down the current behaviour of the X-ray code

- **What:** added `epytaxy/xray/tests/`. It covers the RSM class, using the two
  measured maps in `XRD analysis/data`, plus the 1D readers, `.rasx` and `.brml`.
- **Why:** the X-ray code had no tests, so a refactor could have changed results
  unnoticed. The expected numbers come from the original code.
- **Note:** the repository has no `.rasx`, `.brml` or text-format map, so
  `synthetic.py` writes small made-up ones. They cannot prove that every real
  instrument file loads.
- **Results:** no change, tests only.

## FIX: restore the epytaxy.xray imports and make refnx optional

- **What:** `from epytaxy.xray import ReciprocalSpaceMap` (and `ras_file`,
  `xrdml_file`, `reduce_xray`, ...) works again. `parse_rasx_file` is now exported
  too. `refnx` is only imported when `reduce_xray` is called, and is declared as an
  optional extra: `pip install epytaxy[xrr]`.
- **Why:** commit `ef0f82b` emptied `xray/__init__.py`, which the README, the
  notebooks and `xrr.py` all relied on. `refnx` was needed but never declared.
- **Results:** no change.

## FIX: read XRDML reflectivity files of any schema version

- **What:** `parse_xrdml_file` takes the XML namespace from the file.
- **Why:** it was fixed to schema version 1.5, so both `.xrdml` reflectivity samples
  in this repository (versions 1.0 and 1.3) failed to load.
- **Results:** no change for version 1.5 files. Other versions now load.

## FIX: support current matplotlib and Python 3.12 in the X-ray code

- **What:**
  - `plotQ` works with matplotlib 3.10, and the moving lines in `plotkb` work again.
  - `distutils`, which Python 3.12 removed, is no longer used.
  - Importing the X-ray code no longer switches on `figure.autolayout` globally.
  - `tkinter` is only imported when the file dialog opens.
- **Why:** the first two were crashes. The global setting silently changed the layout
  of every figure in the session, including unrelated ones.
- **Results:** no change to data. epytaxy's own figures keep their tight layout, but
  **your own figures in the same notebook no longer get it automatically**. To get it
  back, run `plt.rcParams["figure.autolayout"] = True`.

## REFACTOR: split xrd.py into one module per file format

- **What:** moved the code from `xrd.py` (1,717 lines), unedited, into `rsm.py`
  (reciprocal space maps), `scans.py` (1D `.ras` and `.xrdml`), `rigaku.py` (`.rasx`)
  and `bruker.py` (`.brml`).
- **Why:** it held four unrelated things, which made it hard to find or change any one.
- **Compatibility:** `from epytaxy.xray.xrd import ...` still works.
- **Results:** no change.

## REFACTOR: look substrates up in a table

- **What:** the substrate crystals moved from an `if`/`elif` chain to a table in
  `substrates.py`. You can also pass your own `xrayutilities` crystal as
  `substrate_mat`. The YAlO3 reminder is now a warning instead of a print.
- **Why:** adding a substrate now takes one line, and a mistyped name gives an error
  listing the valid ones instead of an `UnboundLocalError`.
- **Noticed, not changed:** the atom sites for YAO, the scandates, LNO and the
  Sr2AlTaO6 part of LSAT are incomplete. Peak positions are unaffected, but
  `StructureFactor` raises an error for them, as it did before.
- **Results:** no change.

## FIX: read all RSM files into one layout, so film maps line up

- **What:** the file readers moved out of `ReciprocalSpaceMap` into `rsm_files.py`.
  They all return the same thing: omega, 2theta and intensity arrays of equal shape.
- **Why:** the readers did not agree on the order of the axes.
- **Results: these change.**
  - **`.ras` maps loaded with `load_film` were plotted in the wrong place.** Loading
    one file as both substrate and film moved the peak from qz = 3.218 to 2.871; now
    the two coincide. **Please recheck any earlier figure made this way.** The same
    went for `.ras` maps in which only the detector moves, even as a substrate.
  - `.rasx` maps now load, as substrate or film. Before, the first crashed and the
    second was not supported. This was only tested on made-up files.
  - Everything else is identical.
- **Other changes:**
  - Maps made of omega scans, and unknown file types, now give a clear error.
  - `rsm.meta` now also holds the scan axis, step, speed and length. These replace
    `rsm.scan_axis`, `step_size`, `measure_speed` and `data_count`.
  - `rsm.file`, `axis_raw`, `data_raw` and the per-format methods (`rsm.ras_file()`
    and so on) are gone. Use `epytaxy.xray.rsm_files.read_rsm(path)` instead.
- **Noticed, not changed:** `.ras` intensities are about 60 times lower than counts per
  second for the sample map, because they are divided by points / speed instead of
  step / speed. Changing that would shift your contour levels.

## REFACTOR: give ReciprocalSpaceMap one loading path

- **What:** `load_sub` and `load_film` now share one code path, and the class is fully
  documented.
- **Why:** the two methods had drifted apart, and several options did not work.
- **Results: these change.**
  - A second `load_sub` aligns the new map to its own peak. Before, it crashed, or
    silently reused the Q values of the first map if both had the same shape.
  - `plotQ` with several maps could cut off the upper end of the range, if one map
    extended it at both ends. It now always shows everything.
  - `plotQ(in_plane=True)` uses the range of qx. Before, it used that of qz, which gave
    an empty plot or an error.
  - Everything else is identical.
- **Now works:** `plotQ` without `nlev`; `plotQ(ax=ax)` and `plot2d(ax=ax)`; passing
  `delta` or `verbose` when creating the map; `verbose=True` with matplotlib 3.10;
  `pathlib` paths; correct `filename` for paths such as `../data/map.ras`.
- **New options:** `wavelength` when creating the map, and `frange` in `load_sub`.
- **Removed, because nothing used them:** `h`, `k`, `l`, `omCorr`, `ttCorr`,
  `multi_file`, `maxInt` (it held an array index, not an intensity) and
  `initialise_substrate()`. Stray prints are gone too.
- **Noticed, not changed:** the default wavelength is 1.5398 angstrom, while Cu
  K-alpha1 is 1.5406. The old code asked for the K-alpha doublet, but a fixed energy
  overrode it. Use `wavelength="CuKa1"` if you want the exact value.

## FIX: repair peak fitting and CSV export of reciprocal space maps

- **What:** `fit_zoom_peak`, `fit_zoom_Qpeak` and `to_csv` work again. The two fits
  share one function.
- **Why:** `fit_zoom_peak` and `to_csv` crashed. `fit_zoom_Qpeak` started from a wrong
  amplitude, because it looked up the peak in the wrong grid cell.
- **Results: these change.**
  - **`fit_zoom_Qpeak` can give different, better fits.** On the sample `.ras` map the
    misfit is now about 3,500 times smaller. The centre moved by less than 0.001, but
    the in-plane width halved and the amplitude went from 35,000 to 125,000. With fewer
    bins, the old fit missed the peak completely. The sample `.xrdml` map gives the
    same centre and nearly the same widths. **Please recheck earlier peak widths.**
  - `to_csv` writes columns (`omega,two_theta,intensity`) instead of three long rows.
- **Note:** this fit uses binned data, so widths depend on `xGrid` and `yGrid` if the
  peak is only a few bins wide.

## REFACTOR: simplify the Rigaku .rasx classes

- **What:** rewrote the repetitive XML lookups in `rigaku.py` as tables, and made sure
  that the zip files are closed. The docstrings now list all attributes.
- **Why:** it was long and hard to extend. If a value was missing from a file, the
  error did not say which one; now it does.
- **Results:** no change for scans and maps that already worked.
- **Now works:**
  - `plot_over_image("anything")`. Before, the points also needed a value called
    `max_int`. Points without a value yet are left blank instead of causing an error.
  - `print(file)` no longer needs the undeclared `tabulate` package. The table is plain
    text now, rather than markdown.
- **Renamed:** the misspelt key `step-axis_stop` in `rsm_metadata` is now
  `step_axis_stop`.

## REFACTOR: merge duplicated neutron and spec code

- **What:** `TaipanRSM` and `NIST_RSM` share the new class `LinescanRSM`
  (`neutron/linescans.py`). `XPSpec` and `UVSpec` share `PhotoemissionSpectrum`.
- **Why:** they were copies, so every fix had to be made twice.
- **Results:** no change for anything that worked before.
- **Now works:** `UVSpec.fit` and `UVSpec.plot`, and maps whose first line scan was
  stopped early.
- **Tests:** these packages had none. The new tests use made-up files, because the
  repository has no neutron, photoemission or THz data. They cannot prove that every
  real file still loads, so please try one of each.
- **Noticed, not changed:** `NIST_TripleAxis` cannot load scans with unit `B` (scans of
  the motor angles). It looks for `a3` and `a4`, which are never read from the file. I
  need a real file to see where they are.

## FIX: use every step of a neutron line scan, not only the last one

- **What:** `average_neighbour_difference` returns the average step. Before, it returned
  the last one.
- **Results: these can change.**
  - Scans towards smaller values now have the right `scan_axis`. Before, it was empty,
    and `plot()` failed unless you named the axis.
  - The filled-in positions of scans that were stopped early use the average step. They
    move slightly if the motor steps were uneven.

## FIX: only list axes that change between line scans in step_axis

- **What:** `step_axis` of a neutron map compares the line scans with each other.
- **Results: this changes.** It used to list every axis with a value above 0.0001, so a
  map in steps of `ql` also listed fixed angles and energies. Axes with negative values
  were left out. Nothing else in the code uses `step_axis`, so the data and plots are
  the same.

## FIX: repair sort_by("filename") for neutron maps

- **What:** `sort_by("filename")` works for TAIPAN and BT4 maps. Run numbers are compared
  as numbers, so run 99 comes before run 100.
- **Why:** it replaced the scans with their run numbers, and then crashed.
- **Also:** `nist_datafile_number("mgtrn043.bt4")` returned `None` because it expected
  exactly five digits. An unknown axis gives an error that lists the valid ones; before,
  nothing happened.

## FIX: find BT4 and SPINS files in data_dir

- **What:** `NIST_TripleAxis("mgtrn043.bt4", data_dir="some/folder")` finds the file.
- **Why:** file name and folder were joined in the wrong order.

## FIX: do not invent values when a BT4 file has missing columns

- **What:** missing temperatures in BT4 and SPINS files are read as `NaN`. Blank and
  incomplete lines are skipped, the latter with a warning.
- **Results: these can change.** Before, both cases gave arbitrary numbers without any
  message. A blank line at the end of a file added a point that was never measured.
  Files with complete lines give the same values as before.

## FIX: plot BT4 scans in counts per second

- **What:** `NIST_TripleAxis.plot()` works, and shows counts per second.
- **Why:** it looked for the counting time under the name used in TAIPAN files. BT4 files
  have it in minutes, so it is converted.

## FIX: draw neutron plots on the axes that are given

- **What:** `plot(ax=ax)` and `plot(fig=fig)` of the neutron classes draw where you ask.
- **Why:** both arguments were accepted but ignored, and a new figure was made.

## FIX: accept parameters in Cycloid

- **What:** `Cycloid(620, (0.5, 0.5), params={"AMP": 10, "SIGMAX": 0.02})` works. Give any
  of `SIGMAX`, `SIGMAY`, `AMP`, `BACKGROUND` and `ANGLE`, as numbers or `lmfit` parameters.
- **Why:** `params` always caused an error.
- **Results:** no change without `params`.

## FIX: apply the bounds in THz.fixed_fft

- **What:** `THz.fixed_fft(bounds)` transforms only the data within `bounds`.
- **Why:** it transformed the whole signal, but calculated the frequencies as if it had
  been cut.
- **Results: these change. Please redo spectra made with `fixed_fft`.**
  - With bounds, both the spectrum and its frequencies were wrong.
  - Without bounds, the frequencies were slightly too high (by 1 % for 100 points).
  - `interactive_fft` was correct, and has not changed.

## FIX: plot several RHEED regions without averaging

- **What:** `RHEEDOscillator.plot([0, 1])` works without `average`.
- **Why:** it looked for a column called `roi_[0, 1]`.
- **Noticed, not changed:** `RHEEDPattern.fit_RHEED(peak_params)` only uses the number of
  entries in `peak_params`, not their values, so every peak starts from the same guess.

## FIX: load ARPES maps whatever their step size

- **What:** ARPES maps load for every combination of start, step and size.
- **Why:** rounding sometimes gave an axis with one value too many, and loading failed.
  About one in five typical axes was affected.
- **Results:** for maps that loaded before, the axes can differ in the last digits that
  a computer stores (rounding).

## REFACTOR: remove a leftover print from pol_correction

- **What:** `pol_correction` no longer prints the type of its input. It now has a
  docstring and a test.
- **Results:** no change.

## MAINT: remove the unused Blender scripts

- **What:** deleted `Blender_scripts/`, eight scripts that drew crystal unit cells.
- **Why:** they are no longer used, and there are better ways to do this in Blender now.
- **Results:** no change. Nothing in epytaxy used them. They can still be found in the
  git history, for example in commit `7fdef92`.

## MAINT: move the example notebooks and data to epytaxy-examples

- **What:** moved `PFM analysis/`, `XRD analysis/` and `Neutron analysis/` to a separate
  repository, `epytaxy-examples`. Seven measured files (4 MB) stay here in `sample_data/`,
  for the tests and the README examples.
- **Why:** the notebooks and their data were 98 of the 100 MB in the repository, and the
  package itself is 0.3 MB.
- **Tests:** the PFM tests now read `P0142OP0001.h5` (256 x 256 points, 2.6 MB) instead of
  `P0125OP0000.h5` (512 x 512 points, 10 MB), so their expected sizes and drive
  frequencies changed.
- **Results:** no change. Only paths in the README, docstrings and tests were edited.
