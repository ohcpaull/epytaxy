"""
Made-up TAIPAN and BT4 files, as the repository has no neutron data to test with.

They contain what the readers look up, so they show that the readers are
self-consistent. They do not prove that every real instrument file loads.
"""

import h5py
import numpy as np


def write_taipan(directory, number, qh, ql, counts, qk=0.0, time=2.0):
    """Write TPN<number>.nx.hdf holding one line scan."""
    n = len(counts)
    column = lambda value: np.broadcast_to(np.asarray(value, float), n).copy()
    path = directory / f"TPN{number:07d}.nx.hdf"
    with h5py.File(path, "w") as f:
        for name, value in {
            "instrument/detector/a2": 60.0,
            "sample/s1": 10.0,
            "sample/s2": 20.0,
            "sample/sgu": 0.0,
            "sample/sgl": 0.0,
            "sample/ei": 14.87,
            "sample/ef": 14.87,
            "sample/ki": 2.68,
            "sample/kf": 2.68,
            "sample/qh": qh,
            "sample/qk": qk,
            "sample/ql": ql,
            "monitor/data": 0.0,
            "monitor/bm1_time": time,
            "monitor/bm1_counts": 1e5,
            "monitor/bm2_time": time,
            "monitor/bm2_counts": counts,
        }.items():
            f[f"entry1/{name}"] = column(value)
        f["entry1/end_time"] = [b"2021-08-11 12:00:00"]
        f["entry1/sample/description"] = [b"BFO film"]
        f["entry1/sample/name"] = [b"sample"]
        f["entry1/experiment/file_name"] = [path.name.encode()]
    return path


def write_bt4(directory, number, qx, qz, counts, qy=0.0, minutes=0.5, units="Q"):
    """Write mgtrn<number>.bt4 holding one line scan."""
    n = len(counts)
    qx, qy, qz = (np.broadcast_to(np.asarray(q, float), n) for q in (qx, qy, qz))
    path = directory / f"mgtrn{number:03d}.bt4"
    lines = [
        f"'{path.name}' 'Jun 12 2019 10:20' '{units}' 1000. 1. 1. {n} 'RAW'",
        "  Filename         Date            Scan       Mon    Prf  Base   #pts  Type",
        "Comment",
        "60 40 40 80 30 30 30 1 1 0 0.0 0 0 1",
        "Collimation      Mosaic    Orient1      Angle   Orient2",
        "3.96 3.96 3.96 90 90 90",
        " Lattice parameters",
        "0.0 0.0 14.7 3.354 3.354 300 0",
        "E center  Delta E  Ef Wanted  Monochromator  Analyzer  T",
        "0.5 0.5 0.5 0.01 0.0 0.01 0.0",
        " Q(hkl) scan center   Delta Q   H-field",
    ]
    if units == "B":
        lines += [f" {i} {10.0 * i} 0.1 {10.0 * i + 1}" for i in range(1, 7)]
        lines += [" Mot:    Start       Step      End"]
    lines += ["   QX        QY        QZ        E   T-act  min       Counts"]
    lines += [
        f"{a:.4f} {b:.4f} {c:.4f} 0.0 300.0 {minutes} {d}"
        for a, b, c, d in zip(qx, qy, qz, counts)
    ]
    path.write_text("\n".join(lines) + "\n")
    return path
