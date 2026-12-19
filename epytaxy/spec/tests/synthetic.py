"""
Made-up photoemission and THz files, as the repository has no such data to test with.

They put each value on the line where the reader looks for it. They do not prove that
every real instrument file loads.
"""

import numpy as np


def _filler(n):
    return ["-"] * n


def write_xps(path, counts, excitation=1486.6, start=900.0, step=0.1, work=4.5):
    lines = [
        *_filler(23),
        *("2023", "5", "16"),
        *_filler(13),
        str(excitation),
        *_filler(8),
        str(work),
        *_filler(9),
        *("eV", str(start), str(step)),
        *_filler(14),
        *map(str, counts),
        "end of experiment",
    ]
    path.write_text("\n".join(lines) + "\n")
    return str(path)


def write_ups(path, counts, excitation=21.22, step=0.1, work=4.5):
    lines = [
        *_filler(23),
        *("2023", "5", "16"),
        *_filler(21),
        str(work),
        *_filler(9),
        *("eV", str(excitation), str(step)),
        *_filler(14),
        *map(str, counts),
        "end of experiment",
    ]
    path.write_text("\n".join(lines) + "\n")
    return str(path)


def write_thz(path, time, field):
    derivative = np.gradient(field, time)
    path.write_text(
        "".join(f"{a}\t{b}\t{c}\n" for a, b, c in zip(time, field, derivative))
    )
    return str(path)
