# Worklog

Refactor of epytaxy on the branch `refactor/xrd-rsm`, started 2026-12-19.

There is one entry per commit, oldest first, under the commit's title. Each entry
says what changed, why, and whether any **results** change. "Results" means numbers
or plots that code which already worked would give you.

Results were checked by recording the full output of the original X-ray code
(commit `f1cfdc9`) and comparing it, value for value, after each X-ray commit.

---

## TEST: track the existing spm tests

- **What:** added `epytaxy/spm/tests/`, unchanged. The folder existed but was never
  committed.
- **Why:** these tests guard `epytaxy.spm`, and other modules import from it.
- **Results:** no change.
