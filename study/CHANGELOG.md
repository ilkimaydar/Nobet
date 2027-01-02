# Changes
## Added 2027-01-01
- The checks made after the last test: plans (`plans/PLAN_UPG.md`, `PLAN_REF2.md`, cleaned copies), programs (`src/checks_upg/`, `src/checks_ref2/`), their stored files and tables. The programs that ran were changed so that they run from this archive, also without the files of AIOps 2026; `PROVENANCE.tsv` names each change.
- `src/tables/compare_checks.py` was written for this archive.
- In `results/paper/upg_faults.csv` the types of fault of AIOps 2026 are numbered.
## 0.1.0, 2026-12-26
- First version: the method (homelist 3.0.0), the study, the extraction programs, plans, alarm files, result files, tests and the one-click notebook.
- Programs are those that made the printed numbers. Comments were cleaned; every change beyond comments is named in `PROVENANCE.tsv`.
- `src/extraction/` holds the last version of `loaders.py` and `rawscores.py`. The runs on RCAEval, OpenRCA 2.0 and INESC TEC used earlier ones without the parts for the later sets.
- `src/extraction/rcaeval.py` and `src/tables/recount.py` were written for this archive.
