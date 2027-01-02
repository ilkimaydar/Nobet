# Plan of the checks of the list's form

*A cleaned copy of the plan written on 1 January 2027 at 15:02 UTC, before any of these runs: paths of the working machine and names of working steps are taken out or replaced by those of this archive, and "paper" reads "manuscript". Variants, measures and what counts are as they were fixed.*

Status of every run below: counted afterwards, on opened data. The three planned tests and their verdicts are not touched. Nothing is tuned on any variant.

## What is run
Program `src/checks_upg/upg.py`; miss rate 0.10; all fixed values as in the manuscript: pull 3, wait 60 s, 27 facts, same start.

- **A. Other ways to build the list from the same facts and learner:** (1) ours; (2) plug-in: weights from the closed units, closed units judged by one-step leave-one-out weights, the new page by the closed units' weights; (3) leave-one-out cross-conformal (jackknife+ form): each closed unit and the new line judged by weights refitted without that unit; (4) in-sample: closed units judged by weights that saw them. The divided record is already stored (plan R1) and is not run again.
- **B. Other conformity scores inside our construction (same weights):** share (ours), rank on the page, cumulative share from the top down (adaptive sets), margin to the best other line, raw points.
- **C. Ablation of fact groups:** without strength (9), time (6), count (3), ranker scores (9); ranker scores alone (9, the direct form of a learned layer over published rankers); strength alone.
- **D. Sensitivity:** pull 0.3, 1, 10, 30; start at zero weights; wait 0, 30, 120 s after the page (alarm facts change, ranker scores stay those of the page).
- **E. Empirical miss rates from stored arrays** (`stored.py`): over random records (curve part) and in the order of time at the five stored miss rates; causes missed by both lists by type of fault and by number of lines.
- **F. Running time** (`timing.py`): processor seconds for the first and the second list of the pages of the last test, one thread; scaling over closed units and lines on made-up pages.

## Data
Seen systems (17): `data/alarms` and `data/scores`. Held back (3): the five trimmed alarm files and the raw scores, made again from the executed notebooks of the last test; their SHA-256 equal the ones recorded when they were trimmed. Checked before the runs: all 20 systems give the same lines per page and kinds as the stored results.

## Protocols and measures
- **Every kind once new** (first list, first page of every kind): lines per page, ratio of mean lines variant / ours, geometric mean over the systems of a group (last test 3, second test 5, development 12), 95 percent interval from 10,000 bootstrap samples of kinds within each system; causes missed.
- **Order of time** (clocked systems, as in `run_final.py`: closed 1,200 s earlier, from the ninth closed kind): A and B: lines and causes missed, first list on the first pages of new kinds and on all pages; exact binomial one-sided test of "missed more than 0.10".

Every baseline gets the same facts, learner, pull and examples; none has a free setting.

## What counts for or against (fixed before the runs)
- **A:** if the plug-in or in-sample lists miss clearly more than 0.10 of the new kinds (one-sided p < 0.05) and ours do not, the joint learning is supported; if they keep 0.10 and are not longer, the manuscript says that the failure it had described for the plain way did not show on these data. If cross-conformal lists are clearly shorter than ours (interval of cross / ours below 1), the manuscript says that the simpler form, which proves only 1 − 2α, was shorter in practice.
- **B:** if another score gives clearly shorter lists than the share on the last test and on the seen systems, the manuscript says that the share is not the best score.
- **C:** every group's effect is printed; a group whose removal makes lists clearly shorter is named.
- **D:** if pull 1 or 10 changes the geometric-mean length by more than 10 percent, the manuscript says that the lengths depend on the pull. Wait: descriptive, no claim.
- **E, F:** descriptive.
