# Plan G, method text: every place where the description left a choice open 
Text: plans/PLAN_G_method.md, sha256 89e32b09... My program: `twin_g.py` (NumPy) and `kernel_g.cpp` (the same steps in C++), written from this text alone.
Part A was written before any number or program of the first program for plan G was opened. "Moves numbers" says whether a reader who chooses otherwise gets other numbers.

## A. My readings, before the comparison
| No. | Part | What the text leaves open | My reading | Why | Moves numbers? |
|---|---|---|---|---|---|
| G1 | 7.1, 7.7, 7.12 | "The seventeen opened systems": the files hold twenty sets. Which seventeen? | the sets with at least ten kinds that speak (left out: re3 ss with nine kinds, re3 tt and inesc tt with nobody asking) | gives 17 systems and 1,533 speaking pages, the two numbers of PLAN_G, section 1; and only without re3 ss do I get the printed points from elsewhere | yes: "points from elsewhere" (weights change by up to 0.04) |
| G2 | 7.1 | `n_required` does not exist in the RCAEval file | all its incidents are used | nothing else is possible | no |
| G3 | 7.1, 7.3, 7.8 | `start` is called the clock time of the fault; in the RCAEval file it is -2100 in every row (the first second of the record) | as the text says: smallest `start` + t, so in RCAEval the first page of a kind is the one that is asked about fastest | the words | yes, if a reader takes the first repetition in the file instead |
| G4 | 7.3 | "Earlier in the file" for systems whose halves stand in two files | dev2 before dev3 | order of the names | only for equal clocks |
| G5 | 7.7 | Fusion: "all sources that have a score", also those without a line on the page? A source without any score? | also those without a line; load generators left out (7.1, "ignored everywhere"); no score: sum 0 | the words | yes, a little |
| G6 | 7.7 | Fusion: "a ranker whose scores are all equal is left out": equal over all sources, or over the lines of the page? | over all sources with a score | same set as for the places | hardly |
| G7 | 7.8 | Random histories with fewer than 40 kinds left, or none | the kinds that are left; no kind left: no history (K = 20 in re1 ss, re3 ob, hs, otel-demo, market1, market2) | the words | which rows exist |
| G8 | 7.12 (b) | "Ten systems with a clock (ops, inesc, ...)": ops and inesc hold six sets | the five of them with ten kinds, and the five fresh ones | gives ten | no |
| G9 | 7.12 (b) | Largest deviation first with lists A, B and both: list B of a fixed method | T_k = value of the cause of every closed incident, same rule | 7.7: "same units, same rule" | no |
| G10 | 7.4 | Facts 19 to 27: how is "rounded to two decimals" done in the middle case | Python's round | never happens with these scores | no |
| G11 | 7.7 | 18 facts: w0 and scales | the first 18 of each | the words | no |
| G12 | 7.7 | First K: "larger value" with or without the tolerance 1e-9 | without | the words | not in 7.12 |
| G13 | 7.8 | Every kind once new: which pages are the new ones | all pages of the kind that is left out (for "all pages"), its first page (for "first pages") | 7.12 (a) asks for both | no |
| G14 | 7.11 | For how many closed kinds is the length computed in (c) | m = n = K | 7.12 (c), "with K closed kinds" | no |

---
## B. After the comparison (added later; part A is unchanged since the hash, the hashed copy is in frozen_1/)
"Program" = the first program's run_final.py, data.py, report_final.py, homelist3_pkg as of hash 1. The closing sentences stand in AMENDMENT_G1.md, point 5 (draft).
| No. | What the program did | Which reading gives his numbers | Closed by |
|---|---|---|---|
| G1 | ten kinds that speak | mine | 7.1: "A system is used if at least ten of its kinds speak." |
| G2, G3, G4 | the same | mine | sentences on `n_required` and on `start` in RCAEval |
| G5 | **gave load generators a place in the fusion**, against 7.1 ("ignored everywhere") | with them: 0 of 5,010 page lists differ, by the text 52 (all in Hotel Reservation, 60 s and 120 s) | the program was wrong and is repaired (the INESC score files hold no load generator, only those of OpenRCA 2.0 do) |
| G5 | source without any score: minus infinity | both give the same lists | 7.7: "... has the value minus infinity" (my program follows it now) |
| G6, G12 | over all sources with a score; no tolerance | mine | 7.7 |
| G7 | **a history only if at least three kinds are left to be new** | mine where both have one; K = 9 in re3 ob and K = 20 in re1 tt, re2 ss exist only in my file | 7.8 |
| G8 to G11, G13, G14 | the same | mine | - |

Found in PLAN_G.md, section 4 and in report_final.py, not in the method text:
| Place | What was open or wrong | Closed by |
|---|---|---|
| G1 | text "first pages of kinds never closed before", program: every page whose kind has no closed incident yet (308 instead of 305 on the opened systems) | program repaired |
| 7.10, G8 | seed, quantile rule, weights inside a history | sentences in 7.10 |
| G9 | which numbers of closed kinds, how many histories | list of sizes, 20 each |
| G10 | "of the faulty machine", number and seed of the control histories, fewer than nine units | sentence for G10 |
| G13 | the seventeen fixed rules were defined nowhere | new part 7.13, checked against my own implementation: 0 of 63,104 lists differ |
| all | a system with fewer than ten speaking kinds | paragraph "If a system is too small" |
| run | two jobs, but the report read one folder | report_final.py joins folders now |
