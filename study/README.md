# The experiments behind Nobet: programs, data sources, results

Maintained by Ilkim Aydar, University of the District of Columbia. A manuscript that describes the method is in preparation. Contact: ilkim.aydar@udc.edu

**What we asked.** One broken service makes many healthy ones raise alarms, and an agent on call cannot read them all. Which ones may it leave out? Every service becomes one line. From the few incidents that the operator has closed in the same system, the method learns which lines to read, so that at most a chosen share of new kinds of incidents is missed, if the faulty service has raised an alarm and the kinds could as well have come in another order. A line has 18 facts of its alarms and nine scores of three published rankers (BARO, N-Sigma, CIE).

## Start here
The notebook `Nobet_Benchmarks.ipynb` at the top of the repository repeats the main measurements and says PASS or FAIL for each number.

## Folders
| folder | content |
|---|---|
| `src/homelist/` | the method: alarm rule (`alarms.py`), facts of a line (`facts.py`), weights (`points.py`), the list with its promise and the expected length (`reading.py`), fixed rules (`rivals.py`) |
| `src/study/` | the study: `data.py` reads alarm files and scores, `run_final.py` makes every number of the results, `read_final.py` and `report_final.py` make tables and the verdicts of the last plan, `learn_elsewhere.py` the weights from other systems (`elsewhere.json`), `split_rival.py` with `read_split.py` the plain way that divides the closed incidents into two parts |
| `src/extraction/` | from public recordings to alarm files and scores: `rcaeval.py`; `openrca2_inesc.py`; `run.py` (AIOps 2025, OpenRCA, DejaVu); `second_test_scores.py` its scores; `fresh2.py` with `scores_too.py` (AIOps 2026, RCA100, Sock Shop 2023); `loaders.py` fetches and checks all files |
| `src/agent/` | the test with a small language model: `make_prompts.py` the prompts, `ask.py` with `llm.py` the answers, `score.py` the scores |
| `src/agent_large/` | the test with two larger language models on the pages of the last test: `pages.py` what each extract shows, `prompts.py` the words, `job/` the run on a graphics processor, `score.py` the verdicts, `forecast.py` and `forecast_readers.py` the chances that the plan gives |
| `src/rivals/` | learned rivals (logistic regression, LambdaMART and others) on the same facts and examples; the folder holds the form of the package at that time |
| `src/second_program/` | the method once more, written from the text alone by a separate session of the AI system, which had not seen the first program (`twin_g.py`, `kernel_g.cpp`), with every choice that the text had left open (`CHOICES.md`); `compare_stored.py` compares its lists with the stored ones, page by page |
| `src/checks_upg/` | checks made after the last test ([`plans/PLAN_UPG.md`](plans/PLAN_UPG.md)): `upg.py` other ways to set the cut, other conformity scores, lists without one group of facts, pull, start and waiting time; `stored.py` missed causes at five miss rates from `results/systems`; `timing.py` processor seconds; `upg_tables.py` their tables |
| `src/checks_ref2/` | further checks made after it ([`plans/PLAN_REF2.md`](plans/PLAN_REF2.md)): `r1.py` pages found without the beginning of the fault, `r7.py` incidents closed later, `r8.py` both lists together, `r10.py` a second fault laid over the page, `ref2_tables.py` their tables; `r1.py` and `r10.py` need files with every alarm, which `data/` does not keep. For AIOps 2026 the column `second` of `r1_full.csv` and `r1_false.csv` is left empty, because data of that source may not be passed on. |
| `theory/` | a program that tests the statements behind the method on small worlds in exact fractions (`exact_worlds.py`) |
| `src/tables/` | `recount.py` counts the main numbers again from the result files, with code of its own; `second_count.py` does so for the numbers of the later analyses and of the agent test, `second_count_late.py` for those that were added on 25 December; `gaps.py` counts what a gap or wrong names in the record do, faults on a link between two services, and the causes that raised no alarm, `second_count_gaps.py` counts all of it again: both stand here to be read, because they open the alarm file of AIOps 2026, which names no licence (what the second one printed: `results/paper/second_count_gaps.txt`); `louder_end.py` and `second_count_louder.py` count how often the lists hold either end of a broken link, or the louder one (`results/paper/louder_end.csv`); `fixed_misses.py` shows which methods miss as many causes as the protocol lets them, and that the others have equal values at the cut; `agent_table.py` makes the table of the agent test; `recount_agent_large.py` counts the test with two larger models again from its public rows; `compare_checks.py` sets the files of a new run of the later checks against the stored ones |
| `data/` | alarm files and scores of the systems that we had seen, made by the programs in `src/extraction/`; licences in `data/alarm_files.csv` |
| `results/` | `systems/`: one result file per system; `paper/`: the numbers behind every table and figure, `printed_numbers.csv` lists the numbers of the text with their files, `upg_numbers.csv` and `ref2_numbers.csv` those of the later checks (their column `source` leaves out `paper/`); `checks_upg/` the files without names that `stored.py` and `timing.py` wrote and the counts of pages by waiting time, `checks_ref2/` one row per system and page of the runs of `checks_ref2/`, with numbers in place of names; `agent/` prompts, answers and scores; `agent_large/` the same for two larger models, with the answers on AIOps 2026 in short form; `split_rival/` the rows of the divided record (on the last test: `paper/rows_split_last.csv`, `rows_split_growing_last.csv`, `rows_divided.csv`; the programs `src/study/split_last.py` and `src/tables/second_count_divided.py` stand here to be read, because they need facts of the pages of AIOps 2026, which names no licence); `development/`: trials that shaped the method |
| `plans/` | hypotheses, limits and programs that were fixed before each test, with all amendments |
| `tests/` | unit tests, and a test that repeats known results |

`MANIFEST.tsv` lists every file with size and SHA-256. `PROVENANCE.tsv` gives for every program the SHA-256 of the file that ran, and says whether anything besides comments was changed for this archive.

## Which file, which program
| numbers in | made by |
|---|---|
| `results/paper/case_services.csv` | `src/homelist/` on one page of Train Ticket |
| `results/paper/case_units.csv` | `src/homelist/reading.py` on the same page |
| `results/paper/systems_final.csv` | `src/study/run_final.py` |
| `results/paper/table_tests.csv` | the plans in `plans/` and the runs of the three tests |
| `results/figures/main.data.csv` | `src/study/run_final.py --parts kind`, `read_final.py` |
| `results/paper/opened_main.csv` | `src/study/run_final.py --parts kind`; learned rival: `src/rivals/rivals_g.py` |
| `results/paper/opened_curve.csv` | `src/study/run_final.py --parts curve` |
| `results/paper/opened_time.csv` | `src/study/run_final.py --parts time` |
| `results/paper/case_signals.json` | `src/extraction/openrca2_inesc.py` |
| `results/paper/table_facts.csv` | `src/homelist/facts.py`, `src/study/learn_elsewhere.py` |
| `results/paper/table_data.csv` | `src/study/run_final.py` |
| `results/paper/table_first_plan.csv` | first test, plans D, D1, D2 (stored results) |
| `results/paper/table_first_methods.csv` | first test (stored results) |
| `results/paper/table_second_plan.csv` | second test, plan E (stored results) |
| `results/paper/table_last_plan.csv` | `src/study/report_final.py`, plan G |
| `results/paper/case_prompt.csv` | `src/agent/make_prompts.py` |
| `results/paper/table_agent.csv` | `src/agent/` |
| `results/paper/table_agent2.csv` | `src/agent_large/score.py`; `src/tables/recount_agent_large.py` |
| `results/paper/table_agent2_tests.csv` | the same |
| `results/paper/table_agent2_systems.csv` | the same |
| `results/paper/opened_ratio.csv` | `src/study/run_final.py --parts kind` |
| `results/figures/allcurves.data.csv` | `src/study/run_final.py --parts curve` |
| `results/paper/table_read.csv` | rows in `results/paper/rows_read.csv`; `src/tables/second_count.py` |
| `results/paper/opened_rates.csv` | `src/study/run_final.py` |
| `results/systems` | `src/study/run_final.py --parts kind` |
| `results/paper/table_all_fixed.csv` | `src/study/run_final.py --parts kind` |
| `results/paper/table_order.csv` | `src/study/run_final.py`; rows in `results/paper/opened_order.csv` |
| `results/paper/table_parts.csv` | `src/study/run_final.py`; last block: `results/development/ablation.csv` |
| `results/paper/table_division.csv` | `src/study/split_rival.py`, `read_split.py` |
| `results/paper/table_learners.csv` | `src/rivals/rivals_g.py`; rows in `results/rivals/` |
| `results/paper/table_gaps.csv` | `src/tables/gaps.py`; counted again by `second_count_gaps.py` |
| `results/paper/upg_constructions.csv`, `upg_scores.csv`, `upg_time_misses.csv` | `src/checks_upg/upg.py main time`, `upg_tables.py` |
| `results/paper/upg_ablation.csv` | `src/checks_upg/upg.py ablate`, `upg_tables.py` |
| `results/paper/upg_sensitivity.csv`, `upg_wait.csv` | `src/checks_upg/upg.py sens wait`, `upg_tables.py` |
| `results/paper/upg_miss_rates.csv`, `upg_faults.csv` | `src/checks_upg/stored.py`, `upg_tables.py`; types of fault numbered in `upg_faults.csv` |
| `results/paper/upg_cost.csv`, `upg_scaling.csv` | `src/checks_upg/timing.py`, `upg_tables.py` |
| `results/paper/ref2_pages.csv`, `ref2_systems.csv` | `src/checks_ref2/r1.py`, `ref2_tables.py` |
| `results/paper/ref2_delays.csv` | `src/checks_ref2/r7.py`, `ref2_tables.py` |
| `results/paper/ref2_union.csv` | `src/checks_ref2/r8.py`, `ref2_tables.py` |
| `results/paper/ref2_two.csv` | `src/checks_ref2/r10.py`, `ref2_tables.py` |

## Runs, machine and time
Machine of all runs but the last test and the one with two larger language models: Google Colab, high-memory runtime without a graphics processor: 8 virtual processors (AMD EPYC 7B12), 51 GB of memory, Python 3.13. Minutes from the first to the last cell of a run. "Beside other jobs" means that other programs ran on the same machine, so these times are upper values.

| run | what | command | minutes | machine shared | result |
|---|---|---|---|---|---|
| DC-03 | RCAEval: alarms of 735 recordings | `cd src/extraction; PYTHONPATH=.. python3 rcaeval.py OUT` | 7.1 | beside other jobs | data/alarms/rcaeval.bin |
| DC-09 | RCAEval: services that stopped | `part of rcaeval.py` | 1.0 | beside other jobs | data/alarms/rcaeval.bin |
| DC-12e | RCAEval: scores of three rankers at the page | `part of rcaeval.py` | 4.8 | beside other jobs | data/scores/development.bin |
| DC-D03 | OpenRCA 2.0 and INESC TEC: alarms, first half | `cd src/extraction; python3 openrca2_inesc.py --jobs 8 --half dev --minutes 40` | 14.0 | beside other jobs | data/alarms/openrca2_inesc_1.bin |
| DC-07 | the same, second half | `cd src/extraction; python3 openrca2_inesc.py --jobs 8 --half sealed --minutes 75` | 12.3 | beside other jobs | data/alarms/openrca2_inesc_2.bin |
| DC-12r | the same: scores of three rankers | `cd src/extraction; python3 openrca2_inesc_scores.py ../../data/pages_openrca2_inesc.json --jobs 8 --minutes 85` | 24.5 | beside other jobs | data/scores/development.bin |
| DC-40a | second test: alarms of AIOps 2025, Telecom, Market 1 and 2 | `cd src/extraction; python3 run.py --jobs 8 --half all --history 300,1200 --sets a25,isp,market1,market2` | 57.7 | beside other jobs | data/alarms |
| DC-40b | second test: alarms of the bank | `cd src/extraction; python3 run.py --jobs 8 --half all --history 300,1200 --sets bank` | 15.8 | beside other jobs | data/alarms/bank.bin |
| DC-43 | second test: scores of three rankers | `cd src/extraction; python3 second_test_scores.py ../../data/pages_second_test.json --jobs 8 --half all --sets a25,bank,isp,market1,market2` | 60.1 | beside other jobs | data/scores |
| DC-41 | second test: all hypotheses of plan E on its five systems | `an earlier form of the program, not contained; plan and result are stored` | 28.0 | beside other jobs | results/development/second_test_hypotheses.json |
| DC-47 | choice of the fixed rule and of the points, all systems | `an earlier form of the program, not contained` | 9.6 | beside other jobs | results/development/choice_table.csv |
| DC-48a | lists by the number of closed kinds, development systems | `an earlier form of the program with the same list` | 10.6 | beside other jobs | results/paper/opened_curve.csv |
| DC-48b | the same, systems of the second test | `an earlier form of the program with the same list` | 6.2 | beside other jobs | results/paper/opened_curve.csv |
| DC-57c | final program on the five systems of the second test | `cd src/study; PYTHONPATH=.. python3 run_final.py --files ... --shas ... --raw ... --jobs 8` | 5.8 | alone | results/systems |
| DC-57d | final program on RCAEval | `the same` | 4.7 | alone | results/systems |
| DC-57e | final program on OpenRCA 2.0 and INESC TEC | `the same` | 21.1 | alone | results/systems |
| DC-58a | last test: AIOps 2026, first part | `cd src/extraction; python3 scores_too.py --jobs 8 --half all --sets net26p1 --history 300,1200` | 62.3 | beside other jobs | not passed on (no licence) |
| DC-58b | last test: AIOps 2026, second part | `cd src/extraction; python3 scores_too.py --jobs 8 --half all --sets net26p2 --history 300,1200` | 4.0 | alone | not passed on (no licence) |
| DC-58c | last test: AIOps 2026, third part | `cd src/extraction; python3 scores_too.py --jobs 8 --half all --sets net26p3 --history 300,1200` | 10.2 | alone | not passed on (no licence) |
| DC-58d | last test: RCA100 and Sock Shop | `cd src/extraction; python3 scores_too.py --jobs 8 --half all --sets sock23,rca100 --history 300,1200` | 13.0 | beside other jobs | data/alarms |
| DC-G1 | last test: logistic regression, the rival named beforehand | `cd src/rivals; python3 rivals_g.py ...` | 17.2 | alone | results/rivals/DC-G1 |
| DC-G2 | last test: LambdaMART, alone and with our weights | `cd src/rivals; python3 rivals_g.py ...` | 24.6 | alone | results/rivals/DC-G2 |
| DC-G3 | last test: random forest on 27 facts | `cd src/rivals; python3 rivals_g.py ...` | 9.0 | beside other jobs | results/rivals/DC-G3 |
| DC-G4 | last test: boosted trees on histograms (27 facts) and LambdaMART on 18 facts | `cd src/rivals; python3 rivals_g.py ...` | 15.9 | beside other jobs | results/rivals/DC-G4 |
| DC-G5 | last test: random forest on 18 facts | `cd src/rivals; python3 rivals_g.py ...` | 4.8 | beside other jobs | results/rivals/DC-G5 |
| DC-S4 | learned rivals on the same facts and examples, systems of the second test | `cd src/rivals; python3 rivals_g.py ...` | 10.8 | alone | results/rivals/DC-S4 |
| DC-S5 | learned rivals on the same facts and examples, the two Train Ticket sets of RCAEval | `cd src/rivals; python3 rivals_g.py ...` | 31.4 | beside other jobs | results/rivals/DC-S5 |
| DC-S6 | learned rivals on the same facts and examples, Train Ticket of OpenRCA 2.0 | `cd src/rivals; python3 rivals_g.py ...` | 23.1 | beside other jobs | results/rivals/DC-S6 |
| DC-S7 | learned rivals on the same facts and examples, nine small systems, the slower learners | `cd src/rivals; python3 rivals_g.py ...` | 3.2 | beside other jobs | results/rivals/DC-S7 |
| DC-S3 | a small language model reads three extracts of 85 pages | `cd src/agent; python3 ask.py OUT.json` | 26.1 | alone | results/agent |
| last test | last test, AIOps 2026: every kind once new, order of time | `cd src/study; PYTHONPATH=.. python3 run_final.py ... --parts kind,time --draws 10 --jobs 1` | 29 | one process on a machine with two processors (Intel Xeon, 2.1 GHz), beside other programs | results/systems |
| last test | last test, AIOps 2026: causes left out, wrong causes | `cd src/study; PYTHONPATH=.. python3 run_final.py ... --parts left,noise --draws 10 --jobs 1` | 58 | one process on a machine with two processors (Intel Xeon, 2.1 GHz), beside other programs | results/systems |
| last test | last test, AIOps 2026: growing records | `cd src/study; PYTHONPATH=.. python3 run_final.py ... --parts curve --draws 10 --jobs 1` | 115 | one process on a machine with two processors (Intel Xeon, 2.1 GHz), beside other programs | results/systems |
| last test | last test, RCA100 and Sock Shop 2023: all parts | `cd src/study; PYTHONPATH=.. python3 run_final.py ... --parts kind,time,curve,left,noise --draws 10 --jobs 1` | 5 | one process on a machine with two processors (Intel Xeon, 2.1 GHz), beside other programs | results/systems |
| DC-50 | two larger language models read five extracts of the 150 first pages of the last test | `src/agent_large/job/agent_gpu.py in the folder that results/agent_large/README.md describes` | 28.0 | one NVIDIA A100 with 80 GB of memory, 12 virtual processors, alone on its machine | results/agent_large |

Together about 9.0 hours, most of it for reading about 45 GB of public recordings. The last test, on three systems that were kept closed until the method was fixed, is in this archive: `results/last_test/verdicts.json` holds the outcome of every hypothesis, those that failed included. Making the list of one page, learning included, takes 0.03 processor seconds in the median and at most 2.1 (1,881 pages).

## Data
All recordings are public. Addresses, versions, licences and what may be passed on stand in `DATA_SOURCES.md`. The programs fetch what they need and compare checksums.

## Repeat the small run (a few minutes)
```
pip install -r requirements.txt                                             # exact versions of the runs, Python 3.11 or newer; else: pip install numpy scipy pandas pytest hypothesis
python3 -m pytest -q tests                                                  # under a minute
export PYTHONPATH=src
A=data/alarms; S() { sha256sum $1 | cut -c1-64; }
python3 src/study/run_final.py --files $A/bank.bin,$A/market2.bin --shas $(S $A/bank.bin),$(S $A/market2.bin) --raw data/scores/second_test.bin --parts kind,time --jobs 2 --out out
python3 src/study/read_final.py out out/csv                                  # tables
python3 src/tables/recount.py                                                # main numbers, PASS or FAIL
python3 src/tables/second_count.py                                           # numbers of the later analyses, equal or DIFFER
python3 src/tables/second_count_late.py                                      # those that were added last, equal or DIFFER
python3 src/tables/recount_agent_large.py                                    # the test with two larger language models, PASS or FAIL
python3 src/tables/fixed_misses.py                                           # with all other kinds closed: who misses fewer causes than allowed, and why
python3 src/study/split_rival.py results/rivals/first17.npz results/systems out_split  # the divided record, about a minute; the growing records only of the systems whose stored file holds curves; then python3 src/study/read_split.py out_split
python3 src/second_program/compare_stored.py "ops hs"                        # lists of the second program against the stored ones (needs g++)
python3 theory/exact_worlds.py                                               # the statements in exact fractions
```

## Repeat the full run
```
pip install -r requirements_full.txt
cd src/extraction                                                            # needs about 25 GB of free disk; recordings are removed after use
PYTHONPATH=.. python3 rcaeval.py out                                         # 735 recordings, 269 MB
python3 openrca2_inesc.py --jobs 8 --half dev; python3 openrca2_inesc.py --jobs 8 --half sealed
python3 openrca2_inesc_scores.py ../../data/pages_openrca2_inesc.json --jobs 8
python3 run.py --jobs 8 --half all --history 300,1200 --sets a25,isp,market1,market2,bank      # alarms of the second test; the next line makes the scores
python3 second_test_scores.py ../../data/pages_second_test.json --jobs 8 --half all --sets a25,bank,isp,market1,market2
python3 scores_too.py --jobs 8 --half all --sets net26p1 --history 300,1200  # then net26p2, net26p3, and sock23,rca100
cd ../study && PYTHONPATH=.. python3 run_final.py --files a.bin,b.bin --shas ...,... --raw raw.bin --parts kind,time,curve,left,noise --jobs 8 --out out
PYTHONPATH=.. python3 report_final.py out                                    # verdicts of the last plan
```

## Limits
- The systems of the first two tests shaped the method. Their numbers are optimistic; the manuscript says so.
- The repository of AIOps 2026 prints no licence. We publish our results on it and none of its data: no alarm file, no scores, and numbers in place of the names of its machines, faults and incidents and of its clock times. The answers of two language models quote its alarms, so for its 110 pages they are given in short form: which part was named, as a number, the length of the answer, right or wrong. `src/extraction/` makes the alarm files from the public address.
- The programs of the first two tests are not repeated here; their plans and results are.

## Licence
Programs: MIT. Texts, plans and results: CC BY 4.0. See the front page of the repository; the data keep the licences of their owners.

## How this archive was made
Claude (Anthropic), a generative artificial intelligence system, wrote and ran the programs under the direction of the authors, who take full responsibility for the content.
