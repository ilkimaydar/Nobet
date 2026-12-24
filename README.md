# Nobet

**Tells an agent on duty which services to read when an alarm wakes it, learned from the first incidents of a system and with a miss rate that you choose.**

Kept by Ilkim Aydar, University of the District of Columbia. A manuscript that describes the method is in preparation.

<!-- project: badges -->
[![Code: MIT](https://img.shields.io/badge/Code-MIT-blue.svg)](LICENSE)
[![verification](https://github.com/ilkimaydar/Nobet/actions/workflows/ci.yml/badge.svg)](https://github.com/ilkimaydar/Nobet/actions/workflows/ci.yml)
[![Quickstart in Colab](https://img.shields.io/badge/Colab-Quickstart-F9AB00)](https://colab.research.google.com/github/ilkimaydar/Nobet/blob/main/Nobet_Quickstart.ipynb)
[![Benchmarks in Colab](https://img.shields.io/badge/Colab-Benchmarks-F9AB00)](https://colab.research.google.com/github/ilkimaydar/Nobet/blob/main/Nobet_Benchmarks.ipynb)
[![Demo](https://img.shields.io/badge/Hugging_Face-Demo-FFD21E)](https://huggingface.co/spaces/ilkimaydar/Nobet-demo)
<!-- end -->

**Nobet** (from Turkish *nöbet*, duty on call) decides which services an on-call agent has to read when an alarm wakes it. When one part of a system fails, many healthy ones raise alarms with it: in a network of 72 machines nearly every machine has an alarm near the page. A fixed rule, the largest deviation first, has to read 43 of them if it may miss at most one new kind of incident in ten, and Nobet 21. It works in two steps:

1. **Weights from the operator's own closed incidents** (`ReadingList.close`). Every service with an alarm is one line with 18 facts of its alarms; our experiments add nine scores of three published root-cause rankers. The weights are learned from the first incident of every closed kind and from the new page together.
2. **A list with a promise** (`ReadingList.read`). Each service is supposed once to be the cause. It is left off the list if the new incident would then look stranger than nearly all closed ones. You choose the share of new kinds whose cause may be missed, and the list keeps to it, provided that the kinds could as well have come in another order and that the faulty service has raised an alarm.

## Installation and quick start

```bash
pip install git+https://github.com/ilkimaydar/Nobet      # Python 3.10 or newer, needs numpy, pandas and scipy
python -m nobet.selftest  # a few seconds
```

```python
from nobet import ReadingList, example

incidents = example()                          # 86 pages of a public system, the shop Online Boutique of RCAEval
new = incidents[-1]                            # the page that has just come in; its cause is known here, so we can look

todo = ReadingList(alpha=0.10)                 # miss at most one new kind of incident in ten
for old in incidents:
    if (old.cause, old.kind) != (new.cause, new.kind):
        todo.close(old)                        # the first incident of every kind counts
print(len(todo.closed), "closed kinds;", todo.needed, "are needed before anything can be left off")

for line in todo.read(new.page):
    print(f"{'read' if line.read else '    '}  {line.service:24s} {line.chance:.2f}")
print("the faulty service was", new.cause)
```

### In place of "read every service that has an alarm"

A page is the set of alarms near it. `robust_z` and `alarms` turn a signal with one value per second into alarms with the rule of our experiments; any other alarm system does as well, if it says how far a signal is off.

```python
from nobet import Alarm, Incident, Page, ReadingList

page = Page(asked_by="shop-front", alarms=[                       # who woke the agent, and what lies near the page
    Alarm("shop-front", "latency", age=0, size=12),               # age: seconds before the page; size: robust standard deviations
    Alarm("payment", "processor", age=40, size=55), Alarm("payment", "latency", age=20, size=30),
    Alarm("cart", "latency", age=5, size=6)])

todo = ReadingList(alpha=0.25)
for cause, other, size in (("payment", "cart", 60), ("cart", "mail", 45), ("mail", "stock", 30), ("stock", "payment", 20)):      # four closed incidents
    todo.close(Incident(Page("shop-front", [Alarm("shop-front", "latency", 0, 10), Alarm(cause, "processor", 30, size), Alarm(cause, "latency", 15, size / 2), Alarm(other, "latency", 2, 5)]), cause, "cpu"))
print([(line.service, line.read) for line in todo.read(page)])
```

## Notebooks for Google Colab

`Nobet_Quickstart.ipynb` plays the public example in half a minute. `Nobet_Benchmarks.ipynb` repeats our measurements: it makes alarms and scores of one shop again from the public recordings, makes the lists of several systems again, two of them from the last test, and compares each main number with the stored one, one line each, PASS or FAIL. A processor is enough for both, and no sign-in to any service is needed.

## Repeating the experiments

### Hardware

| part | machine | time |
|---|---|---|
| package, verification, tables, figures | any computer with two processors | minutes |
| lists of the opened systems from the stored alarms | the same | hours |
| all runs but the last test | Google Colab, high-memory runtime without a graphics processor: 8 virtual processors (AMD EPYC 7B12), 51 GB of memory, Python 3.13 | 8.5 hours together, most of it for reading public recordings |
| last test | two processors, one process | 207 minutes in four pieces |

No graphics processor was used.

### 1. Set-up and verification

```bash
git clone https://github.com/ilkimaydar/Nobet && cd Nobet
pip install ".[dev]"
python verify_nobet_theory.py       # the statements behind the method on random and hostile pages
python verify_nobet_harness.py      # modules, stored lists, unit tests, recount of the printed numbers, tables, figures
```

### 2. The runs

`python run_nobet_benchmarks.py --list` names every run with its command, `--run NAME` starts one inside `study/`, the complete archive of the experiments.

| run | what | minutes |
|---|---|---|
| DC-03 | RCAEval: alarms of 735 recordings | 7.1 |
| DC-09 | RCAEval: services that stopped | 1.0 |
| DC-12e | RCAEval: scores of three rankers at the page | 4.8 |
| DC-D03 | OpenRCA 2.0 and INESC TEC: alarms, first half | 14.0 |
| DC-07 | the same, second half | 12.3 |
| DC-12r | the same: scores of three rankers | 24.5 |
| DC-40a | second test: alarms of AIOps 2025, Telecom, Market 1 and 2 | 57.7 |
| DC-40b | second test: alarms of the bank | 15.8 |
| DC-43 | second test: scores of three rankers | 60.1 |
| DC-41 | second test: all hypotheses of plan E on its five systems | 28.0 |
| DC-47 | choice of the fixed rule and of the points, all systems | 9.6 |
| DC-48a | lists by the number of closed kinds, development systems | 10.6 |
| DC-48b | the same, systems of the second test | 6.2 |
| DC-57c | final program on the five systems of the second test | 5.8 |
| DC-57d | final program on RCAEval | 4.7 |
| DC-57e | final program on OpenRCA 2.0 and INESC TEC | 21.1 |
| DC-58a | last test: AIOps 2026, first part | 62.3 |
| DC-58b | last test: AIOps 2026, second part | 4.0 |
| DC-58c | last test: AIOps 2026, third part | 10.2 |
| DC-58d | last test: RCA100 and Sock Shop | 13.0 |
| DC-G1 | last test: logistic regression, the rival named beforehand (its command needs the files that the other programs make; see study/README.md) | 17.2 |
| DC-G2 | last test: LambdaMART, alone and with our weights (its command needs the files that the other programs make; see study/README.md) | 24.6 |
| DC-S4 | learned rivals on the same facts and examples (its command needs the files that the other programs make; see study/README.md) | 10.8 |
| DC-S5 | learned rivals on the same facts and examples (its command needs the files that the other programs make; see study/README.md) | 31.4 |
| DC-S6 | learned rivals on the same facts and examples (its command needs the files that the other programs make; see study/README.md) | 23.1 |
| DC-S7 | learned rivals on the same facts and examples (its command needs the files that the other programs make; see study/README.md) | 3.2 |
| DC-S3 | a small language model reads three extracts of 85 pages | 26.1 |
| last-kind-time | last test, AIOps 2026: every kind once new, order of time (its command needs the alarm files of AIOps 2026, which src/extraction/scores_too.py makes from the public address) | 29.0 |
| last-left-noise | last test, AIOps 2026: causes left out, wrong causes (its command needs the alarm files of AIOps 2026, which src/extraction/scores_too.py makes from the public address) | 58.0 |
| last-curve | last test, AIOps 2026: growing records (its command needs the alarm files of AIOps 2026, which src/extraction/scores_too.py makes from the public address) | 115.0 |
| last-shops | last test, RCA100 and Sock Shop 2023: all parts | 5.0 |

### 3. Tables and figures from the stored results

```bash
python export_nobet_tables.py       # results_nobet/tables/tables.md
python plot_nobet_figures.py        # results_nobet/figures/*.pdf and *.png
```

## What we measured

Three systems stayed closed until the method, its settings, one main statement and thirteen others with their limits were fixed (`study/plans/PLAN_G.md`). Lines that have to be read on the first page of a new kind of incident, on average, if at most one kind in ten may be missed:

| system | with alarms near the page | largest deviation first | equal weights, nothing learned | Nobet |
|---|---|---|---|---|
| AIOps 2026, a network | 71.7 | 43.3 | 37.2 | **20.8** |
| RCA100, a shop | 18.3 | 13.6 | **10.6** | 13.2 |
| Sock Shop 2023 | 13.8 | 5.8 | 7.3 | **1.8** |

**What an agent reads in the order of time.** Both lists together have 49 percent of the lines that the fixed rule needs over the three systems (95 percent interval 42 to 56) and 71 percent on AIOps 2026. Ours missed 16 of 301 causes, the fixed rule 8.

**A small language model as the reader.** On 69 pages of the opened systems it named the right service 41 times in a hundred when it saw our list, 9 times with everything near the page, and 17 times with the same number of services chosen by the size of their alarms. Without any model, the top line of our list alone names the right one 61 times in a hundred. Larger models were not tested.

In the order of time, the first list held the cause of 113 of 123 new kinds. The main statement and twelve of the others held; the one on the forecast of the length failed (see below). The outcomes stand in `study/results/last_test/verdicts.json`, the comparison with logistic regression in `study/results/rivals/last_test/`.

## Results in this repository

* `results_nobet/tables/`: the numbers behind our tables and figures as CSV, `tables.json` (how each table is printed), `tables.md`.
* `results_nobet/figures/`: our figures.
* `study/results/`: one result file per system with one row per page and method (not only means), and `printed_numbers.csv`, which names the file behind each number of the text. The files on AIOps 2026 hold numbers in place of the names of machines, faults and incidents, because its source prints no licence.
* `study/data/`: alarms and ranker scores of the other systems, made from public recordings; `study/data/alarm_files.csv` names source and licence of each file.

## Structure

* `nobet/`: the package. `listing.py` (pages, incidents, the list), `selftest.py`, `data/` (the public example), and seven modules of the experiments: `alarms.py` (from a signal to alarms), `facts.py` (18 facts of a line), `points.py` (weights), `reading.py` (the list with its promise, expected length), `rivals.py` (fixed rules), `recordings.py`, `table.py`.
* `study/`: programs, plans, tests, alarm files and results of the experiments; start with `study/README.md` and `study/DATA_SOURCES.md` (addresses, versions, checksums and licences of all public data).
* `project.json` with name, author, version and addresses; `sync_metadata.py` writes them into all other files.
* `verify_nobet_theory.py`, `verify_nobet_harness.py`, `run_nobet_benchmarks.py`, `export_nobet_tables.py`, `plot_nobet_figures.py`, `figures/`.

## Where it does not help

* **Learning can cost more than it brings.** On RCA100 the learned list is longer than the one with equal weights (table above).
* **Between twelve and eighteen closed kinds a plain division is enough.** Nine closed kinds set the cut and the others teach: this simple way was as short as ours or shorter there. With exactly nine closed kinds and with twenty to thirty it needs 8 to 29 percent more lines. Over all seventeen opened systems it needs 9 percent more lines (`study/src/study/split_rival.py`).
* **The forecast of the length is too long on average.** `reading.py` says beforehand how long the lists will be. We had declared that between 0.90 and 1.10 of the forecast lines would come; 0.83 came.
* **Weights of other systems.** They helped between shops. On the network they led to 52.5 lines, more than the fixed rule.
* **Neither alarms nor rankers set the causes apart.** In the telecommunication system of the second test the list holds 14.2 services per page, nearly all of them, and every other method reads as much.
* **Very few closed kinds.** In the second market the ranker BARO alone needs 5.5 services per page and our list 7.0. Before the ninth kind is closed, a list at a miss rate of 0.10 leaves nothing off.
* **A service that never failed before.** We took all incidents of one service out of the record and asked for its page. On the two shops of the last test the list then held 35 of 40 causes; with a random record of the same size it held 37.
* **The faulty service raises no alarm.** The promise does not cover it, and it is an average over incidents, not a statement about one given list.
* The systems of the first two tests shaped the method, so their numbers are optimistic.

## Citation

<!-- project: citation -->
```bibtex
@software{aydar2026nobet,
  author = {Aydar, Ilkim},
  title = {Nobet: which services an agent on duty has to read when an alarm wakes it, with a miss rate that you choose},
  year = {2026},
  version = {0.1.0},
  url = {https://github.com/ilkimaydar/Nobet},
  note = {a manuscript that describes the method is in preparation}
}
```
<!-- end -->

## Licence

Programs: [MIT](LICENSE). Texts, plans, figures and results: [CC BY 4.0](LICENSE-TEXTS.md). The alarm files in `study/data/` and `nobet/data/` are made from the data of others and keep the licence of their source, which `study/data/alarm_files.csv` names; those from AIOps 2025, OpenRCA and RCA100 may not be used commercially, and the one from RCA100 has to stay under the licence of its source. `THIRD_PARTY.md` has the list. Recordings are not contained; the programs fetch them from the addresses in `study/DATA_SOURCES.md` and stop if a file is missing or its checksum differs.

## How it was made

Claude (Anthropic), a generative artificial intelligence system, wrote and ran the programs under the direction of the authors, who take full responsibility for the content.
