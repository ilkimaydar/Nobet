# Nobet

**When an alarm goes off, dozens of services look abnormal at once. Nobet names the few that an on-call engineer is asked to look at, and you choose how often the faulty one may be missed.**

Maintained by Ilkim Aydar, University of the District of Columbia. A manuscript that describes the method is in preparation.

<!-- project: badges -->
[![Website](https://img.shields.io/badge/Website-open-1f4b7a)](https://ilkimaydar.github.io/Nobet/)
[![Code: MIT](https://img.shields.io/badge/Code-MIT-blue.svg)](LICENSE)
[![verification](https://github.com/ilkimaydar/Nobet/actions/workflows/ci.yml/badge.svg)](https://github.com/ilkimaydar/Nobet/actions/workflows/ci.yml)
[![Quickstart in Colab](https://img.shields.io/badge/Colab-Quickstart-F9AB00)](https://colab.research.google.com/github/ilkimaydar/Nobet/blob/main/Nobet_Quickstart.ipynb)
[![Benchmarks in Colab](https://img.shields.io/badge/Colab-Benchmarks-F9AB00)](https://colab.research.google.com/github/ilkimaydar/Nobet/blob/main/Nobet_Benchmarks.ipynb)
[![Demo](https://img.shields.io/badge/Hugging_Face-Demo-FFD21E)](https://huggingface.co/spaces/ilkimaydar/Nobet-demo)
<!-- end -->

**Nobet** (from Turkish *nöbet*, duty on call) does the first step of root cause analysis for microservices. When one part of a system fails, many healthy ones raise alarms with it: in a network of 72 machines nearly every machine has an alarm near the page (the call that wakes the engineer). The loudest-first rule, which takes the largest deviation first, has to inspect 43 of them if it may miss at most one new kind of incident in ten, and Nobet, once the other 109 kinds of incidents are closed, 21.

<p align="center"><img src="results_nobet/figures/page.png" width="520" alt="Hundreds of alarms in the ten minutes before a call, and below them the reading list: 4 of 65 services, with the faulty one, route, on top."></p>

One call in a train ticket system: 65 services have alarms, the list names four, and the faulty one stands on top. It works in two steps:

1. **Weights from your own closed incidents** (`ReadingList.close`). Every service with an alarm is one line with 18 facts of its alarms; our experiments add nine scores of three published root-cause rankers. The weights are learned from the first incident of every closed kind and from the new page together.
2. **A list with a chosen miss rate** (`ReadingList.read`, conformal prediction). For every service we ask: if it were the cause, how unusual would this incident be among the closed ones? Services for which it would be more unusual than your miss rate allows are left off. The list keeps to the rate on average, provided that the kinds of incident could as well have come in another order and that the faulty service has raised an alarm.

**Older and neighbouring work.** MULTRIC (Xuan and Monperrus, 2014, [doi 10.1109/ICSME.2014.41](https://doi.org/10.1109/ICSME.2014.41)) learned how far to trust each ranker of suspicious program code, and CAVEAT (Hu et al., 2026, [arXiv 2612.32544](https://arxiv.org/abs/2612.32544)) holds part of its history back to calibrate a set that keeps a fitting cause. Nobet lets every closed kind do both jobs.

## Installation and quick start

```bash
# Python 3.10 or newer, needs numpy, pandas and scipy
pip install git+https://github.com/ilkimaydar/Nobet
python -m nobet.selftest  # a few seconds
```

```python
from nobet import ReadingList, example

# 86 pages of a public system, the shop Online Boutique of RCAEval
incidents = example()
# the page that has just come in; its cause is known here, so we can look
new = incidents[-1]

# miss at most one new kind of incident in ten
todo = ReadingList(alpha=0.10)
for old in incidents:
    if (old.cause, old.kind) != (new.cause, new.kind):
        todo.close(old)  # the first incident of every kind counts
print(len(todo.closed), "closed kinds;",
      todo.needed, "are needed before anything can be left off")

for line in todo.read(new.page)[:4]:
    print(f"{'read' if line.read else '    '}  {line.service:24s} {line.chance:.2f}")
print("... and", len(todo.read(new.page)) - 4, "more; the faulty service was", new.cause)
```

prints

```text
23 closed kinds; 9 are needed before anything can be left off
read  productcatalogservice    1.00
      adservice                0.04
      checkoutservice          0.04
      currencyservice          0.04
... and 7 more; the faulty service was productcatalogservice
```

The number is the largest miss rate at which the service is still read. One of eleven services has to be read, and it is the faulty one.

### In place of "read every service that has an alarm"

A page is the set of alarms near it. `robust_z` and `alarms` turn a signal with one value per second into alarms with the rule of our experiments; any other alarm system does as well, if it says how far a signal is off.

```python
from nobet import Alarm, Incident, Page, ReadingList

# who woke the agent, and what lies near the page
page = Page(asked_by="shop-front", alarms=[
    # age: seconds before the page; size: robust standard deviations
    Alarm("shop-front", "latency", age=0, size=12),
    Alarm("payment", "processor", age=40, size=55),
    Alarm("payment", "latency", age=20, size=30),
    Alarm("cart", "latency", age=5, size=6)])

todo = ReadingList(alpha=0.25)
# four closed incidents
for cause, other, size in (("payment", "cart", 60), ("cart", "mail", 45),
                           ("mail", "stock", 30), ("stock", "payment", 20)):
    alarms = [Alarm("shop-front", "latency", 0, 10), Alarm(cause, "processor", 30, size),
              Alarm(cause, "latency", 15, size / 2), Alarm(other, "latency", 2, 5)]
    todo.close(Incident(Page("shop-front", alarms), cause=cause, kind="cpu"))
print([(line.service, line.read) for line in todo.read(page)])
```

prints

```text
[('payment', True), ('cart', False), ('shop-front', False)]
```

The signals are `processor`, `memory`, `disk`, `sockets`, `latency`, `errors`, `load up`, `load down` and `stopped`.

## What we measured

Three systems stayed closed until the method, its settings and fourteen expectations with their limits were fixed ([`study/plans/PLAN_G.md`](study/plans/PLAN_G.md)). Services that have to be inspected on the first page of a new kind of incident, on average, if at most one kind in ten may be missed:

| system | with alarms near the page | loudest first (largest deviation) | equal weights, nothing learned | logistic regression, same facts | Nobet |
|---|---|---|---|---|---|
| AIOps 2026, a network | 71.7 | 43.3 | 37.2 | 22.8* | **20.8** |
| RCA100, a shop | 18.6 | 13.6 | **10.6** | 12.4 | 13.2 |
| Sock Shop 2023 | 13.8 | 5.8 | 7.3 | **1.7** | 1.8 |

\* on 60 of the 110 first pages, where Nobet needs 21.2.

**How the pages of these tests were set.** Each page was placed with the beginning of the fault known, and an incident without such a page is outside every number here. Over all twenty systems 62 percent of the recorded incidents raised one; in the last test 51 percent did, on the network 41. A check planned after the last test did without that knowledge: an entry service had to raise a latency or error alarm (six robust standard deviations) after five minutes without any, and that alarm set the page. On the pages found in this way, our first lists, made from the alarms alone, had 49 percent of the services of the loudest-first rule (95 percent interval 41 to 60), and in the order of time both lists together missed 15 causes, the rule's 8. The same page rule also raised about 1.5 false pages per quiet hour, some 35 a day (0.2 to 3.3 an hour by system), and a list does not tell a false page from a real one. Counts: [`ref2_systems.csv`](study/results/paper/ref2_systems.csv).

* **Learning from closed incidents is what helps; of five alternatives we tried, none was clearly better in every test.** Over the three systems logistic regression on the same facts needs 0.98 times our services (95 percent interval 0.90 to 1.07), no clear difference. The mean of boosted trees and our weights needs 0.89 times (0.80 to 0.98), and on the seventeen opened systems 0.96 times.
* **What an agent reads in the order of time.** Here the method makes two lists, one for kinds of incident that were never closed and one for the next incident of any kind, and the agent reads both. Together they have 49 percent of the services that the loudest-first rule needs over the three systems (95 percent interval 42 to 56) and 71 percent on AIOps 2026. In services per page that is 34 against 48 on the network, 9.9 against 15.5 and 1.9 against 7.2 on the two shops. Our shorter lists missed 16 of 301 causes that had raised an alarm, the rule's 8; with the causes that raised none it is 11 percent against 9. Other miss rates: at 0.15 the rule missed 22 causes, and its lists were still longer than ours at 0.10. At 0.05 ours missed 3, but on 2 of the 3 systems they were longer than the rule's at 0.10. We counted this afterwards.
* **A small language model as the reader.** On 69 pages of systems that we had seen before it named the right service 41 times in a hundred when it saw our list, 9 times with everything near the page, and 17 times with the same number of services chosen by the size of their alarms. Without any model, the top line of our list alone names the right one 61 times in a hundred.
* **Two larger models as the reader: no gain shown.** On the first pages of all 150 kinds of the last test phi-4, with 14 billion parameters, found the faulty part 21 times in a hundred from our list, 17 times from that of the loudest-first rule and 15 times from all alarms near the page. Ours minus the other list: 4.7 points, 95 percent interval -2.0 to 11.3. That excludes a loss of more than five points and proves no gain; what our list saves this reader is text, for it has 53 percent of the characters. Taken without any model, the first line of our order was right 42 times in a hundred. The larger Qwen3-30B-A3B finished 56 pages in its time, too few for a verdict. Plan, answers and a program that counts them again: [`study/results/agent_large/`](study/results/agent_large/README.md).

Before the last test we wrote down fourteen expectations with their limits. Thirteen held, the one on nine closed kinds only with the interval over the kinds of incidents and not with the one over the random draws; the forecast of the length of the lists did not (see below). Planned as well, but without a limit: the comparisons with other rules and learners, other miss rates, records of every size, a type of fault that the record does not have, and wrong names in it. Counted only afterwards, from what the run had stored: both lists together in the order of time, the divided record, a service that is new to the record on the two shops, the intervals over the ten draws, and which other learner is the best. All outcomes: [`study/results/last_test/verdicts.json`](study/results/last_test/verdicts.json). All tables: [`results_nobet/tables/tables.md`](results_nobet/tables/tables.md).

## Where it does not help

* **Learning can cost more than it brings.** On RCA100 no gain over the loudest-first rule is shown: 13.2 services against 13.6, which is 96 percent, with a 95 percent interval from 79 to 113. The learned list is also longer there than the one with equal weights (table above). With weights of other systems the network needed 52.5 services, more than the fixed rule.
* **Very few closed kinds.** Before the ninth kind is closed, a list at a miss rate of 0.10 leaves nothing off. With nine closed kinds, drawn ten times at random, our lists had 77 and 63 percent of the services of the loudest-first rule on the two shops of the last test, and fewer than the rule in 7 and 8 of the draws (95 percent intervals over the draws: 57 to 99 and 42 to 95). On the network they had 90 percent on average, but only in 5 of the 10 draws fewer than the rule, so no gain is shown there. Nine kinds can take more than nine incidents: in the last test 9 to 28 pages had come before the record held them. In the second market the ranker BARO alone needs 5.5 services per page and our list 7.0.
* **With fourteen to eighteen closed kinds a plain division of the record is shorter.** Nine closed kinds set the cut and the others teach. On the systems that we had seen before, its lists were 10 percent shorter than ours with fourteen closed kinds and 19 percent with eighteen, and about a tenth on two systems of the last test; with twelve they were not shorter. With all other kinds closed the division is longer, by 9 percent over the seventeen systems seen before and by 23 percent (13 to 36) in the last test, though not on RCA100. We counted this afterwards.
* **Wrong names in the record.** If one closed incident in ten names a wrong service, most of the gain is lost: our lists then have 88 instead of 52 percent of the services of the loudest-first rule in the last test, and 81 instead of 60 in the second one. In the last test the lists missed no more causes through it. One row for each system: [`table_gaps.csv`](results_nobet/tables/table_gaps.csv).
* **Neither alarms nor rankers set the causes apart.** In the telecommunication system of the second test the list holds 14.2 services per page, nearly all of them, and every other method reads as much.
* **The forecast of the length is too high on average.** `reading.py` says beforehand how long the lists will be. We had declared that between 0.90 and 1.10 of the forecast would come; 0.83 came.
* **A service that never failed before.** We took all incidents of one service out of the record and asked for its page. On the two shops of the last test the list then held 35 of 40 causes; with a random record of the same size it held 37.
* **The faulty service raises no alarm.** The miss rate does not cover it, and it is an average over incidents, not a statement about one given list.
* The systems of the first two tests shaped the method, so their numbers are optimistic.
* All failures were injected on purpose, often into the same few services.
* **Two faults at once.** We laid the alarms of a second incident over the pages of the last test. Our first list, made without the scores of the rankers, then held the faulty service of the first incident in 78 percent of cases on average over the three systems (91 without the second fault; 63 on Sock Shop). The loudest-first rule held it in 97 percent (95 without).
* **Stronger fixed rules narrow the lead.** On the last test our first lists still need fewer lines than two stronger fixed rules: 62 percent as many as when every page is cut at the same number of services, loudest first, and 64 percent as many as with the fixed rule that did best on each system, a pick that only hindsight allows.
* **No agent with tools was tried.** The language models above were given an extract of a page and no tools.

## Checks made after the last test

These were planned before they ran ([`PLAN_UPG.md`](study/plans/PLAN_UPG.md), [`PLAN_REF2.md`](study/plans/PLAN_REF2.md)), use opened data and tune nothing. The three tests and their outcomes stay as they were. All programs lie under [`study/src/`](study/src); run them from `study/`.

| program | what it computes | what it needs |
|---|---|---|
| `checks_upg/upg.py check main ablate sens wait time` | simpler ways to set the cut, other conformity scores, lists without one group of facts, other pull, start and waiting time | `data/`; about half an hour on one processor core for the 19 systems there |
| `checks_upg/stored.py` | share of causes missed at five miss rates | `results/systems/` only |
| `checks_upg/timing.py` | processor seconds for a page | `data/`; times differ by machine |
| `checks_upg/upg_tables.py` | the tables `upg_*.csv` | what the three programs above wrote |
| `checks_ref2/r7.py` | order of time with incidents closed after 20 minutes, 4 hours and 1 day | `data/` |
| `checks_ref2/r8.py` | length of both lists together, all other kinds closed | `data/` |
| `checks_ref2/r1.py` | pages found without the beginning of the fault, false pages | files with every alarm, **not in this repository** |
| `checks_ref2/r10.py` | a second fault laid over the page | the same |
| `checks_ref2/ref2_tables.py` | the tables `ref2_*.csv` | the stored per-page files in [`results/checks_ref2/`](study/results/checks_ref2); runs as it is |
| `tables/compare_checks.py FOLDER` | sets what you have computed against the stored files | |

```bash
cd study
python3 src/checks_ref2/ref2_tables.py
python3 src/tables/compare_checks.py out/checks_ref2/tables
python3 src/checks_upg/upg.py check main ablate sens wait time
python3 src/checks_upg/stored.py
python3 src/checks_upg/upg_tables.py
python3 src/tables/compare_checks.py out/checks_upg/tables
```

**What cannot be run from public files.**

* AIOps 2026 names no licence, so its alarm files and scores are not here, and neither are the files with one row per page of `upg.py`, which hold its names. Without them, `upg_tables.py` leaves the last test out of the tables on other forms of the list, groups of facts, pull and waiting time and does not make the table by type of fault (miss rates and processor times still come from stored files), and `r7.py` and `r8.py` run without the network. You can make the files from the public recordings (`src/extraction/scores_too.py`, then `src/study/trim.py` and `trim_raw.py`) and name their folder, with `net26*.bin` and `raw.bin`, in `NOBET_NET26`.
* `r1.py` and `r10.py` read every alarm of a recording, and `data/` keeps only those around the page, for RCA100 and Sock Shop too. `src/extraction/scores_too.py` makes the full files from the public recordings; name their folder in `NOBET_ALL_ALARMS`.
* In [`upg_faults.csv`](study/results/paper/upg_faults.csv) the types of fault of AIOps 2026 are numbered, not named.

## Notebooks for Google Colab

[`Nobet_Quickstart.ipynb`](Nobet_Quickstart.ipynb) plays the public example in half a minute. [`Nobet_Benchmarks.ipynb`](Nobet_Benchmarks.ipynb) repeats our measurements: it makes alarms and scores of one shop again from the public recordings, makes the lists of several systems again, two of them from the last test, counts the answers of the two larger language models again, and compares each main number with the stored one, one line each, PASS or FAIL. A processor is enough for both, and no sign-in to any service is needed.

## Repeating the experiments

### Hardware

| part | machine | time |
|---|---|---|
| package, verification, tables, figures | any computer with two processors | minutes |
| lists of the opened systems from the stored alarms | the same | hours |
| all runs but the last test | Google Colab, high-memory runtime without a graphics processor: 8 virtual processors (AMD EPYC 7B12), 51 GB of memory, Python 3.13 | 9.0 hours together, most of it for reading public recordings |
| last test | two processors, one process | 207 minutes in four pieces |
| two larger language models | one NVIDIA A100 with 80 GB of memory | 28 minutes |

Nothing but the two larger language models needs a graphics processor.

### 1. Set-up and verification

```bash
git clone https://github.com/ilkimaydar/Nobet && cd Nobet
pip install ".[dev]"
# the statements behind the method on random and hostile pages
python verify_nobet_theory.py
# modules, stored lists, unit tests, recount of the printed numbers, tables, figures
python verify_nobet_harness.py
```

### 2. The runs

[`results_nobet/runs.md`](results_nobet/runs.md) is the table of the 35 runs with their commands and minutes, 9.0 hours together and 207 minutes for the last test. `python run_nobet_benchmarks.py --run NAME` starts one inside [`study/`](study), the complete archive of the experiments, if its program is contained.

### 3. Tables and figures from the stored results

```bash
python export_nobet_tables.py       # results_nobet/tables/tables.md
python plot_nobet_figures.py        # results_nobet/figures/*.pdf and *.png
```

## Results in this repository

* [`results_nobet/tables/`](results_nobet/tables): the numbers behind our tables and figures as CSV, `tables.json` (how each table is printed), `tables.md`.
* [`results_nobet/figures/`](results_nobet/figures): our figures.
* [`study/results/`](study/results): one result file per system with one row per page and method (not only means), `printed_numbers.csv`, which names the file behind each number of the text of the tests and their analyses, and `upg_numbers.csv` and `ref2_numbers.csv`, which do so for the checks made after the last test. The files on AIOps 2026 hold numbers in place of the names of machines, faults and incidents, because its source prints no licence. For the same reason [`study/results/agent_large/`](study/results/agent_large) has the answers of the two larger language models on its 110 pages in short form (the number of the part that was named, the length of the answer, right or wrong): a full answer quotes the alarms. The answers on RCA100 and Sock Shop are complete.
* [`study/data/`](study/data): alarms and ranker scores of the other systems, made from public recordings; [`study/data/alarm_files.csv`](study/data/alarm_files.csv) names source and licence of each file.

## Structure

* [`nobet/`](nobet): the package. `listing.py` (pages, incidents, the list), `selftest.py`, `data/` (the public example), `alarms.py` (from a signal to alarms), `facts.py` (18 facts of a line), `points.py` (weights), `reading.py` (the list and its expected length), `rivals.py` (fixed rules), `recordings.py`, `table.py`.
* [`study/`](study): programs, plans, tests, alarm files and results of the experiments; start with [`study/README.md`](study/README.md) and [`study/DATA_SOURCES.md`](study/DATA_SOURCES.md) (addresses, versions, checksums and licences of all public data).
* [`project.json`](project.json) with name, author, version and addresses; [`sync_metadata.py`](sync_metadata.py) writes them into all other files.
* [`verify_nobet_theory.py`](verify_nobet_theory.py), [`verify_nobet_harness.py`](verify_nobet_harness.py), [`run_nobet_benchmarks.py`](run_nobet_benchmarks.py), [`export_nobet_tables.py`](export_nobet_tables.py), [`plot_nobet_figures.py`](plot_nobet_figures.py), [`figures/`](figures), [`tests/`](tests) (the promise, the alarm rule and the fast form of the list against their definitions, on pages and signals that hypothesis draws, `python -m pytest tests`).

## Questions and faults

Open an issue at https://github.com/ilkimaydar/Nobet/issues with the command, its whole output and the versions of Python and numpy, or write to ilkim.aydar@udc.edu.

## Citation

<!-- project: citation -->
```bibtex
@software{aydar2026nobet,
  author = {Aydar, Ilkim},
  title = {Nobet: names the few services to inspect when an alarm goes off, with a miss rate that you choose (root cause analysis for microservices)},
  year = {2026},
  version = {0.1.0},
  url = {https://github.com/ilkimaydar/Nobet},
  note = {a manuscript that describes the method is in preparation}
}
```
<!-- end -->

## Licence

Programs: [MIT](LICENSE). Texts, plans, figures and results: [CC BY 4.0](LICENSE-TEXTS.md). The alarm files in [`study/data/`](study/data) and [`nobet/data/`](nobet/data) are made from the data of others and keep the licence of their source, which [`study/data/alarm_files.csv`](study/data/alarm_files.csv) names; those from AIOps 2025, OpenRCA and RCA100 may not be used commercially, and the one from RCA100 has to stay under the licence of its source. The same holds for the pages and answers in [`study/results/agent_large/rca100/`](study/results/agent_large/rca100). [`THIRD_PARTY.md`](THIRD_PARTY.md) has the list. Recordings are not contained; the programs fetch them from the addresses in [`study/DATA_SOURCES.md`](study/DATA_SOURCES.md) and stop if a file is missing or its checksum differs.

## How it was made

Claude (Anthropic), a generative artificial intelligence system, wrote and ran the programs under the direction of the authors, who take full responsibility for the content.
