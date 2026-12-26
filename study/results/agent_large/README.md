# The test with two larger language models: pages, answers, verdicts
Two models read five extracts of the same page, once each, and name the faulty part: phi-4 (14 billion parameters) and Qwen3-30B-A3B in its maker's 4-bit form. The 150 pages are the first ones of every kind of incident in the last test. Plan with all limits, fixed before the first answer: `plans/PLAN_AGENT_LARGE.md`. Programs: `src/agent_large/`.

| file | content |
|---|---|
| `answers.csv` | all 1,350 answers in short form: model, real or neutral names, page, extract, number of the part that was named, tokens written, limit of length met (1) or not (0), right (1) or wrong (0) |
| `pages.csv` | per page and extract: number of lines, does it hold the cause, characters; is the first line of our order, or the loudest line, the cause |
| `rca100/`, `sock_shop/` | the 40 pages of these two systems with their alarm lines (`pages.json`), and every answer to them (`*.jsonl`). Of the reasoning before an answer the run kept the last 600 characters, and the whole of it for the two lists of the main comparison (`left_out` counts what is missing) |
| `result.json` in both | steps and times of the run |
| `verdicts.json`, `tests.csv`, `table.csv` | written by `src/agent_large/score.py` from all 150 pages |

**Why the short form.** The answers quote the alarms that they are about, and the source of AIOps 2026 (110 of the 150 pages) prints no licence. So we give for these pages which part a model named, as its number in a random order drawn for each page, how long the answer was, and whether it was right, but no alarm, no prompt and no wording.

`part-07` is the seventh name in the list of the page's prompt; with neutral names the prompt itself calls it so. In `rca100/pages.json` and `sock_shop/pages.json` that list is `names`.

## Count it again
```
python3 src/tables/recount_agent_large.py                                    # every number of the three tables from answers.csv and pages.csv, seconds
DC50_PAGES=results/agent_large/rca100/pages.json python3 src/agent_large/score.py results/agent_large/rca100 out_rca100      # the program of the plan on the full answers of one system
python3 src/agent_large/pages.py last pages_again.json                       # the 40 pages once more from the alarm files, seconds
```
## Ask the models again
`src/agent_large/job/agent_gpu.py` needs one NVIDIA A100 with 80 GB of memory, half an hour and 46 GB of model files, which it fetches by itself. Its folder holds the four programs of `job/`, `prompts.py`, `job/frozen.txt` (the packages of its environment, vLLM 0.35.0 among them), a file `PLAN.md`, whose checksum is its only argument, and two files of pages without the fields `cause`, `kind`, `speaks` and `page`: `pages_main.json`, the pages of the test in the order of `numpy.random.default_rng(50).permutation`, and `pages_check.json`, two pages of systems that were already open. For the pages of AIOps 2026 its alarm files have to be made first (`src/extraction/scores_too.py`), and `pages.py` reads them if the variables `NET26_ALARMS` and `NET26_SCORES` name them. A second run gives slightly different answers, since batches on a graphics processor are not repeatable to the last bit.

## Licences
`rca100/`: made from RCA100, CC BY-NC-SA 4.0, and these files stand under it, too. `sock_shop/`: made from the recordings of MetricSifter, BSD-3-Clause, notice in `data/licences/`. `answers.csv`, `pages.csv` and the verdicts: our results, CC BY 4.0. Qwen3-30B-A3B has the licence Apache-2.0, phi-4 the MIT licence.
