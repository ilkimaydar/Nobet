# Prompts, answers and scores of the agent test
`prompts.jsonl.gz`: 255 prompts (85 pages, three extracts each), made by `src/agent/make_prompts.py`. `truth.csv`: the faulty service of each page and what each extract holds. `result.json`: the answers of the model, 69 pages in 26 minutes. `scored.csv`: written by `src/agent/score.py`.

The prompts hold alarm lines made from public recordings. The licence of the source counts for them:

| pages of | licence |
|---|---|
| RCAEval (`re1`, `re2`, `re3`) | MIT (Hugging Face), CC BY 4.0 (Zenodo) |
| OpenRCA 2.0 (`ops`) | Apache-2.0 on the data card; CC BY-SA 4.0 in the data sheet of its authors' article |
| INESC TEC (`inesc`) | CC BY 4.0 |
| AIOps Challenge 2025 (`a25`), OpenRCA (`bank`, `market1`, `market2`) | CC BY-NC 4.0 |
| DejaVu A (`isp`) | CC BY 4.0 |
