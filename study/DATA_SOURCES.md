# Data sources of our experiments
No recordings lie in this archive. What it holds in `data/` are lists of alarms and scores of rankers that our programs made from them; `data/alarm_files.csv` gives size, SHA-256, source and licence of each file. Licences are quoted as they stand at the source, read on 23 and 24 December 2026.

| set | address and version | role | size read | licence as printed at the source | may it be passed on |
|---|---|---|---|---|---|
| RCAEval (RE1, RE2, RE3) | https://huggingface.co/datasets/phamquiluan/RCAEval, revision 8b6c06a7a15b; also https://zenodo.org/records/14590730 | development | 269 MB read (735 metric files and fault times) | MIT (Hugging Face page); CC BY 4.0 (Zenodo page) | yes, with the source named; our alarm file is included |
| OpenRCA 2.0, public copy ops-lite | https://huggingface.co/datasets/anon-ops/ops-lite | development (first test) | 2.87 GB | Apache-2.0 on the data card; CC BY-SA 4.0 in the data sheet of its authors' article | yes, with the source named and under the same terms; our alarm files are included, and for them the stricter terms hold (share alike) |
| INESC TEC / University of Porto, telemetry of injected faults | https://zenodo.org/records/22942816 | development (first test) | 7.8 GB, read in parts | CC BY 4.0 | yes, with the source named; our alarm files are included |
| AIOps Challenge 2025 | https://www.aiops.cn/gitlab/aiops-live-benchmark/agenticopseval; copy https://huggingface.co/datasets/PolarBear2026/AIOps2025, SHA-256 equal to the authors' list | second test | 9.7 GB | CC BY-NC 4.0 | for non-commercial use, with the source named; our alarm file is included |
| OpenRCA (Bank, Market 1, Market 2) | https://github.com/microsoft/OpenRCA; copy https://huggingface.co/datasets/cdreetz/OpenRCA, every file checked against the CRC-32 in the authors' archives (`src/extraction/openrca_official_crc.csv`) | second test | 29.4 GB read | code MIT; data CC BY-NC 4.0 (appendix of its authors' article) | for non-commercial use, with the source named; our alarm files are included |
| DejaVu, data set A (telecom) | https://zenodo.org/records/6955909, A1.zip and A2.zip, MD5 of the page checked | second test | 0.07 GB | CC BY 4.0 | yes, with the source named; our alarm file is included |
| AIOps 2026 | https://github.com/RyanQT7/AIOps-2026-Benchmark | last test | 16.2 GB | none printed (no licence file, nothing in the README; read on 24 December 2026) | **no**: used and cited; no data of it and no alarm file made from it is passed on, only counts, and the answers of language models in short form without their wording |
| RCA100 | https://www.aiops.cn/gitlab/aiops-live-benchmark/agenticopseval | last test | 3.4 GB | CC BY-NC-SA 4.0 | for non-commercial use under the same licence, with the source named; our alarm file is included |
| Sock Shop of the MetricSifter paper | https://github.com/ai4sre/metricsifter | last test | 13 MB | BSD-3-Clause | yes, with the copyright note; our alarm file is included, the note stands in `data/licences/` |

**Checksums.** `src/extraction/loaders.py` and `run.py` hold the SHA-256, MD5 or CRC-32 of every file that is fetched and stop if one differs. `rcaeval.py` prints one SHA-256 over the names, sizes and SHA-256 of all files that it has read.

**Incidents that were opened to write the programs** (seven of the second test, 32 of the last one) are left out of every test; `src/extraction/` names them.

**Published rankers.** BARO, N-Sigma and CIE are written again after their papers in `src/extraction/rawscores.py`, because they have to work at the second of the page, when nobody knows when the fault began. The originals: https://github.com/phamquiluan/RCAEval (version 1.12.3 holds BARO and N-Sigma). None of their code is copied.
LambdaMART is the one of LightGBM 4.6.0 (MIT), used as a library.
