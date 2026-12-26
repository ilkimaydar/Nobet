# Data and ideas of others in this repository
| part | source | licence |
|---|---|---|
| `nobet/data/online_boutique.csv`, `study/data/alarms/rcaeval.bin` | alarms made from RCAEval (Pham and others), huggingface.co/datasets/phamquiluan/RCAEval and zenodo.org/records/14590730 | MIT (Hugging Face page), CC BY 4.0 (Zenodo page) |
| `study/data/alarms/openrca2_inesc_*.bin` | OpenRCA 2.0 (ops-lite); telemetry of INESC TEC, zenodo.org/records/22942816 | CC BY-SA 4.0 in the data sheet of its authors' article, Apache-2.0 on the data card: the stricter one holds here; CC BY 4.0 for the second source |
| `study/data/alarms/a25.bin` | AIOps Challenge 2025 | CC BY-NC 4.0 |
| `study/data/alarms/bank.bin`, `market1.bin`, `market2.bin` | OpenRCA, github.com/microsoft/OpenRCA | CC BY-NC 4.0 |
| `study/data/alarms/isp.bin` | DejaVu, data set A, zenodo.org/records/6955909 | CC BY 4.0 |
| `study/data/alarms/rca100.bin` | RCA100, www.aiops.cn/gitlab/aiops-live-benchmark | CC BY-NC-SA 4.0, and this file stands under it, too |
| `study/data/alarms/sock23.bin` | Sock Shop recordings of MetricSifter, github.com/ai4sre/metricsifter | BSD-3-Clause, Copyright (c) 2023, SAKURA internet Inc.; text in `study/data/licences/MetricSifter_BSD-3-Clause.txt` |
| `study/results/agent_large/rca100/` | pages of RCA100 and the answers of two language models to them, which quote its alarms | CC BY-NC-SA 4.0, and these files stand under it, too |
| `study/results/agent_large/sock_shop/` | the same for the Sock Shop recordings of MetricSifter | BSD-3-Clause, notice as above |
| `study/data/scores/*.bin` | scores computed from the same recordings | as the recordings |
| `study/src/extraction/rawscores.py` | BARO, N-Sigma and CIE written again after their papers; no code copied | our program, MIT |

AIOps 2026: its repository prints no licence. None of its data is contained, no alarm file and no scores; in our result files numbers stand in place of the names of its machines, faults and incidents and of its clock times. The answers of the two language models on its pages are given without their wording, because they quote the alarms.

The models themselves are not contained: Qwen3-30B-A3B (Apache-2.0) and phi-4 (MIT); `study/src/agent_large/job/agent_gpu.py` names their addresses and versions.
