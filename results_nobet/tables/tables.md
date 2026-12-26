# Our tables
Written by `export_nobet_tables.py` from the files in this folder.

**three tests, the hypothesis of each fixed before its recordings were opened** (`table_tests.csv`)

| Test | Primary hypothesis | Ours / rule | Holds |
|---|---|---|---|
| First | at most 0.80 of the lines of the best rule in hindsight | 0.90 [0.84, 0.96] | no |
| Second | fewer lines than loudest first with nine closed kinds, | 1.22 [1.20, 1.25] | no |
| – | and at most 0.75 of its lines with all others closed | 0.88 [0.85, 0.91] | no |
| Last | fewer lines than loudest first with all other kinds closed | 0.48 [0.43, 0.52] | yes |

**lines per page at a miss rate of 0.10 on the last test, and our lines divided by those of every other method (below 1: ours is shorter)** (`opened_main.csv`)

| Method | Last test: AIOps 2026 | Last test: RCA100 | Last test: Sock Shop | Last test: Ours / theirs | Last test: Of 3 | Second test, now seen: Ours / theirs | Second test, now seen: Of 5 | Development: Ours / theirs | Development: Of 12 |
|---|---|---|---|---|---|---|---|---|---|
| Our list | **20.8** | 13.2 | 1.8 | 1.00 | – | 1.00 | – | **1.00** | – |
| A divided record | 29.5 | 11.4 | 2.8 | 0.81 [0.74, 0.89] | 2 | 0.97 [0.91, 1.03] | 3 | 0.89 [0.86, 0.93] | 9 |
| Without the scores of the rankers | 26.1 | 13.6 | 1.8 | 0.92 [0.87, 0.96] | 2 | 0.82 [0.76, 0.88] | 4 | 0.91 [0.86, 0.96] | 6 |
| Nothing learned | 37.2 | 10.6 | 7.3 | 0.55 [0.49, 0.64] | 2 | 0.70 [0.62, 0.77] | 5 | 0.64 [0.60, 0.69] | 11 |
| Learned elsewhere | 52.5 | **10.2** | 3.7 | 0.63 [0.56, 0.70] | 2 | 0.86 [0.78, 0.94] | 4 | 0.64 [0.60, 0.70] | 9 |
| Logistic regression† | 22.8 | 12.4 | **1.7** | **1.02 [0.94, 1.11]** | 1 | **1.04 [0.94, 1.13]** | 2 | 0.92 [0.86, 0.99] | 6 |
| Loudest-first rule | 43.3 | 13.6 | 5.8 | 0.52 [0.44, 0.62] | 3 | 0.60 [0.52, 0.67] | 5 | 0.36 [0.33, 0.39] | 12 |
| Best rule in hindsight | 41.1 | 12.7 | 3.6 | 0.64 [0.56, 0.72] | 2 | 0.69 [0.60, 0.77] | 4 | 0.44 [0.41, 0.47] | 11 |
| Alerting service first | 43.4 | 13.7 | 6.3 | 0.51 [0.44, 0.59] | 3 | 0.60 [0.52, 0.67] | 5 | 0.33 [0.31, 0.35] | 12 |
| BARO | 52.6 | 12.1 | 6.3 | 0.50 [0.43, 0.57] | 2 | 0.72 [0.64, 0.80] | 3 | 0.22 [0.21, 0.24] | 9/9 |
| N-Sigma | 59.0 | 13.3 | 4.9 | 0.51 [0.44, 0.57] | 3 | 0.67 [0.59, 0.76] | 5 | 0.23 [0.21, 0.25] | 9/9 |
| CIE | 53.7 | 13.9 | 5.1 | 0.50 [0.44, 0.57] | 3 | 0.69 [0.60, 0.77] | 5 | 0.24 [0.22, 0.27] | 9/9 |
| Fusion of the three | 53.4 | 12.0 | 5.9 | 0.51 [0.45, 0.56] | 2 | 0.75 [0.65, 0.83] | 4 | 0.28 [0.26, 0.30] | 9/9 |
| Best ranker in hindsight | 47.6 | 12.0 | 4.9 | 0.56 [0.49, 0.63] | 2 | 0.85 [0.73, 0.94] | 3 | 0.41 [0.38, 0.44] | 12 |

**the facts about a service that make its score: scale, first weight, and learned weights** (`table_facts.csv`)

| No. | Fact | How it is measured | Scale | Start | Example | Elsewhere |
|---|---|---|---|---|---|---|
| 1 | Processor | strength of the largest alarm | 0.99 | 1 | 0.77 | 0.30 |
| 2 | Memory | strength of the largest alarm | 0.39 | 1 | 1.38 | 0.76 |
| 3 | Disk | strength of the largest alarm | 0.69 | 1 | 1.40 | 0.32 |
| 4 | Sockets | strength of the largest alarm | 1.42 | 1 | 1.30 | 0.14 |
| 5 | Response time | strength of the largest alarm | 1.39 | 1 | 1.20 | 0.22 |
| 6 | Errors | strength of the largest alarm | 0.79 | 1 | 0.55 | 0.21 |
| 7 | Rising load | strength of the largest alarm | 0.89 | 0 | -0.13 | -0.10 |
| 8 | Falling load | strength of the largest alarm | 0.49 | 1 | 0.59 | 0.20 |
| 9 | Stopped | strength of the largest alarm | 0.61 | 1 | 1.00 | 0.30 |
| 10 | Nearest alarm | e^{-g/60}, g seconds from the page | 0.34 | 0 | 1.77 | 1.23 |
| 11 | Strongest alarm, short | e^{-h/60}, h seconds from the page | 0.36 | 0 | 0.70 | 0.76 |
| 12 | Strongest alarm, long | e^{-h/240} | 0.29 | 0 | -0.12 | -0.06 |
| 13 | Age of the first alarm | seconds before the page / 100 | 1.77 | 0 | 0.12 | -0.10 |
| 14 | First alarm is old | 1 if more than 120 s before the page | 0.38 | 0 | -0.32 | -0.02 |
| 15 | Order of the first alarm | 1/r, r place among all services | 0.21 | 0 | -0.48 | -0.22 |
| 16 | Raised the page | 1 or 0 | 0.20 | 0 | -1.50 | -2.40 |
| 17 | Signals with an alarm | number | 1.08 | 0 | -0.01 | 0.28 |
| 18 | Number of alarms | ln(1 + number) | 0.56 | 0 | -0.29 | -0.20 |
| 19 | BARO | ln(1 + score), quiet phase ends 60 s before the page | 2.49 | 0 | 0.03 | 0.01 |
| 20 | N-Sigma | ln(1 + score), quiet phase ends 60 s before the page | 1.87 | 0 | -0.10 | -0.05 |
| 21 | CIE | ln(1 + score), quiet phase ends 60 s before the page | 2.05 | 0 | -0.06 | 0.10 |
| 22 | BARO | ln(1 + score), quiet phase ends 120 s before the page | 2.63 | 0 | 0.00 | -0.05 |
| 23 | N-Sigma | ln(1 + score), quiet phase ends 120 s before the page | 1.86 | 0 | 0.04 | 0.40 |
| 24 | CIE | ln(1 + score), quiet phase ends 120 s before the page | 2.10 | 0 | 0.03 | -0.07 |
| 25 | BARO | ln(1 + score), quiet phase ends 300 s before the page | 2.81 | 0 | 0.02 | -0.06 |
| 26 | N-Sigma | ln(1 + score), quiet phase ends 300 s before the page | 2.06 | 0 | 0.14 | 0.18 |
| 27 | CIE | ln(1 + score), quiet phase ends 300 s before the page | 2.35 | 0 | 0.01 | -0.02 |

**the systems, their incidents and their kinds of incident** (`table_data.csv`)

| System | Incidents | Pages | Kinds | No alarm (%) | Services | At fault |
|---|---|---|---|---|---|---|
| Online Boutique, RE1 | 125 | 86 | 24 | 0 | 10 | 5 |
| Sock Shop, RE1 | 125 | 69 | 18 | 0 | 10 | 5 |
| Train Ticket, RE1 | 125 | 87 | 21 | 0 | 50 | 5 |
| Online Boutique, RE2 | 90 | 59 | 25 | 0 | 11 | 5 |
| Sock Shop, RE2 | 90 | 46 | 22 | 0 | 14 | 5 |
| Train Ticket, RE2 | 90 | 61 | 27 | 0 | 65 | 5 |
| Online Boutique, RE3 | 30 | 26 | 10 | 0 | 11 | 4 |
| Online Boutique, INESC | 400 | 270 | 33 | 5 | 10 | 5 |
| Sock Shop, INESC | 354 | 96 | 24 | 8 | 6 | 5 |
| Hotel Reservation | 136 | 133 | 15 | 8 | 16 | 9 |
| OpenTelemetry shop | 32 | 26 | 13 | 8 | 19 | 8 |
| Train Ticket, OpenRCA | 269 | 228 | 126 | 10 | 45 | 25 |
| AIOps 2025 | 355 | 238 | 82 | 16 | 22 | 20 |
| Bank | 120 | 70 | 36 | 7 | 18 | 13 |
| Telecom | 132 | 119 | 36 | 13 | 16 | 15 |
| Market 1 | 36 | 15 | 13 | 0 | 17 | 11 |
| Market 2 | 46 | 20 | 17 | 0 | 16 | 8 |
| AIOps 2026 | 574 | 237 | 110 | 3 | 72 | 55 |
| RCA100 | 67 | 64 | 25 | 23 | 18 | 9 |
| Sock Shop, 2023 | 79 | 68 | 15 | 0 | 14 | 8 |

**first test: what we expected, and what came** (`table_first_plan.csv`)

| No. | Statement | Limit fixed in advance | Result | Holds |
|---|---|---|---|---|
| 1 | The faulty service is caught in the order of time | at least 0.87, lower end at least 0.84 | 0.891 [0.858, 0.919] | yes |
| 2 | Lines divided by those of the best rule in hindsight | at most 0.80, upper end below 1 | 0.90 [0.84, 0.96] | no |
| 2b | The same in every single system | at most 1.05 | 1.68 | no |
| 3 | The same for the two new applications | at most 0.85 | 1.37 [1.21, 1.57] | no |
| 4a | Look-back window divided by our lines | at least 2, lower end above 1 | 1.63 [1.52, 1.75] | no |
| 4b | Window per signal and severity divided by our lines | at least 1.5, lower end above 1 | 1.38 [1.28, 1.47] | no |
| 5 | Lines with six facts on age divided by lines without | between 0.9 and 1.1 | 0.87 [0.84, 0.90] | no |
| 6 | Our lines divided by those of weights learned at home | at most 1.5 | 1.42 [1.33, 1.52] | yes |
| 7 | Caught when the type of fault is new | at least 0.80 | 0.950 [0.932, 0.966] | yes |
| 8 | Two incidents at once: the share, and looking again | below 0.80, and 0.85 or more with up to 2.5 times the lines | 0.78, and 0.87 with 1.08 times | yes |
| 9 | Lines with all weights one divided by ours | at least 1.05, lower end above 1 | 1.06 [0.99, 1.14] | no |
| 10 | Lines with the seven strengths alone divided by ours | between 0.9 and 1.1 | 1.03 [1.01, 1.06] | yes |

**first test: lines per page of every method, for kinds of incident that were new, at a miss rate of 0.10** (`table_first_methods.csv`)

| Method | Hotel | OTel | Ticket | Boutique | Socks | Ratio |
|---|---|---|---|---|---|---|
| Weights learned at home, ten folds | 14.0 | 17.5 | **5.0** | **3.7** | **1.0** | 0.63 |
| The same with six facts on age | 11.1 | 9.5 | 12.0 | 3.9 | 2.7 | 0.78 |
| Weights learned elsewhere (first plan) | 12.8 | 12.5 | 16.2 | 4.7 | 2.2 | 0.90 |
| All weights one, no load | 12.3 | 12.2 | 23.0 | 4.5 | 1.9 | 0.91 |
| Weights learned elsewhere, seven strengths | 13.5 | 13.2 | 16.5 | 4.8 | 2.3 | 0.93 |
| Weights learned elsewhere, look again | 8.6 | **8.1** | 17.3 | 7.1 | 4.0 | 0.94 |
| All weights one | 12.7 | 15.0 | 25.0 | 4.4 | 1.8 | 0.95 |
| Weights learned elsewhere, no share | 9.3 | 9.0 | 22.0 | 6.4 | 3.6 | 0.99 |
| Loudest-first rule | **7.6** | 12.2 | 31.0 | 7.2 | 4.8 | 1.17 |
| Loudest first, deviations capped at 100 | **7.6** | 12.2 | 31.0 | 7.2 | 4.8 | 1.17 |
| Most severe first | 9.2 | 12.4 | 30.9 | 7.3 | 4.8 | 1.22 |
| Severity times recency, half-life 300 s | 8.8 | 11.4 | 30.6 | 7.3 | 5.6 | 1.22 |
| Window per signal and severity | 8.8 | 11.9 | 29.8 | 8.1 | 5.2 | 1.24 |
| Look-back among severity 1 or more | 10.8 | 11.5 | 29.1 | 7.8 | 4.8 | 1.24 |
| First services, loudest first | 12.7 | 13.6 | 34.1 | 4.9 | 4.8 | 1.24 |
| First services by number of alarms | 13.0 | 14.2 | 31.0 | 6.3 | 3.9 | 1.25 |
| Severity times recency, half-life 120 s | 9.6 | 11.6 | 29.3 | 7.5 | 6.0 | 1.26 |
| Look-back among severity 2 or more | 11.2 | 11.2 | 28.7 | 7.5 | 6.2 | 1.29 |
| Severity times recency, half-life 60 s | 12.1 | 11.4 | 28.7 | 7.6 | 6.1 | 1.32 |
| Window per signal | 11.9 | 13.4 | 29.3 | 8.3 | 5.5 | 1.36 |
| First services by earliest severe alarm | 11.9 | 17.0 | 37.1 | 6.6 | 4.6 | 1.38 |
| Severity times recency, half-life 30 s | 13.5 | 13.5 | 29.4 | 7.8 | 6.1 | 1.41 |
| Severity times recency, half-life 15 s | 13.9 | 14.4 | 29.5 | 7.8 | 6.1 | 1.43 |
| Window around the page | 14.4 | 14.7 | 30.0 | 7.9 | 6.1 | 1.46 |
| Look-back window | 14.4 | 14.7 | 30.3 | 7.9 | 6.1 | 1.46 |
| Look-back among severity 3 or more | 11.8 | 15.9 | 36.2 | 7.8 | 6.2 | 1.48 |
| Everything in ten minutes | 16.1 | 18.6 | 45.3 | 9.6 | 6.4 | 1.78 |

**second test: what we expected, and what came** (`table_second_plan.csv`)

| No. | Statement | Limit fixed in advance | Result | Holds |
|---|---|---|---|---|
| a | Lines divided by those of the loudest-first rule, nine closed kinds | below 1, upper end below 1 | 1.22 [1.20, 1.25] | no |
| b | The same with all other kinds closed | at most 0.75, upper end below 0.90 | 0.88 [0.85, 0.91] | no |
| 1 | First incidents of new kinds caught in the order of time | not below 0.90 by an exact test | 67 of 73 | yes |
| 2 | All incidents caught in the order of time, both lists | upper end at least 0.90 | 0.93 [0.89, 0.97] | yes |
| 3 | Lines divided by those of the start without learning | at most 0.90 with twenty and with all kinds | 1.17 and 0.97 | no |
| 4 | Lines divided by those of weights learned elsewhere | at most 0.90 | 0.95 [0.92, 0.98] | no |
| 5 | Lines of the best rival that learns from the same incidents, divided by ours | at least 0.90 | 0.898 [0.869, 0.927] | no |
| 6 | Lines divided by those of the best rule in hindsight | below 1 | 0.96 [0.92, 1.00] | yes |
| 7 | Statement (b), geometric mean of the four other systems | at most 0.85, and below 1 in three | 0.89, and in 3 | no |
| 8 | Lines and part caught if the service has no closed incident | at most 1.15 times, at least 0.85 | 1.03 times, 0.87 | yes |
| 9 | Part caught, rare against frequent kinds | less than 0.10 apart | 0.89 and 0.97 | yes |
| 10 | Hidden causes tell long lists from short ones | in 0.85 of the cases | 0.87 | yes |
| 11 | The number of closed kinds tells when lists get short | in 0.80 of the cases | 0.92 | yes |

**last test: what we expected, and what came** (`table_last_plan.csv`)

| No. | Statement | Limit fixed in advance | Result | Holds |
|---|---|---|---|---|
| P | Lines divided by those of the loudest-first rule, AIOps 2026, all other kinds closed | upper end below 1 | 0.48 [0.43, 0.52] | yes |
| 1 | First incidents of new kinds caught in the order of time, first list | not below 0.90 by an exact test | 113 of 123 | yes |
| 2 | All incidents caught in the order of time: second list; both lists | not below 0.90 by an exact test; at least 0.90 | 274 and 285 of 301 | yes |
| 3 | Statement P over the three systems | at most 0.85, and below 1 in two | 0.52 [0.44, 0.62] | yes |
| 4 | Lines divided by those of the start without learning | below 1, upper end below 1 | 0.55 [0.49, 0.64] | yes |
| 5 | Lines divided by those of weights learned elsewhere | below 1, upper end below 1 | 0.63 [0.56, 0.70] | yes |
| 6 | Lines divided by those of the fusion of the rankers | at most 0.90, upper end below 1 | 0.51 [0.45, 0.56] | yes |
| 7 | Lines divided by those without the scores of the rankers | below 1 | 0.92 [0.87, 0.96] | yes |
| 8 | Statement P with nine closed kinds | below 1, upper end below 1 | 0.90 [0.86, 0.95] | yes |
| (8) | The same, with the interval over the random draws | upper end below 1 | 0.90 [0.70, 1.10] | no |
| 9 | Lines that came divided by the forecast, twenty and more closed kinds, AIOps 2026 | mean 0.90 to 1.10; nine in ten draws 0.70 to 1.45 | 0.83; 0.59 to 1.12 | no |
| 10 | Lines and part caught if the service has no closed incident, AIOps 2026 | at most 1.15 times, at least 0.85 | 1.01 times, 0.91 | yes |
| 11 | Lines divided by those of alerting service first, AIOps 2026 | below 1 | 0.48 [0.43, 0.52] | yes |
| 12 | Lines of a rival that learns from the same incidents, divided by ours | at least 0.95 | 0.98 [0.90, 1.07] | yes |
| 13 | Lines divided by those of the best rule in hindsight | below 1 | 0.64 | yes |

**what a language model is given for one page, with our list in it** (`case_prompt.csv`)

| Part | Words |
|---|---|
| Task | You are the on-call engineer of a train ticket service. It is made of these parts: (all services, in a random order). |
|  | At 12:00:00 you were paged, because users see slow or failing requests at ts-ui-dashboard. |
|  | Exactly one part is broken and causes this. Parts that depend on it can raise alarms too. |
| Alarms | Alarms (by how many standard deviations each signal is off its normal value): |
|  | ts-route-service, since 11:50:19: request rate 5 up, processor use 57, response time 192, open sockets 4 |
|  | ts-travel-service, since 11:50:28: response time 36, processor use 5, request rate 4 up, open sockets 5, error rate over 1000 |
|  | ts-order-service, since 11:53:14: response time 136, processor use 18 |
|  | ts-security-service, since 11:54:05: response time 48, open sockets 4, processor use 16 |
| Question | Which part is broken? Answer with the exact name of one part from the list above and nothing else. |

**a small language model names the cause: right answers with three extracts of the same alarms** (`table_agent.csv`)

| Extract | Services | Holds cause (%) | Right (%) |
|---|---|---|---|
| Everything near the page | 22.5 | 100 | 9 |
| Our list | 4.7 | 90 | 41 |
| As many services, loudest first | 4.7 | 52 | 17 |

**phi-4 and Qwen3-30B-A3B name the cause: five extracts of 150 pages of the last test; the two last rows need no model** (`table_agent2.csv`)

| Extract | Lines | Text | Holds cause | phi-4, 150 pages: Right | phi-4, 150 pages: First line | phi-4, 150 pages: Not shown | phi-4, 150 pages: Ended | Qwen3, 56 pages: Right | Qwen3, 56 pages: First line | Qwen3, 56 pages: Not shown | Qwen3, 56 pages: Ended |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Everything near the page | 57.0 | 100 | 100 | 15 [10, 21] | 6 | 1 | 19 | 25 [16, 36] | 5 | 0 | 32 |
| The rule's list | 34.6 | 65 | 91 | 17 [11, 23] | 11 | 11 | 11 | 18 [9, 29] | 15 | 15 | 28 |
| Our list | 17.6 | 34 | 91 | 21 [15, 28] | 19 | 29 | 11 | 23 [14, 32] | 23 | 7 | 18 |
| Our order without the cut | 57.0 | 100 | 100 | 20 [15, 26] | 19 | 0 | 14 | 30 [20, 41] | 23 | 0 | 21 |
| As many of the loudest | 17.6 | 35 | 66 | 19 [13, 24] | 13 | 26 | 19 | 12 [5, 21] | 17 | 10 | 34 |
| First line of our order alone | 1.0 | – | 42 | 42 [35, 50] | – | – | – | 32 [21, 45] | – | – | – |
| Loudest line alone | 1.0 | – | 14 | 14 [9, 19] | – | – | – | 14 [5, 23] | – | – | – |

**what we had fixed before the two larger models answered, and what came (difference in points; better, worse: pages on which only one of the two sides was right)** (`table_agent2_tests.csv`)

| No. | Compared | Model | Limit | Pages | Difference | Only ours | Only other | Verdict |
|---|---|---|---|---|---|---|---|---|
| 1 | Our list against the rule's list | Qwen3 | above −5 | 56 | +5.4 [-3.6, +14.3] | 5 | 2 | no verdict |
| 2 | Our list against everything near the page | Qwen3 | above −5 | 56 | -1.8 [-8.9, +5.4] | 2 | 3 | no verdict |
| 3 | Our list against our order without the cut | Qwen3 | above −10 | 56 | -7.1 [-17.9, +3.6] | 3 | 7 | no verdict |
| 4 | Our list against as many of the loudest | Qwen3 | above 0, difference at least 10 | 56 | +10.7 [+3.6, +17.9] | 6 | 0 | no verdict |
| 5 | Our list, read by the model, against its first line alone | Qwen3 | above −5 | 56 | -8.9 [-23.2, +5.4] | 6 | 11 | no verdict |
| 6 | As statement 1, smaller model | phi-4 | above −5 | 150 | +4.7 [-2.0, +11.3] | 17 | 10 | holds |
| 7 | As statement 1, with neutral names | Qwen3 | above −5 | 0 | – | – | – | not run |

**the two larger models system by system, right answers in percent (E: everything, R: list of the loudest-first rule, L: our list, O: our order without a cut, F: as many of the loudest)** (`table_agent2_systems.csv`)

| Model | System | Pages | Everything near the page | The rule's list | Our list | Our order without the cut | As many of the loudest | First line of our order, no model |
|---|---|---|---|---|---|---|---|---|
| phi-4 | AIOps 2026 | 110 | 10 | 10 | 15 | 12 | 11 | 36 |
|  | RCA100 | 25 | 20 | 24 | 28 | 24 | 20 | 48 |
|  | Sock Shop | 15 | 47 | 53 | 60 | 73 | 73 | 73 |
| Qwen3 | AIOps 2026 | 42 | 14 | 12 | 12 | 19 | 7 | 24 |
|  | RCA100 | 10 | 40 | 30 | 40 | 60 | 20 | 60 |
|  | Sock Shop | 4 | 100 | 50 | 100 | 75 | 50 | 50 |

**lines per page system by system, our list beside the other methods** (`table_all_systems.csv`)

| System | Page | Our list | No rankers | Elsewhere | Nothing learned | Loudest | Best rule | Alerting | BARO | N-Sigma | CIE | Fusion | Best ranker |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| AIOps 2026 | 71.7 | 20.8 | 26.1 | 52.5 | 37.2 | 43.3 | 41.1 | 43.4 | 52.6 | 59.0 | 53.7 | 53.4 | 47.6 |
| RCA100 | 18.6 | 13.2 | 13.6 | 10.2 | 10.6 | 13.6 | 12.7 | 13.7 | 12.1 | 13.3 | 13.9 | 12.0 | 12.0 |
| Sock Shop, 2023 | 13.8 | 1.8 | 1.8 | 3.7 | 7.3 | 5.8 | 3.6 | 6.3 | 6.3 | 4.9 | 5.1 | 5.9 | 4.9 |
| AIOps 2025 | 21.9 | 9.2 | 10.0 | 10.1 | 9.6 | 11.8 | 10.8 | 11.9 | 16.3 | 15.6 | 12.6 | 14.2 | 11.4 |
| Bank | 17.6 | 5.1 | 7.9 | 8.3 | 10.3 | 11.4 | 10.2 | 11.6 | 12.5 | 10.1 | 9.6 | 11.0 | 9.6 |
| Telecom | 16.2 | 14.2 | 13.1 | 15.1 | 15.0 | 14.7 | 12.8 | 14.8 | 14.1 | 14.9 | 14.6 | 15.2 | 13.5 |
| Market 1 | 16.8 | 6.1 | 7.2 | 5.8 | 9.2 | 15.5 | 12.6 | 15.5 | 9.2 | 12.5 | 13.3 | 8.2 | 8.2 |
| Market 2 | 16.2 | 7.0 | 10.1 | 8.2 | 12.8 | 12.1 | 10.2 | 12.2 | 5.5 | 7.1 | 7.8 | 6.2 | 5.5 |
| Online Boutique, RE1 | 10.1 | 1.0 | 1.0 | 2.8 | 2.0 | 2.3 | 2.1 | 3.0 | 4.4 | 5.6 | 5.2 | 4.2 | 4.2 |
| Sock Shop, RE1 | 10.3 | 1.1 | 1.3 | 1.9 | 1.3 | 2.0 | 2.0 | 2.7 | 2.6 | 6.8 | 5.9 | 3.8 | 2.4 |
| Train Ticket, RE1 | 50.6 | 1.9 | 2.3 | 3.4 | 3.0 | 15.8 | 10.8 | 16.3 | 8.3 | 7.6 | 9.5 | 3.9 | 3.0 |
| Online Boutique, RE2 | 10.8 | 1.3 | 1.3 | 1.6 | 1.9 | 2.7 | 2.7 | 3.3 | 4.3 | 3.4 | 3.3 | 3.1 | 3.0 |
| Sock Shop, RE2 | 13.7 | 1.3 | 1.2 | 1.1 | 2.3 | 4.3 | 3.6 | 4.7 | 6.5 | 6.5 | 5.4 | 4.3 | 3.9 |
| Train Ticket, RE2 | 65.3 | 3.5 | 2.8 | 6.2 | 2.3 | 6.8 | 4.2 | 7.4 | 18.3 | 41.1 | 32.0 | 30.2 | 13.9 |
| Online Boutique, RE3 | 10.7 | 1.1 | 1.2 | 0.9 | 1.2 | 3.6 | 2.9 | 3.7 | 9.7 | 1.3 | 1.2 | 3.0 | 1.2 |
| Online Boutique, INESC | 9.5 | 2.5 | 3.8 | 2.9 | 5.2 | 7.1 | 4.7 | 7.1 | 8.5 | 8.6 | 8.6 | 6.8 | 5.1 |
| Sock Shop, INESC | 6.3 | 1.0 | 1.0 | 2.6 | 1.9 | 4.5 | 3.8 | 4.5 | 6.3 | 6.3 | 6.3 | 6.3 | 4.6 |
| Hotel Reservation | 16.1 | 6.3 | 10.9 | 7.2 | 7.3 | 7.3 | 7.2 | 7.4 | – | – | – | – | 9.7 |
| OpenTelemetry shop | 18.6 | 11.2 | 9.5 | 10.2 | 12.4 | 13.0 | 10.9 | 13.0 | – | – | – | – | 14.5 |
| Train Ticket, OpenRCA 2.0 | 45.6 | 3.9 | 4.4 | 19.7 | 22.2 | 31.9 | 26.1 | 31.9 | – | – | – | – | 20.8 |

**first and second list together against the loudest-first rule, incidents in the order of time** (`table_read.csv`)

| System | Pages | Lines per page: Page | Lines per page: First list | Lines per page: Both lists | Lines per page: Rule | Lines per page: Rule, 0.15 | Ours / rule | Causes missed: Ours | Causes missed: Rule | Causes missed: Rule, 0.15 |
|---|---|---|---|---|---|---|---|---|---|---|
| AIOps 2026 | 222 | 71.7 | 32.4 | 34.0 | 48.1 | 40.7 | 0.71 [0.66, 0.76] | 13 | 8 | 20 |
| RCA100 | 39 | 18.3 | 9.7 | 9.9 | 15.5 | 14.5 | 0.64 [0.50, 0.76] | 2 | 0 | 2 |
| Sock Shop, 2023 | 40 | 14.2 | 1.9 | 1.9 | 7.2 | 5.5 | 0.26 [0.18, 0.37] | 1 | 0 | 0 |
| The three together | 301 | – | – | – | – | – | 0.49 [0.42, 0.56] | 16 | 8 | 22 |
| Online Boutique, INESC | 246 | 9.6 | 2.4 | 2.5 | 8.4 | 7.0 | 0.29 [0.25, 0.35] | 13 | 2 | 10 |
| Sock Shop, INESC | 76 | 6.5 | 1.2 | 1.2 | 4.9 | 4.0 | 0.25 [0.21, 0.31] | 0 | 1 | 3 |
| Hotel Reservation | 107 | 16.2 | 3.9 | 4.6 | 7.0 | 7.0 | 0.66 [0.57, 0.84] | 11 | 5 | 5 |
| OpenTelemetry shop | 13 | 19.0 | 8.2 | 9.7 | 12.0 | 11.8 | 0.81 [0.57, 1.10] | 2 | 0 | 1 |
| Train Ticket, OpenRCA 2.0 | 195 | 45.3 | 5.1 | 5.2 | 31.8 | 30.0 | 0.16 [0.14, 0.19] | 13 | 12 | 16 |
| AIOps 2025 | 190 | 21.9 | 9.4 | 10.0 | 11.6 | 10.9 | 0.86 [0.80, 0.91] | 18 | 19 | 23 |
| Bank | 54 | 17.7 | 6.6 | 6.9 | 11.4 | 10.5 | 0.61 [0.50, 0.71] | 2 | 7 | 9 |
| Telecom | 95 | 16.2 | 13.5 | 14.4 | 14.5 | 13.8 | 0.99 [0.95, 1.04] | 5 | 12 | 14 |
| Market 1 | 4 | 17.0 | 5.2 | 5.2 | 16.2 | 16.2 | 0.32 [0.16, 0.56] | 0 | 0 | 0 |
| Market 2 | 10 | 16.4 | 6.0 | 7.3 | 12.4 | 12.1 | 0.59 [0.42, 0.82] | 0 | 0 | 0 |
| The ten seen systems | 990 | – | – | – | – | – | 0.48 [0.43, 0.52] | 64 | 58 | 81 |

**our first list at other miss rates** (`opened_rates.csv`)

| Miss rate | Closed kinds needed | Last test: Ours / rule | Last test: Read (%) | Last test: Caught (%) | Second test, now seen: Ours / rule | Second test, now seen: Read (%) | Second test, now seen: Caught (%) | Development: Ours / rule | Development: Read (%) | Development: Caught (%) |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.05 | 19 | 0.92 | 84 | 97 | 0.93 | 83 | 98 | 0.42 | 46 | 97 |
| 0.10 | 9 | 0.52 | 38 | 92 | 0.60 | 48 | 92 | 0.36 | 18 | 92 |
| 0.15 | 6 | 0.51 | 27 | 87 | 0.45 | 37 | 88 | 0.33 | 15 | 88 |
| 0.20 | 4 | 0.41 | 19 | 80 | 0.43 | 30 | 82 | 0.28 | 11 | 82 |
| 0.30 | 3 | 0.33 | 12 | 72 | 0.38 | 22 | 73 | 0.27 | 9 | 72 |

**our lines divided by those of every fixed rule** (`table_all_fixed.csv`)

| Rule | Last test | Second test | Development |
|---|---|---|---|
| Loudest-first rule | 0.52 | 0.60 | **0.36** |
| Loudest first, deviations capped at 100 | 0.52 | 0.60 | **0.36** |
| First services, loudest first | **0.62** | 0.58 | 0.34 |
| Most severe first | 0.47 | 0.58 | 0.33 |
| Alerting service first | 0.51 | 0.60 | 0.33 |
| Severity times recency, half-life 300 s | 0.48 | 0.62 | 0.31 |
| Look-back among severity 2 or more | 0.46 | 0.60 | 0.30 |
| Look-back among severity 3 or more | 0.38 | 0.57 | 0.29 |
| Severity times recency, half-life 120 s | 0.47 | **0.65** | 0.26 |
| First services by number of alarms | 0.45 | 0.58 | 0.25 |
| Look-back among severity 1 or more | 0.41 | 0.64 | 0.23 |
| Severity times recency, half-life 60 s | 0.45 | 0.64 | 0.23 |
| Severity times recency, half-life 30 s | 0.43 | **0.65** | 0.23 |
| Severity times recency, half-life 15 s | 0.44 | 0.63 | 0.22 |
| First services by earliest severe alarm | 0.44 | 0.54 | 0.22 |
| Window around the page | 0.39 | 0.60 | 0.20 |
| Look-back window | 0.39 | 0.61 | 0.18 |

**our lines divided by those of every form of the published rankers** (`table_all_fixed.csv`)

| Ranker | Last test | Second test | Development |
|---|---|---|---|
| Fusion, 300 s | **0.51** | **0.75** | **0.28** |
| Fusion, 300 s, first services | 0.47 | 0.69 | 0.26 |
| Fusion, 120 s | 0.43 | 0.71 | 0.26 |
| CIE, 300 s, first services | 0.47 | 0.66 | 0.26 |
| CIE, 300 s | 0.50 | 0.69 | 0.24 |
| BARO, 300 s, first services | 0.43 | 0.68 | 0.24 |
| Fusion, 120 s, first services | 0.43 | 0.69 | 0.23 |
| BARO, 300 s | 0.50 | 0.72 | 0.22 |
| N-Sigma, 300 s | **0.51** | 0.67 | 0.23 |
| CIE, 120 s, first services | 0.39 | 0.66 | 0.23 |
| N-Sigma, 300 s, first services | 0.45 | 0.63 | 0.23 |
| N-Sigma, 120 s, first services | 0.38 | 0.64 | 0.22 |
| CIE, 60 s, first services | 0.42 | 0.65 | 0.21 |
| Fusion, 60 s | 0.43 | 0.68 | 0.20 |
| CIE, 120 s | 0.43 | 0.64 | 0.21 |
| CIE, 60 s | 0.44 | 0.66 | 0.20 |
| Fusion, 60 s, first services | 0.42 | 0.66 | 0.19 |
| N-Sigma, 120 s | 0.43 | 0.62 | 0.19 |
| BARO, 120 s, first services | 0.45 | 0.63 | 0.19 |
| BARO, 120 s | 0.46 | 0.64 | 0.18 |
| BARO, 60 s | 0.45 | 0.56 | 0.18 |
| BARO, 60 s, first services | 0.43 | 0.52 | 0.19 |
| N-Sigma, 60 s, first services | 0.40 | 0.58 | 0.18 |
| N-Sigma, 60 s | 0.43 | 0.54 | 0.17 |

**how often the cause stands first, or among the first three, percent** (`table_order.csv`)

| Order by | Last test: First | Last test: Top 3 | Second test: First | Second test: Top 3 | Development: First | Development: Top 3 |
|---|---|---|---|---|---|---|
| Our weights | **53** | **73** | 44 | **66** | **77** | **92** |
| Nothing learned | 30 | 53 | 35 | 50 | 57 | 85 |
| Learned elsewhere | 42 | 59 | 40 | 61 | 65 | 85 |
| Loudest-first rule | 20 | 46 | 11 | 39 | 32 | 62 |
| BARO | 23 | 42 | 33 | 59 | 27 | 75 |
| N-Sigma | 31 | 50 | 48 | 62 | 57 | 81 |
| CIE | 33 | 51 | 36 | 59 | 50 | 81 |
| Fusion of the three | 24 | 49 | **49** | 62 | 62 | 85 |

**other forms of our method: their lines divided by ours** (`table_parts.csv`)

| Form | Last test | Second test | Development |
|---|---|---|---|
| List of the second test | – | 1.21 | 1.13 |
| Nine, 19 or 29 kinds set the cut | 1.23 | 1.03 | 1.12 |
| One half sets the cut | 2.27 | 1.69 | 1.63 |
| Without the facts on time | – | 1.02 | 1.03 |
| Strengths alone | – | 1.06 | 1.19 |
| Points in place of shares | – | 1.13 | 2.08 |
| Pull ten times as strong | – | 1.00 | 1.13 |
| Almost no pull | – | 0.98 | 1.21 |
| Pull towards zero in place of the start | – | 0.95 | 1.10 |

**how many closed kinds to learn from and how many to keep for the cut: lines of a simple division, divided by ours** (`table_division.csv`)

| Closed kinds | Seen systems: Systems | Seen systems: Lines / ours | Seen systems: Longer | Last test: Systems | Last test: Lines / ours | Last test: Longer |
|---|---|---|---|---|---|---|
| 9 | 16 | 1.23 | 12 | 3 | 1.36 | 3 |
| 12 | 14 | 1.01 | 7 | 3 | 1.12 | 1 |
| 14 | 13 | 0.90 | 2 | 2 | 0.91 | 0 |
| 18 | 11 | 0.81 | 0 | 2 | 0.90 | 0 |
| 20 | 9 | 1.29 | 9 | 2 | 1.18 | 2 |
| 25 | 5 | 1.08 | 3 | 1 | 0.97 | 0 |
| 30 | 5 | 1.27 | 5 | 1 | 1.31 | 1 |

**other learners on the same facts: their lines divided by ours** (`table_learners.csv`)

| Learner | Seen systems: Lines / ours | Seen systems: Shorter | Last test: Lines / ours | Last test: Shorter |
|---|---|---|---|---|
| Our weights, learned in five parts | 1.01 | 9 of 17 | 1.04 | 0 of 3 |
| Logistic regression | 1.05 | 7 of 17 | 0.98 | 2 of 3 |
| Most similar past services | 1.26 | 5 of 17 | 0.96 | 1 of 3 |
| Boosted trees (LambdaMART) | 1.26 | 3 of 17 | 1.46 | 0 of 3 |
| Mean of LambdaMART and ours | **0.96** | 10 of 17 | **0.89** | 2 of 3 |
| Boosted trees (histograms) | 1.49 | 1 of 17 | 1.60 | 0 of 3 |
| Random forest | 1.46 | 3 of 17 | 1.33 | 1 of 3 |
| Vote of similar incidents | 1.75 | 3 of 17 | 2.15 | 0 of 3 |
| Most frequent culprits first | 2.21 | 0 of 17 | 2.40 | 0 of 3 |

**what a gap or wrong names in the record do, system by system: services per page and causes on our first list, in percent** (`table_gaps.csv`)

| System | No incident of the service: Lines | No incident of the service: Control | No incident of the service: Caught | No incident of the service: Control | No incident of the type of fault: Lines | No incident of the type of fault: Control | No incident of the type of fault: Caught | No incident of the type of fault: Control | One name in ten is wrong: Ours | One name in ten is wrong: Right | One name in ten is wrong: Rule | One name in ten is wrong: Right | One name in ten is wrong: Caught | One name in ten is wrong: Right |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| AIOps 2026 | 22.2 | 22.0 | 91 | 91 | 23.8 | 22.0 | 92 | 90 | 42.9 | 20.8 | 47.7 | 43.3 | 94 | 90 |
| RCA100 | 13.8 | 11.6 | 88 | 91 | 13.1 | 12.7 | 92 | 91 | 13.7 | 13.2 | 15.0 | 13.6 | 92 | 92 |
| Sock Shop, 2023 | 1.9 | 2.0 | 87 | 96 | – | – | – | – | 7.8 | 1.8 | 9.4 | 5.8 | 100 | 93 |
| AIOps 2025 | 9.7 | 9.4 | 85 | 91 | 9.3 | 9.3 | 88 | 91 | 12.5 | 9.2 | 13.1 | 11.8 | 95 | 90 |
| Bank | 5.4 | 5.2 | 92 | 92 | 5.8 | 5.7 | 89 | 91 | 8.7 | 5.1 | 12.9 | 11.4 | 96 | 92 |
| Telecom | 13.9 | 14.1 | 92 | 93 | 14.2 | 13.7 | 89 | 87 | 14.2 | 14.2 | 14.7 | 14.7 | 89 | 92 |
| Market 1 | 6.2 | 6.1 | 92 | 92 | 5.9 | 5.9 | 92 | 92 | 9.2 | 6.1 | 14.5 | 15.5 | 96 | 92 |
| Market 2 | 7.7 | 6.6 | 94 | 94 | 5.4 | 6.5 | 94 | 94 | 11.6 | 7.0 | 12.5 | 12.1 | 100 | 94 |
