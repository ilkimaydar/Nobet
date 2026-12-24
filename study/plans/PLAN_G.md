# PLAN G: the last sealed test of the reading list, on three systems that nobody here has opened
the design step, 2026-12-24T07:47:53Z. **Two hashes, as in plan E.** Hash 1 covers this text, the text of the method (PLAN_G_method.md), the rule for the facts (RULE_facts.md), the data step's frozen extraction with the baseline step's wrapper for the scores, and our programs. It is made before any program reads the telemetry of a test incident. Then the extraction runs in Colab; its files and printed tables stay unread. Hash 2 is made when the second program's program, written from PLAN_G_method.md alone, gives the same numbers as ours on the seventeen opened systems (7.12). Only words that he found unclear, faults that he finds in the program, and the baseline step's named rival may change between the two, as amendment G1. Then the files are opened and the programs run once.

## 1. What was known and chosen before
**Opened so far:** seventeen systems, 1,533 pages with a speaking cause (twelve of development, five of plan E). All of them are development data for this plan.
**Two sealed runs before this one failed.** Plan D: points learned elsewhere are not shorter on new systems. Plan E: points learned at home needed 0.88 of the best fixed rule's lines on AIOps 2025 where 0.75 was declared. The promise held in both. Both stand in the manuscript.
**What changed after plan E, and how many forms were tried on the opened systems:** (1) the list has another form, full conformal with the page added once for every line, kinds shown by their first incident (against the old form, and against all incidents of a kind: 3 forms); (2) nine scores of published rankers as further facts (9 sets of facts by the baseline step, 8 forms by the design step, chosen by RULE_facts.md); (3) dropped after a trial: a choice between rankers inside the promise (about 25 sets of rankers), other pulls and choices of the pull (12 forms), other starts and averages (34 forms with the old list), an alarm rule with 1,200 s of history. So the numbers of the opened systems are optimistic.
**What we expect after this optimism.** Lines of the own points divided by those of the best fixed rule of development ("largest deviation first"), 27 facts, same units, same promise: AIOps 2025 0.75, Bank 0.51, Telecom 1.00, Market 1 0.35, Market 2 0.65; over the twelve development systems 0.35. Below 1 in 16 of the 17 systems. For one new system we expect 0.6 and give the primary hypothesis four chances in five.

## 2. Systems (FRESH_TARGETS_DC.md, part 2)
| name | what | faults without the reader incidents, kinds | who asks |
|---|---|---|---|
| **net26 (main)** | AIOps 2026: a backbone of eight sites with 72 routers, firewalls, servers and user machines; minute values and flow records | 708, 247 kinds; 532 with 660 s of record before and after | the user machine of each site |
| rca100 | RCA100: the OpenTelemetry shop on a public cloud; spans and minute values | 101, 35 kinds | `frontend-proxy`, `frontend` |
| sock23 | the Sock Shop of the MetricSifter paper; one value every 15 s | 79, 16 kinds | `front-end` |
Telemetry opened before: the 29 faults of net26 between 19 and 21 September (one partition, site Chengdu), one incident of sock23, two of rca100; all are left out. net26 is no service system but a network; it is the main system because it has the most kinds and no relative among the opened ones. Its repository prints no licence; we use and cite it and publish none of its data.

## 3. Primary hypothesis (net26, promise 0.90, list A)
**P.** With all other kinds closed the own points read fewer lines than "largest deviation first": ratio of the lines over the first pages of all kinds, upper end of the 95 percent interval below 1.
*Size and power.* We cannot know how many faults reach the users; from the labels we expect about 60 kinds with a page and a speaking cause. In AIOps 2025 (82 kinds) the logarithm of the ratio had a standard error of 0.03, in Bank (36 kinds) of 0.08. With 60 kinds a true ratio of 0.85 passes with probability about 0.9, one of 0.90 with about 0.6.
*If net26 is too small* (fewer than 30 first pages) P is read on the three systems together: geometric mean of the three ratios, kinds drawn within every system.

## 4. Secondary hypotheses (no correction for their number, all printed, whatever comes out)
"Three systems" = geometric mean of the ratios in net26, rca100 and sock23, kinds drawn within every system; first pages, all other kinds closed, promise 0.90, unless said otherwise.
G1 *Promise, new kinds.* Order of time, list A, first pages of kinds never closed before, from the ninth closed kind on, three systems together: share caught not below 0.90 by a one-sided exact test at 0.05 (opened systems, 18 facts: 278 of 308).
G2 *Promise, next incident.* Order of time, list B, all pages from the ninth closed kind on, three systems together: not below 0.90 by the same test (opened: 892 of 990). Both lists together: share caught at least 0.90 (opened: 926 of 990).
G3 *All systems.* Own points / largest deviation first at most 0.85 over the three systems, and below 1 in at least two of them.
G4 *Learning pays.* Own points / equal points below 1 over the three systems, upper end below 1.
G5 *Points from elsewhere.* Own points / points from elsewhere below 1 over the three systems, upper end below 1.
G6 *Published rankers.* Own points / "fusion, 300 s, value" (the best of 24 rows over the opened systems) at most 0.90 over the three systems, upper end below 1. All 24 rows are printed; the best of them, chosen afterwards, stands beside.
G7 *The nine scores help.* 27 facts / 18 facts below 1 over the three systems.
G8 *Few closed kinds.* Nine closed kinds, 20 random histories: own points / largest deviation first below 1 in net26, upper end below 1.
G9 *The length is known beforehand.* Random histories of 20 and more closed kinds in net26: lines that came / expected length (7.11, computed from the closed kinds of the same history): geometric mean between 0.90 and 1.10, and the middle 90 percent of the single histories between 0.70 and 1.45.
G10 *New service.* net26: with every kind of the faulty machine left out at most 1.15 times the lines of histories of the same size, and at least 0.85 of the first pages caught.
G11 *The machine that asks.* In net26 the asking machine is the faulty one in 178 of 737 faults. Own points / "asking source first" below 1. We are not sure of this one (two chances in three).
G12 *Learned rival,* named by the baseline step before hash 2, same facts, same units, same promise: needs at least 0.95 of the own points' lines over the three systems.
G13 *Best rule afterwards.* Own points / the best of the 17 fixed rules of each system, chosen afterwards in the rules' favour: below 1 over the three systems.

### Forecasts, with the range that I would call right
| | net26 | rca100 | sock23 |
|---|---|---|---|
| pages with a speaking cause | 90 (50 to 170) | 65 (45 to 90) | 60 (40 to 75) |
| their kinds | 60 (35 to 100) | 25 (16 to 33) | 15 (12 to 16) |
| lines on a page | 35 (18 to 60) | 20 (15 to 26) | 14 (10 to 18) |
| own points / largest deviation first | 0.75 (0.50 to 1.00) | 0.60 (0.35 to 0.95) | 0.45 (0.20 to 0.90) |
| part of the page read by the own points | 0.40 (0.20 to 0.70) | 0.40 (0.20 to 0.65) | 0.25 (0.10 to 0.50) |
Reasons: net26 has minute values and five of them in the history, so many machines have alarms; faults on servers that no user calls wake nobody. In rca100 six of ten faults sit at one service. sock23 has only processor and memory faults, which show at the faulty service itself.

## 5. Order of work and stop rule
Hash 1; extraction (`python3 scores_too.py --jobs 8 --half all --sets <net26p1 | net26p2 | net26p3 | sock23,rca100> --history 300,1200`); hash 2; `run_final.py` with all parts on the files with 300 s; `report_final.py`; the baseline step's rivals on the same files; reading in the order of this text. One run. If a job breaks for technical reasons (a file does not load, memory, a crash), only the breakage is repaired, the difference is logged, and the run starts again from the extracted files. Nothing is dropped, added or changed after a number has been seen. What we think of afterwards is marked so. The files with 1,200 s of history are a second analysis of the main table and are not read for any hypothesis.

## 6. What is printed
The whole table for all systems and methods, the curve, the order of time, the numbers of incidents that nobody asks about and whose cause is silent, the forecasts with what came. If P fails, the abstract says that on the new system the learned list was not shorter than a fixed rule; the manuscript then rests on the promise and on the systems opened before, and says so. If G1 or G2 fails, the failure stands beside the theorem.
