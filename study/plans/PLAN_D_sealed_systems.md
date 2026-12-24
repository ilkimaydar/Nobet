# PLAN D. One run on systems that the method has not seen
Written by the design step on 2026-12-23, before any list was computed on any incident named here. It replaces nothing: plans A to C stay as they are (plan C: H3 failed).

## 1. What is tested
One alarm wakes the agent. Every service with an alarm near it can put one line on the agent's reading list, its strongest alarm. Points say how well a service's alarms fit "this one is at fault"; its score is its share of the question, exp(points) over the sum of all services near the question. The points are 17 fixed numbers, learned on RCAEval (735 recorded failures, three shops) and not touched again: per kind of signal (processor, memory, disk, sockets, latency, errors, load) the strength of the service's strongest alarm and 1 / its place among all alarms of that kind near the question; whether the service is the one that asked; how many kinds of alarms it has; the logarithm of 1 + its number of alarms. No age, no dependency graph, no name of a service. One bar is set on closed incidents of the system at hand.

**Frozen files** (SHA-256 in CODE_HASH_plan_D.txt): package `readlist_pkg/readlist` (alarm rule, questions, facts, points, bar, judging), `study/again.py`, `study/evaluate.py`, `study/hypotheses.py` (computes H1 to H8 and nothing else), `study/points_sealed/points.json` (main), `points_age.json` (the same with six facts on age), `points_again.json` (second way to read the points), and the extraction job of the data step, `D03_sealed_targets` (same alarm rule, byte for byte).

## 2. Data
| Name | Source | Incidents with one fault | Role |
|---|---|---|---|
| ops hs | OpenRCA 2.0, public copy ops-lite, revision 581eba39, Hotel Reservation | about 136 of 148 | new application |
| ops otel-demo | the same, OpenTelemetry shop | at most 32 | new application, small |
| ops ts | the same, Train Ticket | about 269 of 275 | known application, new cluster, new faults |
| inesc ob, ss, tt | INESC TEC / FEUP, Zenodo 22942816, six kinds of faults and full outages | up to 400, 400, 280 | replication: same three shops, other cluster, same fault types |
Incidents with more than one required fault are left out. Signals without a counterpart in RCAEval (restarts, network errors) are not used; net counts as sockets, disk in use as disk. A set whose archive cannot be read is reported as missing.
*What has been seen before this plan.* the data step measured delays and onsets on the development half of these sets (fixed hash of the incident name); I read his table of how often the faulty service shows anything (INESC TEC Online Boutique: disk 0.16, loss 0.67, sockets 0.70, the others 1.0 within 150 s; Train Ticket: processor and memory 1.0, the others below 0.25), file layouts, and names of services. Nothing of this entered the method. No list, bar or score has been computed on any of these incidents by anybody.
*Halves.* All single-fault incidents count, because the method is fixed. The half that nobody has opened is printed on its own.

## 3. Rules
- Question: the first latency or error alarm of a service where users enter, severity 1 (6 robust standard deviations), from the start of the fault to 600 s after it. Entry: frontend (ob, hs), front-end (ss), ts-ui-dashboard or ts-gateway-service (tt, ts), frontend-proxy or frontend (otel-demo). Supplement: any service, severity 2.
- The agent reads 60 s after the question. Alarms older than 600 s are gone.
- Unit: a kind of incident (faulty service x fault), each with weight one. alpha 0.10; 0.05 and 0.20 for the main table.
- A faulty service without an alarm by the time of reading counts as missed, in the bar and in the result.
- Bar: `readlist.bar.bar`. For every method the same.
- Lines: services on the list. Caught: of the questions asked, and of all incidents of the system, those included in which nobody asked.
- A system enters a pooled number only if at least 10 kinds of incidents asked.

## 4. Methods
Ours: points from other systems (main). Beside it: with age; look again (take the strongest service away and look again, for hours with two incidents); no share (points as they are); points learned on the other kinds of the same system.
Rivals in `evaluate.py`: everything within ten minutes; look-back window; window around the question; most severe first; largest deviation first (free, capped at 100); severity 1, 2, 3 or more with look-back; importance x recency (half-lives 15, 30, 60, 120, 300 s); first K services by largest deviation, by number of alarms, by earliest severe alarm; percentile window per kind, and per kind and severity. **Best single rule** = the rule without learned parts (all of these but "everything" and the percentile windows) that needs the fewest lines on that system, chosen afterwards, in its favour.
Rivals run by the baseline step with the same bar (his plan E2): BARO, CIE, N-Sigma as ranked lists, memory rules, learned rankers, path score.

## 5. Hypotheses (question of the entry service, alpha 0.10)
| | Statement | Holds if | Development value |
|---|---|---|---|
| H1 promise | Every question is answered with the bar of the incidents closed before it (at least 9, each with weight one; closed = 600 s after its end). Pooled over the systems the faulty service is caught often enough | share caught at least 0.87 and lower end of the 95 percent interval at least 0.84 | not measurable there |
| H2 length | New kind of incident: lines / lines of the best single rule, geometric mean over the systems | at most 0.80 and upper end below 1 | 0.51 |
| H2b | the same in every single system | at most 1.05 | 0.25 to 0.95 |
| H3 new applications | the same for ops hs and ops otel-demo together | at most 0.85 | - |
| H4 time windows | look-back window / ours; percentile window per kind and severity / ours; geometric means | at least 2; at least 1.5; lower ends above 1 | 5.6; 2.5 |
| H5 age | lines with the six facts on age / lines without | between 0.9 and 1.1: age adds nothing | 1.00 |
| H6 carry-over | ours / points learned on the same system | at most 1.5 | 1.34 |
| H7 new type of fault | bar from the other types of fault, pooled share caught | at least 0.80 (Theorem 2 allows 0.78 with five types) | 0.93 |
| H8 two at once | second incident 0 s after the first, bar from single ones | ours falls below 0.80 (expected weakness); look again keeps at least 0.85 with at most 2.5 times the lines | 0.61; 0.89 with 2.0 times |
Reported without a criterion: caught per type of fault; share of silent faulty services at 0, 15, 30, 60, 90, 120 s; false alarms of the entry service per quiet hour and the lines read at a false question; lines with a bar from 10, 15, 20, 30, 40 kinds; caught of all incidents; faulty service first, among three, among five.

## 6. Statistics
Rows per question and method are kept. Intervals: 2,000 bootstrap draws over kinds of incidents inside each system, the same draws for both methods of a ratio; geometric mean over systems per draw; percentile interval. Share caught: the same bootstrap, and exact binomial intervals beside it. Two-sided p from the draws for H2, H3 and the two ratios of H4, Holm over these four. No other tests. The protocol "every kind once the new one" fixes the share caught by arithmetic and is used for lengths only; the promise is tested in the order of time (H1) and on new types of fault (H7).

## 7. What follows from what
H2 fails: the points do not carry over; the manuscript reports it and rests on own points. H1 fails: incidents are not exchangeable in time; the late-label rule replaces the fixed bar in the main text. H5 fails upward: age stays in the points. H6 fails: "learn on your own incidents as soon as you have them" becomes the message. One run. A part that stops for a technical reason is repeated with the same code and the reason is written down. All results are reported.

## 8. How many scores were tried on the development data
About 120 scored forms on RCAEval between 21:30Z and 23:55Z: nested counts and four alternatives (plan A and C), 36 forms of kernel counts (weights, places, severities, ablations), 12 shares, 9 forms of conditional logits on alarms or on services, their versions with points from other systems (8), 12 combinations of facts and ways to read the points (run9), 19 exact lists (DC-06), and the last choice between points with and without age. The frozen one was chosen because it alone reads no more than the best single rule in all 14 development settings (worst ratio 0.99) at the same geometric mean. This is why only the sealed systems count.
