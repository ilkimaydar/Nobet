# PLAN D2. Amendment to plan D
Written by the design step on 2026-12-24, before anything of DC-D03 or DC-07 was opened and before any list was computed on the sealed systems. Plan D (1ad0345b...) and addendum D1 (8035487c...) stay as files; where this amendment differs, it holds. The method, its 17 weights, the variants of D1, the rivals, the criteria of H1 to H10 and the statistics do not change.

## Why
1. the proof check (note of 00:08Z) showed that "silent = missed" together with kinds as units gives a bar of minus infinity as soon as more than about 6 to 8 percent of the faulty services, averaged over kinds, are silent. Then every method reads everything on that system and H2 to H6 are decided by nothing. No faulty service was silent on the development data, so this could not be seen there, and the repair changes no development number.
2. the data step (second note, read after plan D was hashed) counts 82 pod failures among the 136 one-fault incidents of Hotel Reservation. The signals of a killed pod stop; our alarm rule fills gaps with the last value and sees nothing.
*Seen since plan D:* only that note: numbers of kinds in the development half (15 in Hotel Reservation, 10 in the OTel shop), that the entry service of the OTel shop hardly moves, that Train Ticket of INESC TEC has no latency or error metric, that the Sock Shop archive is cut off.

## What changes, for every method alike
1. **Main analysis: speaking incidents.** An incident counts if its faulty service has raised an alarm when the agent reads. The promise reads: *if the faulty service has raised an alarm when the agent reads, it is on the list with probability at least 1 - alpha.* Beside every number stand the share of silent incidents, the share caught of all questions asked, and the share caught of all incidents of the system. Over all questions the list holds the faulty service with probability at least 1 - alpha - silent share.
2. **Stopped signals.** A signal that stops counts as an alarm of the processor signal with the highest severity: a killed container uses no processor, and operators' tools raise such "no data" alarms. Rule, unchanged from the data step's extraction (kind `gone`): the processor metric of a service, present in at least 80 percent of the time before the fault, is missing for 30 s in a row while other services are still recorded; the alarm is raised at the end of the 30 s. No new weight, no new fact. `restarts` stays unused. Weak point: "before the fault" uses the fault's time to say what a normally recorded service is.
3. **Left out:** Train Ticket of INESC TEC (`tt`, `tt-out`). Nobody can ask there from metrics, and its 100 outages have five kinds. The variant with spans (D05) is not used.
4. **Few kinds.** Bars use both halves together. A system with fewer than ten speaking kinds has no bar of its own at 0.10: for it we print the counts, lines at exactly 0.90 caught (one common bar) and the place of the faulty service, for every method; it enters no pooled number. If the OTel shop falls under this rule, H3 rests on Hotel Reservation alone. Sock Shop enters with the incidents that can be read from the repaired archive.
5. **H1** is about the next incident: the unit is the incident, bars in the order of time, and every question after the first nine closed incidents counts; none is dropped. Beside it, without a criterion: the same with kinds as units after nine closed kinds, and the same questions in 100 random orders. Only the difference to the random orders is an effect of time.

## Second lines, printed beside the main one
(a) without the stopped signals; (b) with the old rule of plan D: silent = missed in the bar and in the result; (c) each half alone.

## Check on the development data
Rule 1 changes nothing there (no silent faulty service at 60 s). Rule 2 (DC-09_gone_rcaeval): 49 stops in 25 of the 735 recordings, 18 of them at the faulty service after its fault. With them in the events (DC-13_test_d2) one of the 17 development numbers of the main score changes (RE3 Online Boutique, any service asks: 1.07 to 0.97 lines); nothing in this amendment was chosen after that look.

## Files
`study/evaluate2.py` (tables), `study/hypotheses2.py` (H1 to H10), tested on a made-up file with stopped and vanished signals; they call the frozen package `readlist` 1.0.0 and the frozen `evaluate.py`, `hypotheses.py`, points of plan D and D1. One run: `study/run_sealed2.sh`, which stops if a frozen file has changed.
