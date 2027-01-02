# Plan of the checks of the page rule, the closing time, both lists and two faults

*A cleaned copy of the plan written on 1 January 2027 at 18:56 UTC, before any of these runs: paths of the working machine, names of working steps and notes on why the runs were asked for are taken out or replaced by those of this archive, and "article" reads "manuscript". Rules, measures and what counts are as they were fixed.*

Status of every run below: counted afterwards, on opened data. The planned tests and their verdicts are not touched. Nothing is tuned on any variant.
Seen before this plan was written: the time span of the stored alarms, and how many incidents the manuscript's page rule pages. No list, ratio or page count of a new rule had been computed.
Programs: `src/checks_ref2/`. Fixed values as in the manuscript: miss rate 0.10, pull 3, wait 60 s, same start, loudest-first rule with the same cut.

## A. The page without the beginning of the fault. Last test only. (`r1.py`)
Only the last test has alarm files that were not cut around the manuscript's page.
- **Events:** latency or error alarms of entry services that reach six robust standard deviations (severity 1).
- **Stream:** network, from -600 s (the stored alarms begin there); the two shops, from the recording's first second plus 60 s.
- **Page rule Q:** a page is raised at second t if an event occurs at t, no event at any entry service occurred in the Q seconds before t, and those Q seconds lie inside the stream. Q = 300 s is the main rule, Q = 60 s the second. The page must be readable (t + 60 s inside the recording), as in the study.
- **Scoring** (the only use of the fault's beginning): the incident's page is the first page in [0, 600] s; pages before 0 s are false pages; an incident without a page in [0, 600] s is not paged.
- **Lists:** the manuscript's construction on the eighteen facts of the alarms (ranker scores exist only at the manuscript's pages). Reference: the manuscript's page rule with the same eighteen facts.
- **Check that must pass before any result is used:** the reference run gives the stored lines of "own points, 18 facts" and of the loudest-first rule on every page (full record and order of time).
- **Protocols:** (1) full record: the first page of every kind, all other kinds closed; (2) order of time: both lists, closed 1,200 s after the page, from the ninth closed kind on.
- **Measures:** incidents, incidents paged, paged with the cause heard; mean lines and causes caught, ours and rule, per system; ratio ours/rule (geometric mean over the three systems, 95% interval from 2,000 draws of kinds within each system, seed 0); causes missed in the order of time (new kinds, all); false pages per watched quiet hour and per day; share of recordings with a false page; mean lines of a false page (examples: all pages of the other recordings).
- **What counts:** if the interval of ours/rule under Q = 300 lies below 1 in the full record, the manuscript states that the gain also holds for pages found without the fault's beginning; if not, it says that the gain is shown only for pages found with it. The share of incidents paged and the false pages per day are reported in either case.

## B. Later closing. Order of time, last test and seen systems, 27 facts. (`r7.py`)
Closed 1,200 s (must equal the stored results), 14,400 s and 86,400 s after the page. Ours and the loudest-first rule, both lists. Lines, ratio, causes missed (new kinds, all pages), pages counted.
**What counts:** if at one day the lists of the last test are no longer shorter than the rule's (interval of ours/rule not below 1), the claim in the order of time is narrowed to the delay tried.

## C. Both lists with the full record. All twenty systems, 27 facts. (`r8.py`)
First page of every kind; first list from the first pages of all other kinds, second list from all pages of all other kinds; the agent reads the union; the rule the same way. Check: the first list alone gives the stored lines. Descriptive.

## D. Two faults at once and false pages with the manuscript's list. Last test, eighteen facts (ranker scores cannot be laid over each other). (`r10.py`)
As in the earlier run with two faults: every page whose cause is heard; a second incident of the same system and another kind is laid over it, both faults in the same second (seed 5); asked for the first; lists learned from all kinds except the first one's. Reported with and without the second fault, ours and the rule: causes on the list and lines. False pages: those of run A with Q = 300. Descriptive.

## Not run, and why
An agent with tools: no model can be run on the machine of these checks and a Colab run was not available. CAVEAT, Veyltrace and the sets of Hore and Ramdas: not run. Both are stated in the manuscript.
