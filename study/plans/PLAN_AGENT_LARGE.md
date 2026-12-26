# PLAN DC-50: does a capable language model find the fault better with our list?
2026-12-25T16:17:36Z. Checksum in PLAN_AGENT_LARGE_checksums.txt, before any answer of a model to a page of the last test exists. It answers an objection to our text ("Nothing shows that a capable on-call agent gains from the list"). The run is held until it is approved.

## 1. Question and main statement
Two lists of the same page keep the same promise (miss rate 0.10, all other kinds closed): ours and that of the loudest-first rule. Ours has about half the text. **Main statement H: with our list a capable model names the faulty part at least as often as with the rule's list.** Margin: five points. H holds if the lower end of the 95 percent interval of the difference (ours minus rule's, same pages) lies above -0.05. If it lies above 0, the text says "more often".

## 2. What is known before the run
- The labels of the last test are open since 24 December. On its 150 first pages of a kind (AIOps 2026: 110, RCA100: 25, Sock Shop of MetricSifter: 15) both lists hold the cause on 136. Mean lines: ours 17.6, rule's 34.6, everything 57.0. Our lines have 53 percent of the characters of the rule's and 34 of everything. The first line of our order is the cause on 63 pages (42 percent), the loudest line on 21 (14 percent), and as many loudest lines as our list has hold it on 99. These numbers follow from the lists and are no findings of this test.
- Names give little away: on AIOps 2026 the faulty machine stands at the site that raises the page on 34 of 110 pages; "the machine that raised the page" is right on 11, any other fixed role at that site on at most 5.
- The old test (69 opened pages, a model with 1.7 billion parameters, lines in the order of time): right with our list 41 percent, with everything 9, with as many loudest 17; the two compared extracts gave different results on 29 to 35 percent of the pages.
- In RCA100 one service is the cause of 12 of the 25 kinds. No prompt says so.
- No model of this test has seen a page of the last test. The AI system that wrote this plan saw three of the 150 (net26-003, rca100-005, sock23-015) when it checked the print of the prompts. The words for the signals were set after that, from the raw names of all alarms (Section 4, last line), and not in the light of an answer.
- Both models are older than the data of 135 of the 150 pages: phi-4 is of December 2024 and Qwen3 of April and May 2025, RCA100 was recorded in March and April 2026 and AIOps 2026 from August to October 2026.

## 3. Pages
All 150, one per kind, in one random order (seed 50). The extracts were built again from the frozen programs of the last test (src/agent_large/pages.py) and agree with its stored results on lines and catches on 150 of 150 pages (src/agent_large/check_pages.py).

## 4. What a model reads
Five extracts of the same page:
| Code | Extract | Order of the lines, as the prompt says it | Lines | Holds the cause |
|---|---|---|--:|--:|
| E | everything near the page | by the time of their first alarm, earliest first | 57.0 | 150 |
| R | the rule's list | by their largest deviation, largest first | 34.6 | 136 |
| L | our list | by a score learned from earlier incidents of this system, highest first | 17.6 | 136 |
| O | our order without the cut | the same words as for L | 57.0 | 150 |
| F | as many as on our list, loudest | the same words as for R | 17.6 | 99 |

Everything else is the same, word for word: "You are the on-call engineer of [a company network with eight sites. A site has two border routers (br), two core routers (cr), a firewall (fw), three servers (service-vm) and a user machine (traffic-vm) | a web shop for telescopes | a web shop for socks]. These are all its parts: [names]. At 12:00:00 you were paged, because users see slow or failing requests at [part]. Exactly one part is broken and causes this. Parts that depend on it can raise alarms too, and some alarms have nothing to do with it. It is 12:01:00 now. This is an extract of the alarms since 11:50:00, one line for each part shown: the time of its first alarm and, for every signal, by how many standard deviations it was off its normal value. The lines are sorted [order]. [- part, since time: signal deviation, ...] The extract shows [n] of the [N] parts that raised alarms. Which part is broken? Think it over in a few sentences. Then finish with one line of this form, with the exact name of one part: Answer: <name>" (src/agent_large/prompts.py). The words do not say that a list keeps a promise or that the first line is the most suspicious one.
*Names.* As in the old test the model reads the real names, because a real agent knows them; they stand in a random order, the clock is moved so that every page comes at noon, and neither recording nor date is named. Three programs of the experimenters in RCA100, whose names would tell of the experiment, are called helper-1 to helper-3. As a check, the lists L and R are read once more with neutral names (part-01, part-02, ... in a random order, "a system of services and machines").
*Changed against the old test:* the prompt says how the lines are sorted and how many are shown; what the alarm rule calls "sockets" is called by what it is (network traffic; routing state, on 21 pages, 38 lines; threads in RCA100), "disk traffic" is "disk use"; the model may reason before it answers.

## 5. Models
| Role | Model, files | Licence | Settings |
|---|---|---|---|
| strong | Qwen3-30B-A3B, Qwen/Qwen3-30B-A3B-GPTQ-Int4 at 9b534e4318 (its maker's 4-bit form, 16.9 GB) | Apache 2.0 | reasoning on, drawn as its maker asks (temperature 0.6, top-p 0.95, top-k 20), one fixed seed per prompt; at most 4,096 new tokens |
| second maker | phi-4, microsoft/phi-4 at 2db69c1c3e (16 bits, 29.3 GB) | MIT | no reasoning mode, greedy, at most 400 new tokens |
Read from the hub on 2026-12-25 by a rehearsal: public, no sign-in, no code of their own, licences as in the table. Engine: vLLM 0.35.0 in its own environment with the frozen package list job/frozen.txt, calculation in bfloat16; one NVIDIA A100 with 80 GB.
*Why this strong model and not Qwen3-32B in four bits, as proposed.* Both belong to one family, and their maker's scores in reasoning mode lie within about three points of each other (GPQA 65.8 and 68.4, LiveBench 74.3 and 74.9, AIME'24 80.4 and 81.4; Tables 13 and 15 of arXiv 2505.09388). The mixture (30.5 billion parameters, 3.3 billion active) reads and writes several times faster. By my estimate the dense model could answer all prompts in 35 minutes only if its reasoning were cut after about 1,000 tokens, which would favour short extracts; the mixture gets 4,096. The maker warns against greedy decoding in reasoning mode; its penalty for repeated words is not used, because it would push the answer away from names that the reasoning has mentioned.
*If a model does not start,* or names a part on fewer than eight of ten prompts of two opened development pages, the next one takes its place before any page of the test is read: Qwen3-32B-AWQ at 0499c3ac83 (at most 1,024 new tokens), then Qwen3-14B at 40c069824f in 16 bits with transformers (the same limit); for phi-4 the same model with transformers. The text names the model that was read.

## 6. Order of work, clock, cost
Whole pages are asked in the random order, always all extracts of a page together. a: the five extracts; n: L and R with neutral names; b: the five extracts once more with other seeds, only if a and n are whole and the speed measured in a says that b can end.
| Step | Expected minutes | Latest end (minute) |
|---|--:|--:|
| packages (46 s in the rehearsal), 46 GB of model files | 3.5 | 7 |
| strong model starts, check on two development pages | 2 | |
| a (750 prompts) | 6 | 18.7 (a replacement: 21.5) |
| n (300 prompts) | 2 | 20.7 |
| b (750 prompts) | 6 | 21.5 |
| phi-4 starts, check | 1.5 | |
| a (750 prompts) | 3.5 | 28.7 |
| n (300 prompts) | 1 | 29.8 |
| packing, printing, saving | 2 | 30.5 for the program, 35 for the machine |
Together about 27 minutes, 6 compute units at 13.1 an hour; at most 7.7. At most 10 may be used.
A page has 5 prompts with 9,900 tokens together (mean; E 2,658, R 1,938, L 1,340, O 2,661, F 1,339; longest 3,484), so one asking reads 1.49 million tokens, of which I expect the engine to know about a third from a prompt of the same page.

## 7. What counts as an answer
The name behind the last "Answer:" after the reasoning. If the reasoning is not closed at the limit of length, it is closed with the sentence of the Qwen3 report ("Considering the limited time by the user, I have to give the solution based on the thinking directly now.") and "Answer:", and the model writes at most 40 more tokens; an output that ends without such a line gets "Answer:" in the same way. Right = the faulty part of the label. No name, or a name that is no part, counts as wrong. We print for every extract how often the limit was met, no name came, the first line was named, and a part was named that the extract does not show, and the differences L-R and L-E on the pages on which neither of the two answers met the limit.
The value of an extract on a page is 0 or 1; if b is whole, it is the mean of a and b. Whether b counts depends on the clock alone.

## 8. Statistics
Differences are taken page by page. Interval: 95 percent, 10,000 bootstrap samples of kinds, drawn within each of the three systems (seed 50); every page counts the same. A verdict needs at least 100 complete pages. The program is src/agent_large/score.py; it was tested on made-up answers.

## 9. All statements, with the chance that I give them
| | Statement (strong model unless said) | Holds if | Chance |
|---|---|---|--:|
| **H** | our list against the rule's list | lower end above -0.05 | 0.85 |
| S1 | our list against everything | lower end above -0.05 | 0.90 |
| S2 | value of the cut: our list against our order without the cut | lower end above -0.10 | 0.80 |
| S3 | value of the choice: our list against as many loudest | at least +0.10, lower end above 0 | 0.55 |
| S4 | the model with our list against the first line of our order alone (42 percent) | lower end above -0.05 | 0.30 |
| S5 | H for phi-4 | lower end above -0.05 | 0.80 |
| S6 | H with neutral names | lower end above -0.05 | 0.85 |
Only H is a test; the others are printed without a correction for their number.
*Where the chances come from* (src/agent_large/forecast.py, src/agent_large/forecast_readers.py; no model). If the two lists give different results on 30 percent of the pages, H holds with probability 0.21, 0.63, 0.93 and 1.00 for a true difference of 0, 5, 10 and 15 points; at 40 percent with 0.17, 0.50, 0.84 and 0.98. A reader who always names the first line would gain 28 points. A reader who ignores the order and picks, among the lines shown, the part that a known measure puts highest (sum of the strengths, weights learned elsewhere, N-Sigma, CIE, BARO, earliest alarm) gains between 2 and 11 points. I expect a gain of about 12.

## 10. What will be printed, whatever comes out
The table with all five extracts, both models, both model-free lines and all intervals; all seven statements; the three systems one by one. The sentences are written already (by a program that is not contained), also those against us:
- interval between -0.05 and 0 at its lower end: "The difference is ..., so half the text cost at most five points."
- lower end at or below -0.05: "... which leaves open whether the shorter list helps or harms such a model. What it surely saves is text."
- whole interval below 0: "With our list it named the faulty service less often than with the fixed rule's list ... For such a model the shorter list thus costs right answers, although both lists hold the cause equally often." Our text must then not say that an agent gains.
- S4 fails: "The first line of our order alone is right on 42 percent, and the test does not show that the model adds to it" or "... thus more often than the model with the list."

## 11. What the test cannot show
A model that reads one extract once is no agent: it has no call graph, no history and no tools, and it cannot ask for more. Both models are open and of middle size. The promise of a list is about kinds that are new, and so is the test; in the order of time the lists are longer. The 110 pages of AIOps 2026 come from a network. Batches of a graphics processor are not repeatable to the last bit, so a second run would give slightly different answers.

## 12. One run
One start on an A100. If it breaks for technical reasons before a page of the test is read, the breakage is repaired and logged, and a second start has to be approved. If it breaks later, the answers that were printed are evaluated by the same program, and nobody asks a page twice. Nothing is dropped, added or changed after an answer has been seen; what we think of afterwards is marked so.
