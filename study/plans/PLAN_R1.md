# PLAN R1: the plain way to use a short record (split conformal prediction)
the writing step, 2026-12-24, after the blind reader report of 15:54Z and before the run. **This is an analysis on opened data after a review, no test.** The blind reader has made a quick count with a program of his own on the same seventeen systems and we have read it (two halves 1.87 times our lines; nine, nineteen or twenty-nine kinds for the cut 1.11 times). So the run cannot be blind; the plan fixes how it is read. The three systems of the last test are not touched.

**Question.** The article lets the same closed incidents teach the weights and set the cut. The plain way divides them: one part teaches, the other sets the cut. How many more lines does it cost, and from which number of closed kinds on is it enough?

**What is the same as in the article.** Systems (seventeen opened ones), pages (first incident of every kind), 27 facts, learner with its start and pull, the count of the support, miss rate 0.10. Program: `study_r1/split_rival.py` with the functions of `homelist3_pkg`; facts: `package/results/rivals/first17.npz` (the baseline step, made with the design step's loader). Before anything is read, the program makes our own list again from this file on five systems; it must equal the stored lists on every page.

**Forms of the division** (n closed kinds): *two halves* (the cut gets the larger half); *size by rule* (nine kinds for the cut below 39 closed ones, nineteen below 59, else twenty-nine: the blind reader's rule); 9, 19 and 29 for the cut wherever there are so many, and of these the best size for each system in hindsight, which favors the rival.

**Part A, all other kinds closed.** Every kind is once the new one; 60 random orders per system, so that every kind meets 60 random divisions of the others; lines are means over them. Read off: ratio of the lines to ours per system, geometric mean over the five, the twelve and all seventeen systems, 95 percent interval from 2,000 draws of kinds within every system, on how many systems the division is longer, share of the causes missed.
**Part B, growing records.** The same random records and the same new pages as the stored curves, five divisions of each, sizes 9 to 100. Read off: geometric mean of the ratio by number of closed kinds, beside it the ratio to the list without learning.

**What each outcome means** (size by rule, all seventeen systems, part A):
1. At most 1.05: the plain way is as good. The article says so and claims the double use only for records that are too short to be divided.
2. Above 1.05 and at most 1.25: nearly as good. The article prints the number beside the claim, calls the saving by its size, and says when the plain way is enough.
3. Above 1.25: the double use pays clearly.
If the ratio is below 1, the steering step is told at once, because the construction would then not pay on these systems.
*Enough* is the plain way from the smallest number of closed kinds on from which its ratio in part B stays at or below 1.10 at every size with at least five systems; if there is none, the article says that.
*Two halves* are reported with the reason: below eighteen closed kinds a half has fewer than nine, and everything is read.
The two ways do not miss equally often: the division misses exactly one cause in ten by arithmetic, ours floor(K/10) of K. Both shares are printed.

**Stop rule.** One run on this machine, nice 19, planned for less than two minutes of processor time. No other form is tried afterwards.
