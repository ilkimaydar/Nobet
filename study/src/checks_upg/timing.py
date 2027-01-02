"""Part F of plans/PLAN_UPG.md: processor time of one page, one thread, with the study's own function homelist.reading.chances.
(1) first and second list of each page that the order of time answers on net26, rca100 and sock23; (2) synthetic pages made of real lines, for the growth with lines and examples.
Writes timing_pages.csv and timing_scale.csv to the output folder. The made-up pages repeat lines of net26; without its files they repeat lines of
rca100, which is another measurement. Times depend on the machine.   python3 -B timing.py"""
import csv, os, platform, time
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")
import numpy as np
from common import D, R, PULL, OUT, load
from homelist.points import Units
from homelist.reading import chances

os.makedirs(OUT, exist_ok=True)


def write(name, head, rows):
    with open(f"{OUT}/{name}.csv", "w", newline="") as h:
        w = csv.writer(h)
        w.writerow(head)
        w.writerows(rows)


def clock(f, *a):
    t = time.process_time()
    f(*a)
    return time.process_time() - t


S = load("last")
rows = []
for k, s in S.items():
    for i in range(s.n):
        old = np.flatnonzero(s.when + 1200 < s.when[i])
        if not len(old) or len(np.unique(s.kind[old])) < 9:
            continue
        f = s.fact[s.page == i]
        got = []
        for pages in (R.firsts(s, old), old):
            u = R.units(s, pages)[0]
            got += [u.n, len(u.fact), clock(chances, u, D.START, PULL, f)]
        rows.append((k, i, len(f), *got))
    print(k, "done", flush=True)
write("timing_pages", ("system", "page", "lines", "examples_first", "rows_first", "seconds_first", "examples_second", "rows_second", "seconds_second"), rows)

rng = np.random.default_rng(0)
base = S["net26"] if "net26" in S else S["rca100"]
pool_fact, cause_pool = base.fact, np.flatnonzero(base.at_fault)
other_pool = np.flatnonzero(~base.at_fault)
rows = []
for L in (10, 25, 50, 100):
    for n in (10, 30, 100, 300):
        secs = []
        for rep in range(3):
            fact = np.concatenate([np.r_[base.fact[rng.choice(cause_pool, 1)], base.fact[rng.choice(other_pool, L - 1)]] for _ in range(n)])
            cause = np.zeros(n * L, bool)
            cause[::L] = True
            u = Units(fact, np.repeat(np.arange(n), L), cause)
            new = base.fact[rng.choice(len(base.fact), L, replace=False)]
            secs.append(clock(chances, u, D.START, PULL, new))
        rows.append((L, n, round(float(np.median(secs)), 4)))
        print(L, n, rows[-1][2], flush=True)
write("timing_scale", ("lines", "examples", "seconds"), rows)
cpu = [l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")]
print("machine", platform.machine(), len(cpu), "cores,", cpu[0] if cpu else "", "numpy", np.__version__)
