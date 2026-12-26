#!/usr/bin/env python3
"""Checks the software: self test, modules equal to those of the experiments, lists of a public system against the stored results, unit tests of the experiments,
recount of the printed numbers, tables and figures from the result files. About a minute."""
import glob
import os
import subprocess
import sys
import tempfile

import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
DONE = []


def check(name, good, more=""):
    DONE.append(bool(good))
    print(f"{'PASS' if good else 'FAIL'}  {name} {more}", flush=True)


def run(*cmd, cwd=ROOT, path=""):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", **({"PYTHONPATH": path} if path else {}))
    return subprocess.run([sys.executable, "-B", *cmd], cwd=cwd, capture_output=True, text=True, env=env)


def main():
    r = run("-m", "nobet.selftest")
    check("self test", r.returncode == 0, r.stdout.strip().split("\n")[-1])
    r = run("-m", "pytest", "-q", "-p", "no:cacheprovider", "tests")
    check("the promise, the alarm rule and the fast form of the list against their definitions, on pages and signals that hypothesis draws", r.returncode == 0, r.stdout.strip().split("\n")[-1] + (r.stdout[-800:] + r.stderr[-400:] if r.returncode else ""))
    r = run("sync_metadata.py", "--check")
    check("name, author, version and addresses are the same in all files", r.returncode == 0, r.stdout.strip())
    import importlib
    import pkgutil

    import nobet as package
    names = [m.name for m in pkgutil.walk_packages(package.__path__, "nobet.") if not m.name.endswith("selftest")]
    check("every module of the package can be loaded", all(importlib.import_module(n) for n in names), f"{len(names)} modules")
    same = [os.path.basename(f) for f in glob.glob(os.path.join(ROOT, "study", "src", "homelist", "*.py")) if not f.endswith("__init__.py") and open(f, encoding="utf-8").read() == open(os.path.join(ROOT, "nobet", os.path.basename(f)), encoding="utf-8").read()]
    check("modules equal those of the experiments", len(same) == 7, ", ".join(sorted(same)))
    from nobet import ReadingList, example
    z = np.load(os.path.join(ROOT, "study", "results", "systems", "re1_ob.npz"))
    m, I = z["methods"].tolist().index("own points, 18 facts"), example()
    first = np.flatnonzero(z["first"])
    n = far = 0
    for p in first:
        for a, alpha in enumerate(z["alphas"]):
            L = ReadingList(float(alpha))
            for o in first:
                if o != p:
                    L.close(I[o])
            r = L.read(I[p].page)
            got = (sum(x.read for x in r), any(x.read and x.service == I[p].cause for x in r))
            n += 1
            far += got != (int(z["kind_lines"][p, m, a]), bool(z["kind_caught"][p, m, a]))
    check("lists of the public example equal the stored results", n > 100 and far == 0, f"{n - far} of {n}: every kind once new, five miss rates")
    r = run("-m", "pytest", "-q", "-p", "no:cacheprovider", "tests", "-k", "not printed_numbers", cwd=os.path.join(ROOT, "study"))
    check("unit tests of the experiments", r.returncode == 0, r.stdout.strip().split("\n")[-1])
    r = run("src/tables/recount.py", cwd=os.path.join(ROOT, "study"))
    check("printed numbers counted again with other code", r.returncode == 0, r.stdout.strip().split("\n")[-1])
    large = run("src/tables/recount_agent_large.py", cwd=os.path.join(ROOT, "study"))
    check("the test with two larger language models counted again from its public rows", large.returncode == 0 and ", 0 differ" in large.stdout, large.stdout.strip().split("\n")[-1] + large.stderr[-400:])
    late, cut = (run(f"src/tables/{f}.py", cwd=os.path.join(ROOT, "study")) for f in ("second_count_late", "fixed_misses"))
    check("the numbers added last counted a second way; who misses fewer causes than allowed has equal values at the cut", late.returncode == cut.returncode == 0 and ", 0 differ" in late.stdout and " pairs miss fewer, 0 of them" in cut.stdout,
          late.stdout.strip().split("\n")[-1] + "; " + cut.stdout.split(",")[0] + (late.stderr + cut.stderr)[-500:])
    if r.returncode:
        print("\n".join(x for x in r.stdout.split("\n") if x.startswith("FAIL")))
    with tempfile.TemporaryDirectory() as d:
        r = run("export_nobet_tables.py", "--out", d)
        check("tables", r.returncode == 0 and os.path.getsize(os.path.join(d, "tables.md")) > 300, r.stdout.strip())
        same = open(os.path.join(d, "tables.md"), encoding="utf-8").read() == open(os.path.join(ROOT, "results_nobet", "tables", "tables.md"), encoding="utf-8").read()
        check("tables equal the stored ones", same)
        r = run("plot_nobet_figures.py", "--out", d)
        check("figures", r.returncode == 0, f"{sum(f.endswith('.pdf') for f in os.listdir(d))} drawn" + (r.stdout[-600:] if r.returncode else ""))
    print(f"{sum(DONE)} of {len(DONE)} checks passed")
    return 0 if all(DONE) else 1


if __name__ == "__main__":
    sys.exit(main())
