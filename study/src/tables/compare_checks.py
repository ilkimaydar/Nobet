"""Sets the files that a new run of the later checks has written against the stored ones.
Usage: python3 compare_checks.py FOLDER [FOLDER ...]      e.g. ../../out/checks_upg ../../out/checks_upg/tables
Every csv file of a folder is compared with the file of the same name in results/checks_upg, results/checks_ref2 or results/paper.
A run without the files of AIOps 2026 holds fewer systems and columns: then the stored rows of the systems that ran, and the columns that were made, are compared.
Processor times differ by machine and are left out, also where they stand in the tables made from them (upg_cost.csv, upg_scaling.csv, upg_numbers.csv).
In upg_faults.csv the stored types of fault are numbers, so that column is left out.
Per-page files of upg.py have no stored copy (they hold names of AIOps 2026): compare the tables that upg_tables.py makes of them."""
import csv
import os
import sys

STUDY = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
STORED = [os.path.join(STUDY, "results", d) for d in ("checks_upg", "checks_ref2", "paper")]
TIMES = ("seconds", "seconds_first", "seconds_second")
SKIPPED = {"upg_cost.csv": ("first_median", "first_max", "second_median", "second_max"), "upg_scaling.csv": ("n10", "n30", "n100", "n300"), "upg_faults.csv": ("fault",)}


def read(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def same(a, b):
    if a == b:
        return True
    try:
        return abs(float(a) - float(b)) <= 1e-9 * max(1.0, abs(float(b)))
    except ValueError:
        return False


def compare(new_path, old_path, name):
    new, old = read(new_path), read(old_path)
    if not new:
        return 0, []
    per_page = os.path.basename(os.path.dirname(old_path)).startswith("checks_")
    if "key" in new[0]:
        by = {r["key"]: r for r in old}
        pairs = [(r["key"], r, by.get(r["key"])) for r in new]
        pairs = [(k, a, b) for k, a, b in pairs if not (k.startswith("upg.time.") and k.endswith(("median", "max")))]
    else:
        if (per_page or name == "upg_cost.csv") and "system" in new[0]:
            ran = {r["system"] for r in new}
            old = [r for r in old if r["system"] in ran]
        if len(new) != len(old):
            return 1, [f"{name}: {len(new)} rows, stored {len(old)}"]
        pairs = [(i + 1, a, b) for i, (a, b) in enumerate(zip(new, old))]
    n, bad = 0, []
    for label, a, b in pairs:
        for column, value in a.items():
            if column in TIMES or column in SKIPPED.get(name, ()):
                continue
            n += 1
            if b is None or column not in b or not same(value, b[column]):
                bad.append(f"{name}, row {label}, {column}: {value!r}, stored {None if b is None else b.get(column)!r}")
    return n, bad


def main():
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    total, differ, files = 0, [], 0
    for folder in sys.argv[1:]:
        for name in sorted(os.listdir(folder)):
            if not name.endswith(".csv"):
                continue
            old = [os.path.join(d, name) for d in STORED if os.path.isfile(os.path.join(d, name))]
            if not old:
                print(f"no stored file: {name}")
                continue
            n, bad = compare(os.path.join(folder, name), old[0], name)
            files, total, differ = files + 1, total + n, differ + bad
            print(f"{'PASS' if not bad else 'FAIL'}  {name}: {n} values")
    for line in differ[:60]:
        print("  " + line)
    print(f"{files} files, {total} values compared, {len(differ)} differ")
    return 1 if differ or not files else 0


if __name__ == "__main__":
    sys.exit(main())
