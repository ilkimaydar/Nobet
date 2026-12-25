"""Each kind is once the new one and all others are closed (last test, miss rate 0.10). Which methods miss as many causes as the proof of Theorem 1 allows, and do all others have equal values at the cut?
The causes are counted from the stored results. The equal values are looked up in the alarms and scores of the last test, for the 41 fixed rules and rankers.
Runs in the folder of the manuscript and, as src/tables/fixed_misses.py, in the public archive. The archive holds no alarms of AIOps 2026, because their source names no license, so there the look-up covers the two shops.
python3 -B fixed_misses.py   (4 s)"""
import glob, hashlib, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.path.abspath("scripts")
TOP = os.path.abspath(f"{HERE}/../..")                                                                         # the public archive: src/tables, src/study, results/systems, data
if os.path.isdir(f"{TOP}/results/systems"):
    LAST, RAW = f"{TOP}/results/systems", f"{TOP}/data/scores/last_test.bin"
    F = [f for f in (f"{TOP}/data/alarms/{k}.bin" for k in ("rca100", "sock23")) if os.path.exists(f)]
    sys.path[:0] = [f"{TOP}/src/study", f"{TOP}/src"]
else:
    LEAD = os.path.abspath(f"{HERE}/../../../lead")
    LAST, RAW = os.path.abspath(f"{HERE}/../results/last"), f"{LEAD}/study_final/sealed/trimmed/raw.bin"
    F = [f for f in sorted(glob.glob(f"{LEAD}/study_final/sealed/trimmed/*.bin")) if f != RAW]
    sys.path[:0] = [f"{LEAD}/study_final", f"{LEAD}/homelist3_pkg"]
import data as D                                                                                               # the loader of the last test
S = D.load({f: hashlib.sha256(open(f, "rb").read()).hexdigest() for f in F}, [RAW])
hit = n = UNSEEN = 0
FEWER, ODD, TOTAL = [], [], {}
for k in ("net26", "rca100", "sock23"):
    with np.load(f"{LAST}/{k}.npz", allow_pickle=True) as z:
        first, names = z["first"].astype(bool), [str(x) for x in z["methods"]]
        c = z["kind_caught"][first][:, :, int(np.argmin(np.abs(z["alphas"] - 0.10)))].astype(bool)
        assert k not in S or (z["case"].astype(str) == S[k].case.astype(str)).all(), "other pages"
    allowed, missed = int(0.10 * len(c) + 1e-9), (~c).sum(0)
    assert (missed <= allowed).all(), "Theorem 1 without its last step"
    value = np.sort(S[k].value[S[k].cause][first], axis=0) if k in S else None                                  # (kinds, fixed methods): value of the cause on the first page of every kind
    for name, m in zip(names, missed):
        n, hit = n + 1, hit + int(m == allowed)
        TOTAL[name] = TOTAL.get(name, 0) + int(m)
        if k not in S:
            UNSEEN += int(m < allowed)
        elif name in S[k].methods:
            v = value[:, S[k].methods.index(name)]
            if m != (v < v[allowed]).sum() or (v[allowed - 1] == v[allowed]) != (m < allowed):
                ODD.append((k, name, int(m)))                                                                  # must stay empty: fewer causes are missed if and only if values are equal at the cut
        elif m != allowed:
            ODD.append((k, name, int(m)))
        if m < allowed:
            FEWER.append((k, name, int(m)))
PART, MOST = hit / n, sum(v == max(TOTAL.values()) for v in TOTAL.values()) / len(TOTAL)
if __name__ == "__main__":
    print(f"{hit} of {n} pairs of method and system miss exactly as many as allowed, no pair more: {PART:.3f}")
    print(f"{sum(v == max(TOTAL.values()) for v in TOTAL.values())} of {len(TOTAL)} methods miss {max(TOTAL.values())} causes in all, the others {sorted(v for v in TOTAL.values() if v < max(TOTAL.values()))}")
    print(f"{len(FEWER)} pairs miss fewer, {len(ODD)} of them (or of the others) against the rule 'fewer if and only if values are equal at the cut'", ODD, *([f"; not looked up, no alarms here: {UNSEEN}"] if UNSEEN else []))
