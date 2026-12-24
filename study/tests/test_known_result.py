"""Repeats small known results of our experiments from the stored alarms and result files, and looks after the package itself."""
import csv
import glob
import hashlib
import os
import re
import subprocess
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def table():
    return {r["file"]: r for r in csv.DictReader(open(os.path.join(ROOT, "data", "alarm_files.csv"), encoding="utf-8"))}


def test_lists_of_a_small_system_come_out_again(tmp_path):
    """the final program on one system, every kind once new: lines and catches of every method and miss rate equal the stored ones"""
    f = os.path.join(ROOT, "data", "alarms", "market1.bin")
    env = dict(os.environ, PYTHONPATH=os.path.join(ROOT, "src"))
    subprocess.run([sys.executable, "-B", os.path.join(ROOT, "src", "study", "run_final.py"), "--files", f, "--shas", table()["alarms/market1.bin"]["sha256"], "--raw", os.path.join(ROOT, "data", "scores", "second_test.bin"),
                    "--parts", "kind", "--jobs", "1", "--out", str(tmp_path)], check=True, capture_output=True, env=env)
    new, old = np.load(tmp_path / "market1.npz"), np.load(os.path.join(ROOT, "results", "systems", "market1.npz"))
    m = [old["methods"].tolist().index(x) for x in new["methods"].tolist()]
    assert np.array_equal(new["kind_lines"], old["kind_lines"][:, m]) and np.array_equal(new["kind_caught"], old["kind_caught"][:, m])


def test_the_printed_numbers_come_out_again():
    r = subprocess.run([sys.executable, "-B", os.path.join(ROOT, "src", "tables", "recount.py"), "--draws", "500"], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-3500:] + r.stderr[-1000:]


def test_the_alarm_rule_on_a_made_up_recording():
    """a jump of a steady signal raises one alarm with its third sample; the deviation is never smaller than a twentieth of the usual level, so the jump must be large"""
    from homelist.alarms import NEVER, alarms, robust_z
    rng = np.random.default_rng(3)
    x = 100 + rng.normal(0, 1, 900)
    x[600:] += 140
    a = [e for e in alarms(robust_z(x)) if e["at"][3] != NEVER]
    assert len(a) == 1 and a[0]["at"][0] == 602 and a[0]["rose"] == 1 and not [e for e in alarms(robust_z(x[:600])) if e["at"][1] != NEVER]


def test_a_stopped_service():
    from rcaeval import gone
    t = np.arange(-300, 300)
    x = np.ones(600)
    x[320:] = np.nan
    assert gone(x, np.ones(600, bool), t) == [349] and gone(np.ones(600), np.ones(600, bool), t) == []


def test_scores_prefer_the_disturbed_service():
    from rawscores import service_scores
    rng = np.random.default_rng(5)
    d = pd.DataFrame({"time": np.arange(1200), "a_latency-90": rng.normal(10, 1, 1200), "b_latency-90": rng.normal(10, 1, 1200), "a_cpu": rng.normal(5, 1, 1200), "b_cpu": rng.normal(5, 1, 1200)})
    d.loc[d.time >= 1000, "b_latency-90"] += 30
    s = service_scores(d, 1000, 1060)
    assert all(max(s[m], key=s[m].get) == "b" for m in ("BARO", "N-Sigma", "CIE"))


def test_every_file_is_the_one_that_was_written():
    m = os.path.join(ROOT, "MANIFEST.tsv")
    if not os.path.isfile(m):                                            # inside the notebook only a part of the package lies there
        return
    for line in open(m, encoding="utf-8").read().splitlines()[1:]:
        size, sha, name = line.split("\t")
        b = open(os.path.join(ROOT, name), "rb").read()
        assert len(b) == int(size) and hashlib.sha256(b).hexdigest() == sha, name


def test_no_private_paths_or_addresses():
    bad = re.compile(r"/ho" + r"me/\w+|/ro" + r"ot/|\bhf_[A-Za-z0-9]{20,}|\bghp_\w{20,}|\bsk-[A-Za-z0-9]{20,}|[\w.+-]+@(?!udc\.edu|example\.(?:com|org|net)\b)[\w-]+\.(?:com|org|net|edu)\b")
    for p in glob.glob(os.path.join(ROOT, "**", "*"), recursive=True):
        if os.path.isfile(p) and p.endswith((".py", ".md", ".csv", ".json", ".tsv", ".txt", ".cff")):
            m = bad.search(open(p, encoding="utf-8").read())
            assert m is None, (os.path.relpath(p, ROOT), m.group(0))
