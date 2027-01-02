"""Loads the systems for the checks of plans/PLAN_UPG.md, with the study programs of this archive unchanged.
Seen systems and the two shops of the last test come from data/. AIOps 2026 (net26) names no licence, so no alarm file of it lies here: set NOBET_NET26 to a folder
with your own net26*.bin (trimmed alarm files) and raw.bin (scores), made as ../../README.md describes, to run all twenty systems. Without it, nineteen run.
Output goes to NOBET_OUT (default: out/checks_upg, not under version control). With AIOps 2026 files, output files hold its names: keep them to yourself."""
import glob, hashlib, os, sys
sys.dont_write_bytecode = True
STUDY = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(STUDY, "src"))
sys.path.insert(0, os.path.join(STUDY, "src", "study"))
import data as D
import run_final as R
from homelist.facts import PULL
NOB = os.path.join(STUDY, "data")
NET26 = os.environ.get("NOBET_NET26", "")
OUT = os.path.abspath(os.environ.get("NOBET_OUT", os.path.join(STUDY, "out", "checks_upg")))
sha = lambda f: hashlib.sha256(open(f, "rb").read()).hexdigest()


def load(group="all", wait=60):
    out = {}
    if group in ("all", "seen"):
        files = [f for f in sorted(glob.glob(f"{NOB}/alarms/*.bin")) if not f.endswith(("rca100.bin", "sock23.bin"))]
        raw = [f for f in sorted(glob.glob(f"{NOB}/scores/*.bin")) if not f.endswith("last_test.bin")]
        out |= D.load({f: sha(f) for f in files}, raw, wait=wait)
    if group in ("all", "last"):
        files = [f"{NOB}/alarms/rca100.bin", f"{NOB}/alarms/sock23.bin"]
        raw = [f"{NOB}/scores/last_test.bin"]
        if NET26:
            files += glob.glob(os.path.join(NET26, "net26*.bin"))
            raw += [os.path.join(NET26, "raw.bin")]
        files = sorted(files, key=os.path.basename)
        out |= D.load({f: sha(f) for f in files}, raw, wait=wait)
    return out
