"""Where the files of this archive stand, for the programs of the test with two larger language models (pages.py, check_pages.py, forecast_readers.py). It takes the place of a program of ours
that did the same in our folders. SETS: group of systems -> (alarm files, files of scores)."""
import hashlib
import os
import sys

import numpy as np

TOP = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
L, A, S = f"{TOP}/src/study", f"{TOP}/data/alarms", f"{TOP}/data/scores"
sys.path[:0] = [L, f"{TOP}/src"]
import data as D  # noqa: E402

asked = D.key_of
D.key_of = lambda cases: np.where(asked(cases) == "re3 ss", "", asked(cases))  # nine kinds, fewer than the ten that the study asks for
import run_final as R  # noqa: E402,F401

SETS = {"rcaeval": ([f"{A}/rcaeval.bin"], [f"{S}/development.bin"]),
        "dev": ([f"{A}/openrca2_inesc_1.bin", f"{A}/openrca2_inesc_2.bin"], [f"{S}/development.bin"]),
        "fresh": ([f"{A}/{x}.bin" for x in ("a25", "bank", "isp", "market1", "market2")], [f"{S}/a25.bin", f"{S}/second_test.bin"]),
        # AIOps 2026 is not contained; whoever has made its three alarm files and its scores with src/extraction/scores_too.py names them in these two variables, separated by commas
        "last": ([*filter(None, os.environ.get("NET26_ALARMS", "").split(",")), f"{A}/rca100.bin", f"{A}/sock23.bin"], [*filter(None, os.environ.get("NET26_SCORES", "").split(",")), f"{S}/last_test.bin"])}


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()
