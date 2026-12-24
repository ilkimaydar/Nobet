"""Where the input files stand in this package."""
import os
HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "..", "data")
A = [os.path.join(DATA, "alarms", f + ".bin") for f in ("rcaeval", "openrca2_inesc_1", "openrca2_inesc_2", "a25", "bank", "isp", "market1", "market2")]
S = [os.path.join(DATA, "scores", f + ".bin") for f in ("development", "a25", "second_test")]
ELSEWHERE = os.path.join(HERE, "..", "study", "elsewhere.json")
