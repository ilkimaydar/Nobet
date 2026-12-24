"""Keeps, of an alarm file, the alarms that can matter for the page of each incident (600 s before to 120 s after it). Same format, same results, a smaller file.
python3 trim.py IN OUT"""
import hashlib
import io
import lzma
import sys
import numpy as np
import data as D
from homelist.recordings import Alarms, first_alarm

src, dst = sys.argv[1:3]
raw = open(src, "rb").read()
z = np.load(io.BytesIO(lzma.decompress(raw)))
a = Alarms.load(src, hashlib.sha256(raw).hexdigest())
key, keep, at, page = D.key_of(a.cases), np.zeros(len(z["case"]), dtype=bool), z["s0"].astype(int), z["s1"].astype(int)
for k in sorted(set(key) - {""}):
    if k.split()[-1] in D.ENTRY:
        q = first_alarm(a, np.flatnonzero(key == k), D.ENTRY[k.split()[-1]])
        t = np.full(len(a.cases), 10 ** 6)
        t[q.case] = q.time
        keep |= (at >= t[z["case"]] - 600) & (at <= t[z["case"]] + 120) | (page == t[z["case"]])              # the alarm that asks may have begun earlier
out = {f: z[f][keep] if len(z[f]) == len(keep) and f not in ("cases", "services", "kinds") else z[f] for f in z.files}
b = io.BytesIO()
np.savez(b, **out)
b = lzma.compress(b.getvalue(), preset=9 | lzma.PRESET_EXTREME)
open(dst, "wb").write(b)
print(src.split("/")[-1], len(keep), "alarms, kept", int(keep.sum()), "bytes", len(b), hashlib.sha256(raw).hexdigest(), "->", hashlib.sha256(b).hexdigest())
