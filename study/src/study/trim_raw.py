"""Raw scores of the opened systems for a small job: only the sources that have a line on the page, six digits, and the fusion made from all sources.
python3 trim_raw.py FILES RAW[,RAW] OUT"""
import hashlib, json, lzma, sys
import data as D
raw = {}
for f in sys.argv[2].split(","):
    raw |= json.loads(lzma.decompress(open(f, "rb").read()))
S, out = D.load({f: hashlib.sha256(open(f, "rb").read()).hexdigest() for f in sys.argv[1].split(",")}, sys.argv[2].split(","), least=1), {}
for s in S.values():
    for i, c in enumerate(s.case):
        if c not in raw or "entry" not in raw[c]:
            continue                                                                          # a page whose scores could not be computed
        here = set(s.source[s.page == i])
        out[str(c)] = {"entry": {w: {m: {n: float(f"{v:.6g}") for n, v in x.items() if n in here} for m, x in (*raw[c]["entry"][w].items(), ("fusion", D.fused(raw[c]["entry"][w])))} for w in D.SPANS}}
b = lzma.compress(json.dumps(out, separators=(",", ":")).encode(), preset=9)
open(sys.argv[3], "wb").write(b)
print(sys.argv[3], len(out), "pages", len(b), "bytes")
