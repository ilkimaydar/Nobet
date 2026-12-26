"""How often is a fault on a link caught only by its quieter end? The stored facts, the design step's functions, only the pages with two ends at fault."""
import sys, json, time, contextlib, io
import numpy as np
import os; sys.path[:0]=[os.path.dirname(os.path.abspath(__file__))]
import hashlib
TOP = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
sys.path[:0]=[f"{TOP}/src/study",f"{TOP}/src"]
import run_final as RF
D=RF.D
files,raw=[f"{TOP}/data/alarms/{x}.bin" for x in ("a25","bank","isp","market1","market2")],[f"{TOP}/data/scores/{x}.bin" for x in ("second_test","a25")]
S=D.load({f:hashlib.sha256(open(f,"rb").read()).hexdigest() for f in files},raw)
t0=time.time()
for key in ("a25","isp"):
    s=S[key]
    RF.S={key:s}
    ends=np.bincount(s.page[s.at_fault],minlength=s.n)
    out={"kind":[0,0,0,0],"time":[0,0,0,0]}
    for i in np.flatnonzero(ends>1):
        new=s.page==i
        def ch(pages):
            u,_=RF.units(s,pages); return RF.chances(u,D.START,RF.PULL,s.fact[new])
        first=np.zeros(s.n,bool); first[RF.firsts(s,np.arange(s.n))]=True
        cause,fault=s.cause[new],s.at_fault[new]
        if first[i]:
            on=ch(RF.firsts(s,np.flatnonzero(s.kind!=s.kind[i])))>0.10+RF.TIE
            o=out["kind"]; o[0]+=1; o[1]+=int(on[fault].any()); o[2]+=int(on[cause].any())
        old=np.flatnonzero(s.when+RF.DELAY<s.when[i])
        if len(old) and len(np.unique(s.kind[old]))>=9:
            on=(ch(RF.firsts(s,old))>0.10+RF.TIE)|(ch(old)>0.10+RF.TIE)
            o=out["time"]; o[0]+=1; o[1]+=int(on[fault].any()); o[2]+=int(on[cause].any())
    print(key,{k:dict(pages=v[0],either=v[1],louder=v[2]) for k,v in out.items()},round(time.time()-t0,1),"s")
