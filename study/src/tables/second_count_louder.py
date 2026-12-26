"""Second program for the pages whose fault lies on a link: our list written again from its formulas; only the facts of the lines come from the design step's loader."""
import sys, time
import numpy as np
import os; sys.path[:0]=[os.path.dirname(os.path.abspath(__file__))]
import hashlib
TOP = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
sys.path[:0]=[f"{TOP}/src/study",f"{TOP}/src"]
import data as D
files,raw=[f"{TOP}/data/alarms/{x}.bin" for x in ("a25","bank","isp","market1","market2")],[f"{TOP}/data/scores/{x}.bin" for x in ("second_test","a25")]
S=D.load({f:hashlib.sha256(open(f,"rb").read()).hexdigest() for f in files},raw)
scale=np.array([.993,.394,.686,1.416,1.385,.790,.891,.490,.611]); w0=np.zeros(27); w0[:9]=scale; w0[6]=0
def soft(X,w):
    v=X@w; e=np.exp(v-v.max()); return e/e.sum()
def support(closed,new):
    """closed: list of (X, row of the cause); new: X of the new page; support of every line of the new page. A Newton step that would raise F is halved."""
    out=[]; w=w0.copy()
    for s in range(len(new)):
        E=closed+[(new,s)]
        F=lambda w: sum(-np.log(soft(X,w)[c]) for X,c in E)+1.5*((w-w0)**2).sum()
        f=F(w)
        for _ in range(100):
            g=3*(w-w0); A=3*np.eye(27); parts=[]
            for X,c in E:
                p=soft(X,w); m=p@X; Ak=(X*p[:,None]).T @ X-np.outer(m,m); parts.append((X,c,m-X[c],Ak)); g=g+m-X[c]; A=A+Ak
            if np.abs(g).max()<1e-7: break
            d=np.linalg.solve(A,g); step=1.0
            while F(w-step*d)>f+1e-12 and step>1e-8: step/=2
            w=w-step*d; f=F(w)
        assert np.abs(g).max()<1e-5
        T=[soft(X,w+np.linalg.solve(A-Ak,gk))[c] for X,c,gk,Ak in parts]
        out.append(sum(t<=T[-1]+1e-9 for t in T)/len(T))
    return np.array(out)
t0=time.time()
for key in ("a25","isp"):
    s=S[key]; P=[np.flatnonzero(s.page==i) for i in range(s.n)]
    ex=[(s.fact[r],int(np.flatnonzero(s.cause[r])[0])) for r in P]
    n=either=louder=0
    for i in range(s.n):
        if s.at_fault[P[i]].sum()<2: continue
        old=[j for j in range(s.n) if s.when[j]+1200<s.when[i]]
        first={}
        for j in sorted(old,key=lambda j:(s.when[j],j)): first.setdefault(s.kind[j],j)
        if len(first)<9: continue
        new=s.fact[P[i]]
        on=(support([ex[j] for j in first.values()],new)>0.1+1e-9)|(support([ex[j] for j in old],new)>0.1+1e-9)
        n+=1; either+=int(on[s.at_fault[P[i]]].any()); louder+=int(on[s.cause[P[i]]].any())
    print(key,"pages",n,"either end on the lists",either,"louder end",louder,round(time.time()-t0),"s",flush=True)
