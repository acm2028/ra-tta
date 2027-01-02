"""Artificial intensive care patients with pulse windows, small networks, stored estimates: python exp2/tests/fake_intensive_care.py FOLDER, for 79, 80 and 81"""
import sys
from pathlib import Path
import numpy as np
sys.path[:0]=[str(__import__('pathlib').Path(__file__).resolve().parents[1]/'scripts/lib')]
import exp2lib as X, exp2method as M, exp2final as Z
torch=X.torch
D=Path(sys.argv[1]); r=np.random.default_rng(5); torch.manual_seed(0)
(D/"ratta_work/models").mkdir(parents=True,exist_ok=True)
cfg={"widths":[8,8,16],"kernel":7,"dropout":0.,"latent":16}
for s in range(3):
    e,h=X.Encoder(cfg),torch.nn.Linear(16,2)
    torch.save({"model_cfg":cfg,"state":{**{"encoder."+k:v for k,v in e.state_dict().items()},**{"head."+k:v for k,v in h.state_dict().items()},"y_mean":torch.tensor([115.,65.]),"y_sd":torch.tensor([20.,12.])}},D/f"ratta_work/models/vitaldb_reg_mixup_seed{s}.pt")
models=[X.load(s,str(D)) for s in range(3)]
def make(n,who,part="1_of_1",start=0):
    P=[]
    for i in range(n):
        k=int(r.integers(4,26)); t=np.cumsum(np.r_[0,r.uniform(6,60,k-1)]); t=t[t<1000]; k=len(t)
        lev=r.normal(118,18); y=np.round(np.c_[lev+np.cumsum(r.normal(0,4,k))+r.normal(0,4,k), np.zeros(k)]); y[:,1]=np.round(.45*y[:,0]+10+r.normal(0,3,k))
        x,idx=[],[]
        for a in range(k):
            for c in range(int(r.integers(0,4))):
                f=70+.5*(y[a,0]-118)+r.normal(0,3); s=np.arange(1250)/125*2*np.pi*f/60+r.uniform(0,6)
                w=np.sin(s)+(.5+.01*(y[a,0]-118))*np.sin(2*s+1)+.1*r.normal(size=1250); w=(w-w.mean())/w.std(); x.append(w.astype(np.float16)); idx.append(a)
        m=np.full((k,3,2),np.nan)
        if x:
            v=np.stack([np.zeros((len(x),1250),np.float32),np.array(x,np.float32)],1); q=X.read(models,v)
            for a in set(idx): m[a]=q[np.array(idx)==a].mean(0)
        P.append({"t":t,"y":y,"m":m,"x":np.array(x,np.float16).reshape(-1,1250),"reading":np.array(idx,int)})
    b=np.r_[0,np.cumsum([len(d["t"]) for d in P])]
    (D/"exp2_boston_windows").mkdir(exist_ok=True)
    np.savez_compressed(D/f"exp2_boston_windows/{who}_{part}.npz",place=np.arange(start,start+n),n=np.diff(b),clock=np.zeros(n),x=np.concatenate([d["x"] for d in P]),reading=np.concatenate([d["reading"]+a for d,a in zip(P,b)]),like=np.ones(sum(len(d["x"]) for d in P),np.float32),**{k:np.concatenate([d[k] for d in P]) for k in("t","y","m")})
    return P
U=make(40,"used"); A=make(45,"locked","1_of_2"); B=make(35,"locked","2_of_2",45)
L=A+B; (D/"exp2_boston").mkdir(exist_ok=True); (D/"exp2_boston_judged").mkdir(exist_ok=True)
for p,Q,s in ((1,A,0),(2,B,45)):
    np.savez_compressed(D/f"exp2_boston/people_{p}_of_2.npz",drawn=np.arange(s,s+len(Q)),n=np.array([len(d["t"]) for d in Q]),t=np.concatenate([d["t"] for d in Q]),y=np.concatenate([d["y"] for d in Q]),m=np.concatenate([d["m"] for d in Q]),art=np.full((sum(len(d["t"]) for d in Q),2),np.nan))
P=[{"t":d["t"],"y":d["y"]} for d in L]; V=[d["m"].mean(1) for d in L]
F=Z.settle("Boston",P[:50],V[:50],np.arange(50),level=False); np.savez(D/"exp2_boston_judged/frozen_boston.npz",**F); F=Z.Frozen(F)
S=[F.run(d,v,M.schedule("Boston",d["t"])[0]) for d,v in zip(P[50:],V[50:])]
np.savez_compressed(D/"exp2_boston_judged/estimates.npz",n=np.array([len(d["t"]) for d in P[50:]]),estimate=np.concatenate([s[0] for s in S]),half=np.concatenate([s[1] for s in S]),shown=np.concatenate([s[3] for s in S]))
print("done",len(U),len(L))
