"""Artificial people with the worn sensor for a test of 81_other_volunteers.py: python exp2/tests/fake_worn_arrays.py FOLDER, after fake_intensive_care.py. Nothing in here is real."""
import json, os, sys
from pathlib import Path
os.environ.setdefault("OMP_NUM_THREADS","4")
import numpy as np
sys.path.insert(0,str(__import__('pathlib').Path(__file__).resolve().parents[1]/'scripts/lib'))
import exp2lib as X, exp2method as M, exp2net as N, exp2raw as R
import torch
root=Path(sys.argv[1]); rng=np.random.default_rng(5)
for d in ("exp2_worn","exp2_change_final","exp2_24_hours","exp2_two_visits"): (root/d).mkdir(exist_ok=True)
models=[X.load(s,str(root)) for s in range(3)]; L=models[0][1].in_features
def group(n,kind,name):
    rows={k:[] for k in ("person","t","clock","phase","name","y","wave","windows","net","feature","rate")}; W={"x":[],"reading":[],"level":[]}; base=0
    ans=np.c_[rng.uniform(25,70,n),rng.integers(0,2,n),rng.uniform(20,40,n),rng.integers(0,2,n),rng.integers(0,2,n),rng.integers(0,2,n),rng.integers(1,7,n),rng.uniform(150,190,n),rng.uniform(50,100,n)].astype(float)
    for i in range(n):
        if kind=="day":
            t=np.r_[np.arange(7)*3.,60+np.arange(36)*35.+rng.uniform(0,5,36)]; ph=np.array(["initial"]*7+["ambulatory"]*36); nm=np.array(["Sitting arm lap","Sitting arm up","Sitting arm down","Supine 1","Supine 2","Standing arm down","Exercise"]+["Ambulatory"]*36)
        else:
            t=np.r_[np.arange(9)*3.,1500+np.arange(9)*3.]; ph=np.array(["initial"]*9+["return"]*9); nm=np.array((["Sitting arm lap","Sitting arm up","Sitting arm down","Supine 1","Supine 2","Supine 3","Standing 1","Standing 2","Standing 3"])*2)
        m=len(t); lev=rng.normal(0,14)+.3*(ans[i,0]-45); s=125+lev+np.cumsum(rng.normal(0,3,m))+rng.normal(0,5,m); s=np.clip(s,85,200)
        x=np.zeros((m,1250),np.float16); ph0=rng.uniform(0,6)
        g=np.arange(1250)/125
        for j in range(m): 
            f=1.1+.2*rng.random(); x[j]=np.sin(2*np.pi*f*g+ph0)+.5*np.sin(4*np.pi*f*g+ph0+s[j]/40)+rng.normal(0,.05,1250)
        ok=rng.random(m)>.06; o,z=R.look(models,x); net=o.astype(np.float32); feat=z.astype(np.float32); rate=rng.normal(70,8,m).astype(np.float32)
        net[~ok]=np.nan; feat[~ok]=np.nan; rate[~ok]=np.nan
        for k,v in (("person",np.full(m,i)),("t",t),("clock",(9+t/60)%24),("phase",ph.astype("U10")),("name",nm.astype("U24")),("y",np.c_[s,.6*s]),("wave",ok),("windows",ok.astype(int)),("net",net),("feature",feat),("rate",rate)): rows[k].append(v)
        W["x"].append(x[ok]); W["reading"].append(np.flatnonzero(ok).astype(np.int32)+base); W["level"].append(np.ones(ok.sum(),np.int32)); base+=m
    A={k:np.concatenate(v) for k,v in rows.items()}; W={k:np.concatenate(v) for k,v in W.items()}
    return A,W,ans,np.array([f"{name}{i:04d}" for i in range(n)])
A,W,a,p=group(70,"day","d"); np.savez(root/"exp2_worn/dev.npz",**A,answers=a,pid=p); np.savez(root/"exp2_worn/more.npz",**W)
P=M.worn(root/"exp2_worn/dev.npz"); n=sum(len(d["t"]) for d in P)
V=np.concatenate([.3*(d["y"]-d["y"].mean(0))+rng.normal(0,4,d["y"].shape) for d in P]); np.savez(root/"exp2_change_final/final.npz",A=V)
json.dump({"teach":p[:50].tolist(),"development":p.tolist(),"locked":[]},open(root/"exp2_worn/split.json","w"))
D=N.Data(P,root/"exp2_worn/dev.npz",root/"exp2_worn/more.npz","cpu",N.nets("cpu",str(root)))
packs=[]
start=M.Start(P,[d["y"] for d in P])
for s in range(3):
    st={k:v.clone() for k,v in D.nets[s].state_dict().items()}; st["w"]=torch.tensor(rng.normal(0,.02,(L+1,2)),dtype=torch.float32)
    F=[np.c_[D.f[D.base[i]:D.base[i+1],L*s:L*(s+1)],D.rate[D.base[i]:D.base[i+1]]/10] for i in range(len(P))]
    g=M.Start(P,F); packs.append({"state":st,"guess":{k:np.asarray(getattr(g,k)) for k in ("beta","at","sd","gamma","mean")},"size":np.array([10.,7.])})
torch.save(packs,root/"exp2_change_final/final_networks.pt")
for n_,kind,folder,name in ((60,"day","exp2_24_hours","l"),(110,"visits","exp2_two_visits","v")):
    A,W,a,p=group(n_,kind,name); np.savez(root/folder/"people.npz",**A,answers=a,pid=p); np.savez(root/folder/"windows.npz",**W)
print("made")
