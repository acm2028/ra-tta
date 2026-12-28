"""Artificial minutes.npz to test 03_pilot_policies.py. kind=informative: the model sees part of every BP change; kind=blind: it sees nothing."""
import sys
import numpy as np
kind, path, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
rng = np.random.default_rng(3)
names = ["pulse_rate","clarity","skew","kurtosis","harmonic2","harmonic3","delay_ms","delay_clarity","readable","clean"]
Y,P,Z,S,L=[],[],[],[],[]
for c in range(n):
    T=int(rng.integers(90,320)); base=rng.normal(115,14); vol=np.exp(rng.normal(0,.5))
    state=np.zeros(T); x=0; v=1
    for t in range(T):
        if rng.random()<.02: v=rng.choice([.4,1,4])
        x=.985*x+rng.normal(0,1.6*vol*v); state[t]=x
    s=base+state; d=.6*s+rng.normal(0,2,T)
    y=np.stack([s+rng.normal(0,1.5,T),d],1); y[rng.random(T)<.1]=np.nan
    seen=.5*state if kind=="informative" else np.zeros(T)
    p=np.stack([np.stack([112+rng.normal(0,6)+seen+rng.normal(0,3,T),65+.5*seen+rng.normal(0,2,T)],1) for _ in range(3)],1)
    z=rng.normal(0,1,(T,3,128)); z[:,:,0]+=seen[:,None]/6 if kind=="informative" else 0
    sig=rng.normal(0,1,(T,10)); sig[:,0]=70+rng.normal(0,5)+(.3*seen)+rng.normal(0,2,T); sig[:,6]=600-(1.0*seen)+rng.normal(0,6,T)
    Y.append(y);P.append(p);Z.append(z);S.append(sig);L.append(T)
np.savez(path,case=np.arange(n),group=np.array(["test"]*n),length=np.array(L),names=np.array(names),Y=np.concatenate(Y).astype("f4"),NY=np.zeros(sum(L),"i1"),P=np.concatenate(P).astype("f4"),Z=np.concatenate(Z).astype("f2"),S=np.concatenate(S).astype("f4"))
print(kind,n,sum(L))
