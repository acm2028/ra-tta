"""The second calculation of 78_check_results.py, written from the formulas of the paper, against the model of exp2method.py on artificial people."""
import sys, importlib.util, time, os
os.environ["OMP_NUM_THREADS"]="1"
sys.path[:0]=[str(__import__('pathlib').Path(__file__).resolve().parents[1]/'scripts/lib')]
import numpy as np
import exp2lib as X, exp2method as M, exp2final as Z
spec=importlib.util.spec_from_file_location("chk",str(__import__('pathlib').Path(__file__).resolve().parents[1]/'scripts')+'/78_check_results.py'); C=importlib.util.module_from_spec(spec); spec.loader.exec_module(C)
r=np.random.default_rng(0)
worst=0
for case in range(12):
    n=int(r.integers(5,45)); t=np.sort(r.uniform(0,960,n)); t-=t[0]
    y=120+np.cumsum(r.normal(0,5,n)); m=110+.3*(y-120)+r.normal(0,6,n); m[r.random(n)<.15]=np.nan
    teach,judge=M.schedule("Boston",t); a,b=C.plan(t,60,most=40,hours=16); assert (a==teach).all() and (b==judge).all()
    th=X.torch.tensor(M.SURGERY[0],dtype=X.D64)+X.torch.tensor(r.normal(0,.15,14)); 
    q=M.Model([],None,th=th); pi=r.dirichlet(np.ones(120)*.3); q.pi=pi; q.mu=np.array([118.,112.])
    c,h,k=q.run(t,y,m,teach); bb=r.normal(0,.3,6)
    age=Z.age_of(t,teach,k); half=h*np.maximum(1,np.exp(M.line(k,age)@bb))
    s=time.time(); e,g=C.person((t,np.where(teach,y,np.nan),m,teach,th.numpy(),pi,q.mu,bb))
    worst=max(worst,np.abs(e-c).max(),np.abs(g-half).max()); print(n,teach.sum(),f"{np.abs(e-c).max():.1e} {np.abs(g-half).max():.1e} {time.time()-s:.2f}s")
    S=M.simple(y,teach,np.zeros(n)); S2=C.rules(y,teach); assert np.allclose(S,S2,equal_nan=True)
print(worst)
