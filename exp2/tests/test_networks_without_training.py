"""Without training the personal network of 79_boston_networks.py must say exactly what the scaled frozen network says: python exp2/tests/test_networks_without_training.py FOLDER (made by
fake_intensive_care.py)."""
# without training the personal network must say exactly what the scaled frozen network says
import os, sys, importlib.util
os.environ.update(EXP2_LIB=str(__import__('pathlib').Path(__file__).resolve().parents[1]/'scripts/lib'), EXP2_IN=sys.argv[1], EXP2_CHUNK='16')
import numpy as np
spec=importlib.util.spec_from_file_location("n",str(__import__('pathlib').Path(__file__).resolve().parents[1]/'scripts')+'/79_boston_networks.py'); N=importlib.util.module_from_spec(spec); spec.loader.exec_module(N)
torch=N.torch; N.device="cpu"; N.P,x,reading,N.total=N.people(); N.windows=torch.tensor(x); N.first=np.searchsorted(reading,np.arange(N.total+1)); N.models=[N.X.load(s,N.IN) for s in range(3)]
new=[i for i,d in enumerate(N.P) if d["who"]=="locked"]; pl=N.Place([N.P[i] for i in new[:50]])
pl.slope=np.array([3.,2.])
now,told,n=N.personal(new[50:],pl,[1e-12],[1]); w=0; u=0; c=0
for i in new[50:]:
    d=N.P[i]; v=(d["m"]-pl.mean)*pl.slope
    for own,mo in N.stages(d):
        a=now[0,d["first"]+mo]; w=max(w,np.nanmax(np.abs(a-v[mo]),initial=0)); u=max(u,np.abs(told[0,d["first"]+mo]-np.nansum(v[own],0)).max()); c+=len(mo)
print(n,"trainings;",c,"moments; largest difference of the value",w,"and of the sum",u)
