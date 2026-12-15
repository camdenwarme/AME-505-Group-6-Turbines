import numpy as np, wind_models as w
for n in w.DYNAMIC:
    s=[getattr(w,n)(k) for k in range(60)]
    v=np.array([x.sample(np.arange(201)*4.)[0] for x in s]); d=np.array([x.sample(np.arange(201)*4.)[1] for x in s])
    print(n, v.min(), v.max(), v.mean(), d.min(), d.max(), np.abs(np.diff(d,axis=1)).max()/4)
