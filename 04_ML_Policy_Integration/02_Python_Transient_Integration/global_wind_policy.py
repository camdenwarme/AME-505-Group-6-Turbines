from pathlib import Path
import sys,json,hashlib
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from export_actors import load,act,SRC
ANGLES=np.arange(255.,286.,5.)
class GlobalWindPolicy:
 """One six-turbine controller,42 frozen actors,global-direction gating."""
 def __init__(self,bundle=None):
  self.rule='adjacent'
  if bundle is None:self.models={(int(a),i):load(SRC/f'yaw{int(a)}/models/actor_agent{i}.pt') for a in ANGLES for i in range(6)}
  else:
   self.models={}
   with np.load(bundle) as z:
    assert np.array_equal(z['expert_angles'],ANGLES)
    for a in ANGLES:
     for i in range(6):
      prefix=f'yaw{int(a)}_agent{i}_';self.models[int(a),i]={k[len(prefix):]:z[k].copy() for k in z.files if k.startswith(prefix)}
 def weights(self,direction):
  theta=float(np.clip(direction,ANGLES[0],ANGLES[-1]));w=np.zeros(7)
  hi=int(np.searchsorted(ANGLES,theta,side='right'));lo=max(0,min(hi-1,6));hi=min(hi,6)
  if hi==lo:w[lo]=1
  else:
   f=(theta-ANGLES[lo])/(ANGLES[hi]-ANGLES[lo]);w[lo]=1-f;w[hi]=f
  return w
 def predict(self,obs,direction):
  obs=np.asarray(obs,dtype=np.float32);assert obs.shape==(6,11)
  assert np.allclose(obs[:,4],direction,atol=2e-5)
  raw=np.array([[act(self.models[int(a),i],obs[i]) for i in range(6)] for a in ANGLES]);w=self.weights(direction)
  return w@raw,w,raw
 def export(self,path):
  entries={}
  for (angle,i),model in self.models.items():
   for k,value in model.items():entries[f'yaw{angle}_agent{i}_{k}']=value
  entries['expert_angles']=ANGLES;np.savez_compressed(path,**entries)
def checks():
 policy=GlobalWindPolicy();obs=np.zeros((6,11),np.float32);obs[:,0]=8;obs[:,3]=8;obs[:,5:]=260;obs[:,1]=260
 for a in ANGLES:
  obs[:,4]=a;y,w,raw=policy.predict(obs,a);i=int((a-255)/5);assert np.allclose(y,raw[i],atol=1e-10) and w[i]==1 and np.count_nonzero(w)==1
 for a in [250,257.5,262.3,270.1,282.7,290]:
  obs[:,4]=a;y,w,raw=policy.predict(obs,a);assert np.isclose(sum(w),1) and np.all(w>=0) and np.count_nonzero(w)<=2
  assert np.allclose(y,sum(w[j]*raw[j] for j in range(7)),atol=1e-12)
 return {'loaded_experts':7,'actors':42,'all7_endpoint_checks':True,'global_direction_gating_checks':True,'blend':'actor actions,not model weights'}
if __name__=='__main__':print(json.dumps(checks(),indent=2))
