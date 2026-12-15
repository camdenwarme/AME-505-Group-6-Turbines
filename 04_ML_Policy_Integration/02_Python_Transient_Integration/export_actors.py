from pathlib import Path
import zipfile,pickle,io,collections,json,hashlib
import numpy as np
from scipy.io import savemat
ROOT=Path(__file__).resolve().parents[2]
SRC=ROOT/'Camden_Working_Policy_Review/camden_working_policy/working_policy'
OUT=ROOT/'Transient_Policy_Comparison'
def rebuild(storage,offset,size,stride,*args):
 return np.lib.stride_tricks.as_strided(storage[offset:],shape=size,strides=tuple(s*4 for s in stride)).copy()
class Reader(pickle.Unpickler):
 def find_class(self,module,name):
  allowed={('collections','OrderedDict'):collections.OrderedDict,('torch._utils','_rebuild_tensor_v2'):rebuild,('torch','FloatStorage'):'float32'}
  if (module,name) not in allowed:raise ValueError((module,name))
  return allowed[module,name]
 def persistent_load(self,pid):
  kind,dtype,key,device,n=pid
  assert kind=='storage' and dtype=='float32'
  a=np.frombuffer(self.archive.read(self.prefix+'data/'+key),dtype='<f4')
  assert a.size==n
  return a
def load(path):
 with zipfile.ZipFile(path) as z:
  entry=next(n for n in z.namelist() if n.endswith('data.pkl'))
  r=Reader(io.BytesIO(z.read(entry)));r.archive=z;r.prefix=entry[:-8];return r.load()
def norm(x,w,b):return (x-x.mean())/np.sqrt(x.var()+np.float32(1e-5))*w+b
def act(w,x):
 x=norm(x,w['base.feature_norm.weight'],w['base.feature_norm.bias'])
 for pref in ['base.mlp.fc1','base.mlp.fc2.0']:
  x=np.maximum(w[pref+'.0.weight']@x+w[pref+'.0.bias'],0)
  x=norm(x,w[pref+'.2.weight'],w[pref+'.2.bias'])
 mu=w['act.action_out.fc_mean.weight']@x+w['act.action_out.fc_mean.bias']
 return float(6*np.tanh(mu[0]/6))
if __name__=='__main__':
 allw=np.empty((7,6),dtype=object);fingerprints=[];checks=[]
 for j,angle in enumerate(range(255,286,5)):
  cfg=json.loads((SRC/f'yaw{angle}/config.json').read_text())
  assert cfg['hidden_size']==64 and cfg['layer_N']==1 and cfg['enable_feature_normalization']
  for i in range(6):
   path=SRC/f'yaw{angle}/models/actor_agent{i}.pt';w=load(path)
   allw[j,i]={k.replace('.','_'):v for k,v in w.items()}
   obs=np.array([8,260,0,8,260,*([260]*6)],np.float32)
   checks.append([angle,i,*obs,act(w,obs)])
   fingerprints.append({'angle':angle,'actor':i,'sha256':hashlib.sha256(path.read_bytes()).hexdigest()})
 savemat(OUT/'actors.mat',{'actors':allw,'angles':np.arange(255,286,5),'checks':np.array(checks)},long_field_names=True)
 (OUT/'actor_hashes.json').write_text(json.dumps(fingerprints,indent=2))
 print('Exported42 actors, range of sample actions:',min(x[-1] for x in checks),max(x[-1] for x in checks))
