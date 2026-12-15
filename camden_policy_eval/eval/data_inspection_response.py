import numpy as np, pandas as pd, json
from pathlib import Path
R=Path('../results/episodes'); wrap=lambda x:(x+180)%360-180
p=pd.read_csv(R/'constant/8mps_270deg/policy.csv.gz'); t=pd.read_csv(R/'constant/8mps_270deg/tracker.csv.gz')
for i in range(6):
    print('T',i+1,'yaw',wrap(p.ambient_wind_direction_deg-p[f'turbine{i}_heading_deg']).iloc[[0,1,2,3,4,5,8,20,40,200]].round(1).tolist())
for i in (2,3,4,5):
    x=p[f'turbine{i}_power_w'].values/1e6; a,b=x[:6].mean(),x[150:].mean()
    print('T',i+1,'start',a.round(3),'end',b.round(3),'10/50/90% tick',[int(np.argmax((x-a)/(b-a)>=q)) for q in(.1,.5,.9)], x[[0,5,10,15,16,17,18,20,25,30,35,40,50,60,80,100,200]].round(2).tolist())
f=p.farm_power_w.values/1e6; print('farm',f[[0,2,10,20,30,40,60,80,100,150,200]].round(2).tolist()); end=f[150:].mean()
print('farm within 2% of steady from tick', int(np.max(np.where(np.abs(f/end-1)>.02)[0]))+1)
ft=t.farm_power_w.values/1e6; print('tracker farm',ft[[0,20,100,200]].round(3))
e=t[[f'turbine{i}_energy_j' for i in range(6)]].iloc[-1].values; print('tracker share %',(e/e.sum()*100).round(1), 'policy share',(lambda q:(q/q.sum()*100).round(1))(p[[f'turbine{i}_energy_j' for i in range(6)]].iloc[-1].values))
# aggregate transient for all 8 m/s directions
for a in range(255,286,5):
    q=pd.read_csv(R/f'constant/8mps_{a}deg/policy.csv.gz').farm_power_w.values; e=q[150:].mean(); w=np.where(np.abs(q/e-1)>.02)[0]
    print(a,'settle s',(w.max()+1)*4 if len(w) else 0, 'start/steady',(q[0]/e).round(3))
# correlations, dynamic, both controllers
rows=[]
for m in('linear','gust','sine'):
    for d in sorted((R/m).iterdir()):
        rows.append(pd.read_csv(d/'tracker.csv.gz').iloc[1:])
x=pd.concat(rows)
print('n',len(x))
print('corr farm P ~ U',np.corrcoef(x.farm_power_w,x.ambient_wind_speed_m_s)[0,1].round(3),'~U^3',np.corrcoef(x.farm_power_w,x.ambient_wind_speed_m_s**3)[0,1].round(3),'~|dir-270|',np.corrcoef(x.farm_power_w,(x.ambient_wind_direction_deg-270).abs())[0,1].round(3))
for i in range(6): print(i+1,'P~local v',np.corrcoef(x[f'turbine{i}_power_w'],x[f'turbine{i}_local_wind_speed_m_s'])[0,1].round(3),'P~amb',np.corrcoef(x[f'turbine{i}_power_w'],x.ambient_wind_speed_m_s)[0,1].round(3),'heading~dir',np.corrcoef(x[f'turbine{i}_heading_deg'],x.ambient_wind_direction_deg)[0,1].round(3))
e=np.array([x[f'turbine{i}_power_w'].mean() for i in range(6)]); print('dynamic tracker share',(e/e.sum()*100).round(1))
pr=pd.concat([pd.read_csv(d/'policy.csv.gz').iloc[1:] for m in('linear','gust','sine') for d in sorted((R/m).iterdir())])
off=pd.concat([wrap(pr[f'turbine{i}_heading_deg']-pr.ambient_wind_direction_deg).abs() for i in range(6)]); print('policy |offset| max, 99%',off.max().round(1),off.quantile(.99).round(1), 'share of local yaw>75', np.mean([ (pr[f'turbine{i}_yaw_deg'].abs()>75).mean() for i in range(6)]), 'max local yaw', max(pr[f'turbine{i}_yaw_deg'].abs().max() for i in range(6)))
rt=pd.concat([pr[f'turbine{i}_applied_rate_deg_s'].abs() for i in range(6)]); print('rate sat share',(rt>=5.999).mean().round(4))
# raw scales and LayerNorm effect
b=np.array([8,270,0,8,270]+[270]*6,float); ln=lambda v:(v-v.mean())/np.sqrt(v.var()+1e-5)
print('raw mean/sd',b.mean(),b.std(),ln(b).round(3)); c=b.copy(); c[[0,3]]=10; print('U 8->10 max change',np.abs(ln(c)-ln(b)).max().round(4)); c=b.copy(); c[[1,4]]=275;c[5:]=275; print('dir 270->275 aligned max change',np.abs(ln(c)-ln(b)).max().round(4)); c=b.copy(); c[2]=15; print('yaw 0->15',np.abs(ln(c)-ln(b)).max().round(4))
