import glob, json, numpy as np, pandas as pd
from pathlib import Path
R=Path('../results/episodes')
wrap=lambda x:(x+180)%360-180
files=sorted(R.glob('*/*/*.csv.gz'))
print('files',len(files), pd.Series([f.name for f in files]).value_counts().to_dict())
nan=0;inv=0;rows=0;bad=0;fwd=[];lens=set();nonfinite_cols={}
W={}
P=[]
for f in files:
    d=pd.read_csv(f); rows+=len(d); lens.add(len(d))
    c=d.isna().sum()
    for k,v in c[c>0].items(): nonfinite_cols[k]=nonfinite_cols.get(k,0)+int(v)
    inv+=int(sum((~d[f'turbine{i}_sensor_valid'].astype(bool)).sum() for i in range(6)))
    fwd.append(min(d[f'turbine{i}_sensor_forward_m_s'].min() for i in range(6)))
    if f.name in('policy.csv.gz','tracker.csv.gz'): W[(f.parent.parent.name,f.parent.name,f.name[:-7])]=d
print('rows',rows,'lens',lens,'nan',nonfinite_cols,'invalid sensor',inv,'min forward',min(fwd))
# winds in dynamic
for m in ('linear','gust','sine'):
    x=pd.concat([d.assign(s=k[1]) for k,d in W.items() if k[0]==m and k[2]=='policy'])
    v,t=x.ambient_wind_speed_m_s,x.ambient_wind_direction_deg
    print(m,len(x),'speed mean/sd/min/max',v.mean().round(2),v.std().round(2),v.min().round(2),v.max().round(2),'dir',t.mean().round(2),t.std().round(2),t.min().round(2),t.max().round(2),'corr',np.corrcoef(v,t)[0,1].round(3),
      'within .5 of 8:',((v-8).abs()<=.5).mean().round(3),'within 1 deg of specialist',((t/5-(t/5).round()).abs()*5<=1).mean().round(3))
    print('   bins',np.round(np.histogram(t,np.arange(255,286,5))[0]/len(t)*100,1), 'speed bins',np.round(np.histogram(v,[6,7,8,9,10.0001])[0]/len(v)*100,1))
# constant 8/270
for v in (6,8,10):
  for ctl in('tracker','policy'):
    d=W[('constant',f'{v}mps_270deg',ctl)].iloc[100:]
    print(v,ctl,'local',[round(d[f'turbine{i}_local_wind_speed_m_s'].mean(),2) for i in range(6)],'P',[round(d[f'turbine{i}_power_w'].mean()/1e6,2) for i in range(6)],'offset',[round(wrap(d.ambient_wind_direction_deg-d[f'turbine{i}_heading_deg']).mean(),1) for i in range(6)])
# offsets per direction at 8
for a in(255,260,265,270,275,280,285):
    d=W[('constant',f'8mps_{a}deg','policy')].iloc[100:]
    print(a,'cmd offset heading-wind',[round(wrap(d[f'turbine{i}_heading_deg']-d.ambient_wind_direction_deg).mean(),1) for i in range(6)])
# local extremes across all dynamic
x=pd.concat([d for k,d in W.items() if k[0]!='constant'])
for i in range(6): print(i,'local v',x[f'turbine{i}_local_wind_speed_m_s'].describe()[['mean','std','min','max']].round(2).to_dict(),'localdir-amb',wrap(x[f'turbine{i}_local_wind_direction_deg']-x.ambient_wind_direction_deg).describe()[['mean','std','min','max']].round(2).to_dict())
