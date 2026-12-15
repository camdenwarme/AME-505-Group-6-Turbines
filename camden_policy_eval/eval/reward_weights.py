import sys, numpy as np, json
from pathlib import Path
V13=Path(__file__).resolve().parents[1]/'camden_branch'/'camden_yaw270_gaussian_v13'
sys.path.insert(0,str(V13))
from delayed_reward_env import DelayedRewardEnv
c=json.load(open(V13/'yaw270_checkpoint'/'config.json'))
for a in (255,260,265,270,275,280,285):
    e=DelayedRewardEnv(episode_length=200,reward_wake_weight='gaussian',ghost_steps=33,dt=4.0,wind_speed=8.0,wind_direction=a,layout=c['layout_d'],rotor_diameter_m=130.0,wind_state_mode='local_all_headings',action_mode='yaw_target',upstream_distance_m=50.0)
    D=np.array(e.delay_matrix); P=e.farm.layout_d[:,:2]*130; r=np.deg2rad(a); fl=-np.array([np.sin(r),np.cos(r)]); cr=np.array([-fl[1],fl[0]])
    W=np.zeros((6,6))
    for i in range(6):
        for j in range(6):
            d=P[j]-P[i]
            if i!=j and d@fl>1e-6: W[i,j]=e._gaussian_weight(np.array([d@fl]),np.array([d@cr]),np.array([e._reference_ct[i]]),np.zeros(1))[0]
    print(a,'max delay',D.max(),'\n',D if a in(255,270) else '','\n',W.round(3)[:4])
print('ct',e._reference_ct,'spaces',e.observation_space[0].shape,e.share_observation_space[0].shape,'rated',e.farm.turbine_rated_power_w)
