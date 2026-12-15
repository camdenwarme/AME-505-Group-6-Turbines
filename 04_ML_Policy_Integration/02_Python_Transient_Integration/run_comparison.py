from pathlib import Path
import sys,os,time,json,csv,argparse
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
from scipy.io import savemat
from numerics import Solver,BASE,ROOT,LAYOUT,wrap
from global_wind_policy import GlobalWindPolicy,ANGLES,checks
STEP_DT=.4;MAX_DT=.05;N=260;DURATION=104.
def observe(solver,head,direction):
 u,v=solver.sample(LAYOUT[:,0]-50,LAYOUT[:,1]);local=(270-np.rad2deg(np.arctan2(v,u)))%360
 return np.column_stack([np.hypot(u,v),local,wrap(local-head),np.full(6,8),np.full(6,direction),np.tile(head,(6,1))]).astype(np.float32)
def command(kind,policy,solver,head,direction):
 obs=observe(solver,head,direction)
 if kind=='fixed_horizontal':return obs,np.zeros(6),np.zeros(7),np.zeros((7,6)),np.zeros(6)
 a,w,raw=policy.predict(obs,direction);target=(direction+30*np.clip(a,-6,6))%360
 # Preserve original global-rule4s actuator response;do NOT divide by.4.
 rate=np.clip(wrap(target-head)/4,-6,6)
 return obs,a,w,raw,rate

def interval(solver,head,rates,direction,duration=.4):
 remaining=duration;maxmass=0.;maxcfl=0.;steps=0
 while remaining>1e-10:
  vmax=max(8.,float(np.max(np.abs(solver.u)))+float(np.max(np.abs(solver.v))))
  dt=min(MAX_DT,.42*min(solver.dx,solver.dy)/vmax,remaining)
  head=(head+rates*dt)%360;_,mass=solver.advance(head,dt,direction)
  maxmass=max(maxmass,mass);maxcfl=max(maxcfl,dt*vmax/min(solver.dx,solver.dy));steps+=1;remaining-=dt
 return head,maxmass,maxcfl,steps

def checkpoint(path,solver,head,**meta):
 pending=path.with_name(path.stem+'_pending.npz');np.savez_compressed(pending,u=solver.u,v=solver.v,head=head,**meta);os.replace(pending,path)

def save_frame(path,solver,head,kind,k,direction,power,obs,a,w,raw,rates,mass,cfl,steps):
 u,v=solver.nodal();speed=np.hypot(u,v)
 savemat(path,{'x':np.linspace(-650,2600,solver.nx+1),'y':np.linspace(-975,975,solver.ny+1),'speed':speed,
 'heading_deg':head,'power_W':power,'step':k,'time_s':k*STEP_DT,'wind_from_deg':direction,'controller':kind,
 'obs':obs,'actions':a,'expert_weights':w,'expert_raw_actions':raw,'expert_angles':ANGLES,'rates':rates,
 'maxContinuity':mass,'maxCFL':cfl,'internal_steps':steps,'internal_max_dt_s':MAX_DT,'outlet_min_u_m_s':float(np.min(solver.u[:,-1])),'max_abs_velocity_m_s':float(max(np.max(np.abs(solver.u)),np.max(np.abs(solver.v))))},do_compression=True)

def warmup(kind,solver,head,policy):
 dst=BASE/'warmup'/kind;dst.mkdir(parents=True,exist_ok=True)
 if (dst/'convergence.json').exists():
  report=json.loads((dst/'convergence.json').read_text());assert report['converged']
  with np.load(dst/'steady_checkpoint.npz') as z:solver.u=z['u'];solver.v=z['v'];head=z['head']
  return head,report
 rows=[];reports=[];streak=0;start_k=0;solver.mixing(260);wall=time.time()
 if (dst/'latest_checkpoint.npz').exists():
  with np.load(dst/'latest_checkpoint.npz') as z:solver.u=z['u'];solver.v=z['v'];head=z['head'];start_k=int(z['outer_step'])
  with (dst/'power_history.csv').open() as f:rows=[[float(x) for x in row] for row in list(csv.reader(f))[1:] if float(row[0])<=start_k]
  reports=[r for r in json.loads((dst/'convergence_checks.json').read_text()) if r['outer_step']<=start_k];streak=reports[-1]['consecutive_passes'] if reports else 0
 for k in range(start_k+1,401):
  for sub in range(10):
   obs,a,w,raw,rates=command(kind,policy,solver,head,260)
   head,mass,cfl,internal=interval(solver,head,rates,260)
  if kind=='fixed_horizontal':assert np.all(head==270)
  power=solver.rotor(head);rows.append([k,k*4,*power,sum(power),*head])
  with (dst/'power_history.csv').open('w',newline='') as f:
   wr=csv.writer(f);wr.writerow(['outer_step','settling_time_s',*[f'P{i}_W' for i in range(1,7)],'Total_W',*[f'H{i}' for i in range(1,7)]]);wr.writerows(rows)
  if k%5 or k<10:continue
  z=np.array(rows);cur=z[-5:,8:9];prev=z[-10:-5,8:9];mean=cur.mean(0);den=np.maximum(np.abs(mean),1)
  change=float(np.max(np.abs(mean-prev.mean(0))/den)*100);span=float(np.max(np.ptp(cur,axis=0)/den)*100)
  minimum=80 if kind=='unified_policy' else 200
  passed=k*4>=minimum and max(change,span)<2;streak=streak+1 if passed else 0
  r={'outer_step':k,'additional_settling_time_s':k*4,'max_power_mean_change_pct':change,'max_power_range_pct':span,'window_pass':bool(passed),'consecutive_passes':streak,'farm_power_MW':float(sum(power)/1e6),'outlet_min_u_m_s':float(np.min(solver.u[:,-1]))}
  reports.append(r);(dst/'convergence_checks.json').write_text(json.dumps(reports,indent=2));checkpoint(dst/'latest_checkpoint.npz',solver,head,outer_step=k)
  print(f'WARMUP {kind} addTime{k*4}s P{sum(power)/1e6:.6f}MW mean{change:.3f}% range{span:.3f}% passes{streak}/3 wall{time.time()-wall:.1f}s',flush=True)
  if k>=10:assert np.min(solver.u[:,-1])>-.5,'Outlet backflow persists despite buffer'
  if streak>=3:
   report={**r,'converged':True,'threshold_pct':2,'window_s':20,'required_consecutive_windows':3,'seed_checkpoint':str(SEEDS[kind].relative_to(ROOT)),
    'definition':'User-confirmed total farm power only:adjacent20s mean change and last20s range<2%;3 consecutive windows;individual turbine variations ignored'}
   checkpoint(dst/'steady_checkpoint.npz',solver,head,outer_step=k)
   obs,a,w,raw,rates=command(kind,policy,solver,head,260)
   save_frame(dst/'converged_260deg.mat',solver,head,kind,0,260,power,obs,a,w,raw,rates,mass,cfl,internal)
   (dst/'convergence.json').write_text(json.dumps(report,indent=2));print('CONVERGED',kind,json.dumps(report),flush=True)
   return head,report
 raise RuntimeError(f'{kind}:power convergence not reached;wind ramp prohibited')
SEEDS={'unified_policy':ROOT/'Transient_Policy_Comparison/warmup/interpolated/steady_checkpoint.npz',
 'fixed_horizontal':ROOT/'Transient_Policy_Comparison/warmup/fixed270/steady_checkpoint.npz'}
def run(kind):
 BASE.mkdir(exist_ok=True);dst=BASE/'results'/kind;dst.mkdir(parents=True,exist_ok=True)
 if (dst/'complete.json').exists():print('Already complete',kind,flush=True);return
 bundle=BASE/'unified_seven_expert_policy.npz'
 if not bundle.exists():GlobalWindPolicy().export(bundle)
 policy=GlobalWindPolicy(bundle)
 solver=Solver(1200,720)
 with np.load(SEEDS[kind]) as z:solver.u=z['u'];solver.v=z['v'];head=z['head']
 if kind=='fixed_horizontal':head=np.full(6,270.)
 head,report=warmup(kind,solver,head,policy);rows=[];wall=time.time();start_step=0
 if (dst/'latest_checkpoint.npz').exists():
  with np.load(dst/'latest_checkpoint.npz') as z:solver.u=z['u'];solver.v=z['v'];head=z['head'];start_step=int(z['step'])
  with (dst/'power_history.csv').open() as f:rows=[[float(x) for x in row] for row in list(csv.reader(f))[1:] if float(row[0])<=start_step]
  print('Resuming ramp',kind,'from step',start_step,flush=True)
 for k in range(start_step+1,N+1):
  direction=260+25*(k-1)/(N-1);solver.mixing(direction)
  obs,a,w,raw,rates=command(kind,policy,solver,head,direction);head,mass,cfl,internal=interval(solver,head,rates,direction)
  if kind=='fixed_horizontal':assert np.all(head==270) and np.all(rates==0)
  power=solver.rotor(head);save_frame(dst/f'step_{k:03d}.mat',solver,head,kind,k,direction,power,obs,a,w,raw,rates,mass,cfl,internal)
  rows.append([k,k*STEP_DT,direction,*head,*(power/1e6),sum(power)/1e6,*a,*rates,*w,mass])
  with (dst/'power_history.csv').open('w',newline='') as f:
   wr=csv.writer(f);wr.writerow(['step','time_s','wind_from_deg',*[f'H{i}' for i in range(1,7)],*[f'P{i}_MW' for i in range(1,7)],'Total_MW',*[f'action{i}' for i in range(1,7)],*[f'rate{i}' for i in range(1,7)],*[f'weight_{int(v)}' for v in ANGLES],'continuity']);wr.writerows(rows)
  if k%20==0 or k in [1,N]:checkpoint(dst/'latest_checkpoint.npz',solver,head,step=k)
  if k%10==0 or k==1:print(f'RAMP {kind} step{k:03d}/{N} t{k*STEP_DT:.1f}s wind{direction:.3f} P{sum(power)/1e6:.6f}MW continuity{mass:.2e} wall{time.time()-wall:.1f}s',flush=True)
 (dst/'complete.json').write_text(json.dumps({'steps':N,'warmup_converged':True,'settling_time_s':report['additional_settling_time_s'],'ramp_time_s':DURATION}))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--controller',choices=['unified_policy','fixed_horizontal'],required=True);args=p.parse_args();run(args.controller)
