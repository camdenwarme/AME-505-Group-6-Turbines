"""Reproduce matched-condition FLORIS 4.7 baselines without changing OFF.

The matched turbine uses the SAME Cp/Ct table as MATLAB. A second baseline
uses FLORIS's bundled iea_10MW, as OFF actually does; the curves differ.
This is cross-model comparison, not experimental validation.
"""
from pathlib import Path
import os, json, hashlib

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent
OUT = ROOT / 'results' / 'convergence_validation' / 'reference'
OUT.mkdir(parents=True, exist_ok=True)
os.environ.setdefault('MPLCONFIGDIR', str(PROJECT/'tmp'/'mplconfig'))
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
import numpy as np
import pandas as pd
import yaml
import floris
from floris import FlorisModel

def main():
    assert floris.__version__ == '4.7', 'Use the project-pinned FLORIS version.'
    casepath=PROJECT/'OFF/02_Examples_and_Cases/02_Example_Cases/001_two_turbines_yaw_step_floris.yaml'
    case=yaml.safe_load(casepath.read_text(encoding='utf-8'))
    offroot=PROJECT/'OFF'
    cfg={'name':'AME505 steady matched-condition reference',
         'description':'8 m/s, 270 deg, zero yaw. Not the changing-wind OFF episode.',
         'floris_version':'v4'}
    for key in ['floris_logging','floris_solver','floris_wake']:
        cfg.update(yaml.safe_load((offroot/case['wake']['settings'][key]).read_text(encoding='utf-8')))
    D=198.; rho=1.225
    curve=np.loadtxt(ROOT/'iea10mw_project_curve.csv',delimiter=',',skiprows=1)
    powerkw=np.minimum(1e7,.5*rho*np.pi*D**2/4*curve[:,1]*curve[:,0]**3)/1000
    matched={'turbine_type':'ame505_matched','hub_height':119.,'rotor_diameter':D,
             'TSR':8.,'operation_model':'cosine-loss',
             'power_thrust_table':{'ref_air_density':rho,'ref_tilt':0.,
                 'cosine_loss_exponent_yaw':1.88,'cosine_loss_exponent_tilt':1.88,
                 'wind_speed':curve[:,0].tolist(),'power':powerkw.tolist(),
                 'thrust_coefficient':curve[:,2].tolist()}}
    cfg['farm']={'layout_x':(np.array([0,5,10,0,5,10])*D).tolist(),
                 'layout_y':(np.array([-2.5,-2.5,-2.5,2.5,2.5,2.5])*D).tolist(),
                 'turbine_type':[matched]}
    cfg['flow_field']={'air_density':rho,'reference_wind_height':119.,
        'turbulence_intensities':[.06],'wind_directions':[270.],
        'wind_shear':0.,'wind_speeds':[8.],'wind_veer':0.}
    records=[]
    for label,ti,shear,turbine in [('matched_TI06',.06,0.,matched),
                                   ('matched_TI03',.03,0.,matched),
                                   ('OFF_builtin_TI06',.06,.12,'iea_10MW'),
                                   ('OFF_builtin_TI03',.03,.12,'iea_10MW')]:
        cfg['farm']['turbine_type']=[turbine]
        cfg['flow_field']['turbulence_intensities']=[ti]
        cfg['flow_field']['wind_shear']=shear
        fm=FlorisModel(cfg)
        fm.set(yaw_angles=np.zeros((1,6)))
        fm.run()
        p=fm.get_turbine_powers().ravel()/1e6
        u=fm.turbine_average_velocities.ravel()
        for t in range(6):
            records.append({'Reference':label,'Turbine':t+1,'Power_MW':p[t],
                            'RotorVelocity_m_s':u[t],'TI':ti,'Shear':shear})
        (OUT/(label+'.yaml')).write_text(yaml.safe_dump(cfg,sort_keys=False),encoding='utf-8')
        print(label,p,'TOTAL',p.sum(),flush=True)
    pd.DataFrame(records).to_csv(OUT/'floris_reference.csv',index=False)
    cp8=float(np.interp(8,curve[:,0],curve[:,1]))
    isolated=.5*rho*np.pi*D**2/4*cp8*8**3/1e6
    info={'floris_version':floris.__version__,'isolated_project_curve_power_MW':isolated,
        'Cp_at_8':cp8,'source_case':str(casepath),'case_sha256':hashlib.sha256(casepath.read_bytes()).hexdigest(),
        'scope':'Steady fixed 270-degree zero-yaw cross-model comparison, not experimental or LES validation.',
        'TI_note':'OFF Floris4Wake hardcodes TI=0.06 although the case YAML says 0.03.',
        'curve_note':'OFF uses FLORIS bundled iea_10MW, not the Cp/Ct entries in the OFF YAML; matched cases replace the turbine table explicitly.',
        'mixing_note':'WFSim mixingSlope is a closure parameter. The steady study calibrates it against power; no measured TI-to-mixingSlope mapping is established.'}
    (OUT/'provenance.json').write_text(json.dumps(info,indent=2),encoding='utf-8')

if __name__=='__main__':main()
