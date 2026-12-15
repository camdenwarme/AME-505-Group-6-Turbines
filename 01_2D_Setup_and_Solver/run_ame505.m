function result = run_ame505(level, overrides)
% RUN_AME505 Adapt the pinned TU Delft WFSim solver to the six-turbine case.
%   result=run_ame505('coarse');
%   result=run_ame505('coarse',struct('yawDeg',[15;0;0;15;0;0]));
% No toolboxes, network downloads, LES data or RL weights are needed at run time.
if nargin < 1, level = 'coarse'; end
if nargin < 2, overrides = struct; end
here = fileparts(mfilename('fullpath'));
cfg = ame505_config(level);
names = fieldnames(overrides);
for k=1:numel(names)
    assert(isfield(cfg,names{k}), 'Unknown override: %s', names{k});
    cfg.(names{k}) = overrides.(names{k});
end
validateattributes(cfg.dt,{'numeric'},{'scalar','positive','finite'});
validateattributes(cfg.duration,{'numeric'},{'scalar','positive','finite'});
assert(abs(cfg.duration/cfg.dt-round(cfg.duration/cfg.dt))<1e-9, 'duration/dt must be an integer.');
assert(cfg.averageStart>=0 && cfg.averageStart<cfg.duration, 'Invalid averaging interval.');
assert(cfg.windFromDeg==270, 'This first WFSim adaptation supports 270-deg constant inflow only.');
assert(cfg.windSpeed>0 && cfg.forceScale>=0 && cfg.mixingSlope>=0, 'Invalid physical settings.');
cfg.yawDeg = cfg.yawDeg(:);
assert(numel(cfg.yawDeg)==6 && all(isfinite(cfg.yawDeg)) && all(abs(cfg.yawDeg)<=30), 'Six finite yaw offsets within +/-30 deg required.');
vendor = fullfile(here,'vendor','TUDelft-DataDrivenControl-WFSim-6561455');
assert(isfolder(vendor),'Missing bundled WFSim source. Extract the complete package.');
oldPath = path; restorePath = onCleanup(@() path(oldPath)); %#ok<NASGU>
addpath(fullfile(vendor,'bin','core'));
addpath(fullfile(vendor,'solverDefinitions'));
addpath(fullfile(here,'overrides'),'-begin');
assert(strcmp(which('Actuator'),fullfile(here,'overrides','Actuator.m')), 'Wrong Actuator on MATLAB path.');

curve = readmatrix(fullfile(here,'iea10mw_project_curve.csv'));
assert(size(curve,2)==3 && all(diff(curve(:,1))>0), 'Invalid turbine curve.');
Wp.description = 'AME505 six IEA 10MW turbines, modified WFSim 2D';
Wp.sim = struct('h',cfg.dt,'startUniform',true);
shift = [-cfg.domainD(1),-cfg.domainD(3)];
Wp.turbine = struct('Crx',(cfg.layoutD(:,1)'+shift(1))*cfg.D,...
    'Cry',(cfg.layoutD(:,2)'+shift(2))*cfg.D,'Drotor',cfg.D,...
    'powerscale',1,'forcescale',cfg.forceScale,'curve',curve,...
    'disabled',cfg.disableTurbines,'yawPowerExponent',1.88);
Wp.site = struct('u_Inf',cfg.windSpeed,'v_Inf',0,'p_init',0,...
    'lm_slope',cfg.mixingSlope,'d_lower',cfg.mixingStartD*cfg.D,...
    'd_upper',cfg.mixingEndD*cfg.D,'Rho',cfg.rho);
Wp.mesh = struct('Lx',diff(cfg.domainD(1:2))*cfg.D,...
    'Ly',diff(cfg.domainD(3:4))*cfg.D,'Nx',cfg.Nx,'Ny',cfg.Ny);
options = solverSet_default(Wp);
options.max_it = cfg.maxIterations;
options.max_it_dyn = cfg.maxIterations;
options.conv_eps = cfg.iterationTolerance;
[Wp,sol,sys] = InitWFSim(Wp,options,false);
Wp.turbine.weights = cell(6,1);
for i=1:6
    j=Wp.mesh.yline{i}; y=Wp.mesh.ldyy(1,j);
    dy=Wp.mesh.dyy2(1,j);
    lower=Wp.turbine.Cry(i)-cfg.D/2; upper=lower+cfg.D;
    % Exact fractional overlap, avoiding D+dy force error of inclusive nodes.
    Wp.turbine.weights{i} = max(0,min(y+dy/2,upper)-max(y-dy/2,lower));
    assert(abs(sum(Wp.turbine.weights{i})-cfg.D)<1e-8*cfg.D, 'Rotor integration does not cover D.');
    ix=Wp.mesh.xline(i);
    assert(ix>=4 && ix<=cfg.Nx-4 && min(j)>=4 && max(j)<=cfg.Ny-4, 'Rotor too close to boundary.');
    assert(abs(Wp.mesh.ldxx(ix,1)-Wp.turbine.Crx(i))<1e-8*cfg.D,'Choose a grid that aligns turbine x coordinates.');
end
nt=round(cfg.duration/cfg.dt); times=(0:nt)'*cfg.dt;
power=zeros(nt+1,6); disk=zeros(nt+1,6); reference=zeros(nt+1,6);
ctprime=zeros(nt+1,6); residual=zeros(nt+1,1);
input=struct('t',0,'CT_prime',ones(6,1),'phi',cfg.yawDeg);
sol.turbInput=input;
[~,sol]=Actuator(Wp,sol,options);
power(1,:)=sol.turbine.power'; disk(1,:)=sol.turbine.diskSpeed';
reference(1,:)=sol.turbine.referenceSpeed'; ctprime(1,:)=sol.turbine.CT_prime';
timer=tic; progressTimer=tic;
for k=1:nt
    input.t=times(k);
    [sol,sys]=WFSim_timestepping(sol,sys,Wp,input,options);
    % Native actuator evaluates before the last field update; resample at t[k+1].
    [~,sol]=Actuator(Wp,sol,options);
    power(k+1,:)=sol.turbine.power'; disk(k+1,:)=sol.turbine.diskSpeed';
    reference(k+1,:)=sol.turbine.referenceSpeed'; ctprime(k+1,:)=sol.turbine.CT_prime';
    [residual(k+1),linres]=continuity_residual(Wp,sol,sys);
    if any(~isfinite(sol.x)) || max(abs(sol.u(:)))>5*cfg.windSpeed || linres>1e-7
        error('AME505:Numerics','Invalid solution at %.1f s (linear residual %.3g).',sol.time,linres);
    end
    if mod(k,max(1,round(nt/10)))==0 || toc(progressTimer)>=45
        fprintf('%s %5.1f%% t=%6.0f s P=%8.3f MW continuity=%8.2e\n',cfg.level,100*k/nt,sol.time,sum(power(k+1,:))/1e6,residual(k+1));
        progressTimer=tic;
    end
end
mask=times>=cfg.averageStart;
meanP=trapz(times(mask),power(mask,:),1)/(times(end)-times(find(mask,1)));
energy=trapz(times,power,1)/3.6e9;
summary=table((1:6)',cfg.layoutD(:,1)*cfg.D,cfg.layoutD(:,2)*cfg.D,...
    cfg.yawDeg,power(end,:)'/1e6,meanP'/1e6,energy',disk(end,:)',reference(end,:)',...
    'VariableNames',{'Turbine','x_m','y_m','Yaw_deg','Final_MW','Mean_MW','Episode_MWh','DiskSpeed_m_s','EstimatedReferenceSpeed_m_s'});
total=table(sum(power(end,:))/1e6,sum(meanP)/1e6,sum(energy),toc(timer),max(residual),...
    'VariableNames',{'Final_MW','Mean_MW','Episode_MWh','WallTime_s','MaxModifiedContinuityResidual'});
change=abs(mean(power(times>=cfg.duration-100,:),1)-mean(power(times>=cfg.duration-200 & times<cfg.duration-100,:),1));
steadyIndicator=max(change./max(meanP,1));
if ~isfinite(steadyIndicator), steadyIndicator=NaN; end
if steadyIndicator>0.01
    warning('AME505:NotSteady','Last-window power changes by %.2f%%. Extend duration before interpreting steady output.',100*steadyIndicator);
end
result=struct('cfg',cfg,'Wp',Wp,'options',options,'times',times,'power_W',power,...
    'diskSpeed_m_s',disk,'referenceSpeed_m_s',reference,'ctPrime',ctprime,...
    'continuityResidual',residual,'sol',sol,'summary',summary,'total',total,...
    'steadyWindowRelativeChange',steadyIndicator);
stamp=char(datetime('now','Format','yyyyMMdd_HHmmss_SSS'));
folder=fullfile(cfg.outputRoot,[cfg.level '_' stamp]);
if ~isfolder(folder), mkdir(folder); end
result.outputFolder=folder;
writetable(summary,fullfile(folder,'turbine_power.csv'));
writetable(total,fullfile(folder,'farm_power.csv'));
history=array2table([times power/1e6 sum(power,2)/1e6],...
    'VariableNames',{'time_s','T1_MW','T2_MW','T3_MW','T4_MW','T5_MW','T6_MW','Total_MW'});
writetable(history,fullfile(folder,'power_history.csv'));
save(fullfile(folder,'results.mat'),'result','-v7.3');
if cfg.makePlots, plot_ame505(result); end
disp(summary); disp(total); fprintf('Saved to: %s\n',folder);
end

function [r,lr]=continuity_residual(Wp,sol,sys)
% WFSim uses du/dx + 2 dv/dy, not the ordinary 2D divergence.
mom=[reshape(sol.u(3:end-1,2:end-1)',[],1);reshape(sol.v(2:end-1,3:end-1)',[],1)];
bc=(sys.B1'*mom(1:Wp.Nu)+2*sys.B2'*mom(Wp.Nu+1:end))-sys.bc;
ny=Wp.mesh.Ny-2; nx=Wp.mesh.Nx-2;
omit=[ny*(nx-1)+1,numel(bc)]; bc(omit)=[];
r=norm(bc,inf)/(Wp.site.u_Inf*Wp.mesh.dyy2(1,2));
lr=norm(sys.A*sol.x-sys.b,inf)/max(1,norm(sys.b,inf));
end
