function result=run_transient_comparison(mode)
if nargin<1,mode='full';end
here=fileparts(mfilename('fullpath'));root=fileparts(fileparts(here));out=fileparts(here);
addpath(fullfile(root,'matlab_windfarm'));vendor=fullfile(root,'matlab_windfarm/vendor/TUDelft-DataDrivenControl-WFSim-6561455');
addpath(fullfile(vendor,'bin/core'),fullfile(vendor,'solverDefinitions'));
addpath(fullfile(root,'matlab_windfarm/overrides'),'-begin');addpath(here,'-begin');addpath(fullfile(here,'overrides'),'-begin');
assert(strcmp(which('Actuator'),fullfile(here,'overrides/Actuator.m')));
models=load(fullfile(out,'actors.mat'));models.angles=double(models.angles);
for j=1:size(models.checks,1)
 row=models.checks(j,:);a=actor(models.actors{(row(1)-255)/5+1,row(2)+1},single(row(3:13))');
 assert(abs(a-row(14))<3e-5,'Actor conversion mismatch');
end
fprintf('ACTOR_CHECK: 42 NumPy/MATLAB outputs matched within3e-5.\n');
Nx=1201;Ny=721;nsteps=26;dtSub=2;maxPicard=12;
if strcmp(mode,'preflight'),Nx=121;Ny=73;nsteps=3;end
if strcmp(mode,'benchmark'),nsteps=1;end
if strcmp(mode,'preflight'),folder=fullfile(out,'preflight');else,folder=fullfile(out,'results');end
if ~isfolder(folder),mkdir(folder);end
phys=jsondecode(fileread(fullfile(root,'Camden_Working_Policy_Review/camden_working_policy/working_policy/physics/physical_config.json')));
curve=readmatrix(fullfile(root,'Camden_Working_Policy_Review/camden_working_policy/working_policy/physics/power_thrust_curve_130m.csv'));
curve(:,2)=curve(:,2)*1000;
config=struct('Nx',Nx,'Ny',Ny,'D_m',130,'layout_m',phys.layout_m(:,1:2),'wind_speed_m_s',8,...
 'wind_from_deg',260:285,'control_interval_s',4,'substep_s',dtSub,'initial_state','uniform260deg; all headings260deg; no pre-developed wakes',...
 'model','modified WFSim: du/dx+2dv/dy=0; rotated2D actuator; true physical dt (native dt/2 disabled)',...
 'forceScale',1.8523038634539586,'mixingSlope',.044331002473704584,'mixingEndD',5.996343397527401,...
 'calibration_status','198m steady coefficients used as initial transfer only;130m transient not calibrated/validated',...
 'probe','fixed50m west; CFD includes self induction',...
 'baseline_cap_deg_s',3,'policy_cap_deg_s',6,'domain_m',[-650,2600,-975,975],...
 'boundary','time-dependent left velocity inlet; zero-gradient outlet and lateral boundaries',...
 'frame_time','step k: direction259+k held over [4(k-1),4k]; fields/output at4k seconds');
fid=fopen(fullfile(folder,'configuration.json'),'w');fwrite(fid,jsonencode(config,PrettyPrint=true));fclose(fid);
kinds={'interpolated','fixed270','baseline'};
if strcmp(mode,'benchmark'),kinds={'interpolated'};end
allHist=struct;
for c=1:numel(kinds)
 kind=kinds{c};cfolder=fullfile(folder,kind);if ~isfolder(cfolder),mkdir(cfolder);end
 if isfile(fullfile(cfolder,'complete.mat')) && strcmp(mode,'full')
  r=load(fullfile(cfolder,'complete.mat'),'history');allHist.(kind)=r.history;fprintf('Reuse completed %s\n',kind);continue
 end
 clear solve_projected_block_gmres cached_mixing_profile
 Wp.description='AME505130m transient';Wp.sim=struct('h',dtSub,'startUniform',true);
 Wp.turbine=struct('Crx',phys.layout_m(:,1)'+650,'Cry',phys.layout_m(:,2)'+975,'Drotor',130,...
  'forcescale',config.forceScale,'curve',curve,'implicitSource',true);
 Wp.site=struct('u_Inf',8*cosd(10),'v_Inf',8*sind(10),'p_init',0,'Rho',1.225,...
  'lm_slope',config.mixingSlope,'d_lower',.25*130,'d_upper',config.mixingEndD*130,'mixingFilterRadius_m',32.5,...
  'mixingCoordinateConvention','stored_velocity_faces');
 Wp.mesh=struct('Nx',Nx,'Ny',Ny,'Lx',3250,'Ly',1950);
 options=solverSet_default(Wp);options.nVelocity=(Nx-3)*(Ny-2)+(Nx-2)*(Ny-3);
 options.linearSolver='block_gmres';if Nx<500,options.linearSolver='direct';end
 [Wp,sol,sys]=InitWFSim(Wp,options,false);
 [xp,yp,xu,yv]=staggered_field_coordinates(Wp);x=xp-650;y=yp-975;
 headings=ones(6,1)*260;history=zeros(nsteps,29);tWall=tic;
 for k=1:nsteps
  direction=259+k;Wp.site.u_Inf=8*cosd(270-direction);Wp.site.v_Inf=8*sind(270-direction);
  sol.u(1:2,:)=Wp.site.u_Inf;sol.v(1,:)=Wp.site.v_Inf;
  % Update continuity inflow RHS for the same fixed discrete divergence.
  sys.bc(1:Ny-2)=-Wp.site.u_Inf*Wp.mesh.dyy2(1,2:end-1)';
  Fu=griddedInterpolant({xu,yp},sol.u,'linear','nearest');Fv=griddedInterpolant({xp,yv},sol.v,'linear','nearest');
  pu=Fu(Wp.turbine.Crx'-50,Wp.turbine.Cry');pv=Fv(Wp.turbine.Crx'-50,Wp.turbine.Cry');
  localDirection=mod(270-atan2d(pv,pu),360);localSpeed=hypot(pu,pv);
  obs=[localSpeed,localDirection,wrap(localDirection-headings),ones(6,1)*8,ones(6,1)*direction,repmat(headings',6,1)];
  actions=zeros(6,1);
  if strcmp(kind,'baseline')
   rates=max(-3,min(3,wrap(localDirection-headings)/4));
  else
   for i=1:6
    if strcmp(kind,'fixed270'),actions(i)=actor(models.actors{4,i},single(obs(i,:)'));
    else
     low=max(1,min(6,floor((direction-255)/5)+1));hi=low+1;w=(direction-models.angles(low))/5;
     actions(i)=(1-w)*actor(models.actors{low,i},single(obs(i,:)'))+w*actor(models.actors{hi,i},single(obs(i,:)'));
    end
   end
   target=mod(direction+30*actions,360);rates=max(-6,min(6,wrap(target-headings)/4));
  end
  maxResidual=0;maxContinuity=0;maxIterations=0;
  for sub=1:round(4/dtSub)
   headings=mod(headings+rates*dtSub,360);
   sol.uk=sol.u;sol.vk=sol.v;sol.k=sol.k+1;sol.time=sol.time+dtSub;
   sol.turbInput=struct('t',sol.time,'CT_prime',ones(6,1),'phi',headings-270,'heading',headings);
   err=Inf;
   for it=1:maxPicard
    [sol,sys]=Make_Ax_b(Wp,sys,sol,options);
    [sol,sys]=Computesol(sys,sol,it,options);
    if Nx>500,fprintf('  %s step%d sub%d Picard%d linear%.2e solve%.1fs\n',kind,k,sub,it,sys.linearSolverInfo.relativeInf,sys.linearSolverInfo.totalSeconds);end
    [sol,~]=MapSolution(Wp,sol,it,options);
    [sol,sys]=Make_Ax_b(Wp,sys,sol,options);
    err=norm(sys.A*sol.x-sys.b,inf)/max(1,norm(sys.b,inf));
    if err<2e-6,break;end
   end
   if err>=2e-6,error('Transient nonlinear residual not converged: %s step%d sub%d err%.3g',kind,k,sub,err);end
   assert(all(isfinite(sol.u(:))) && all(isfinite(sol.v(:))) && max(abs(sol.u(:)))<40 && max(abs(sol.v(:)))<40,'Invalid velocity');
   mass=sys.A(Wp.Nu+Wp.Nv+1:end,:)*sol.x-sys.b(Wp.Nu+Wp.Nv+1:end);
   continuity=norm(mass,inf)/(8*Wp.mesh.dyy2(1,2));
   assert(continuity<1e-7,'Continuity failure');
   maxResidual=max(maxResidual,err);maxContinuity=max(maxContinuity,continuity);maxIterations=max(maxIterations,it);
  end
  [~,sol]=Actuator(Wp,sol,options);power=sol.turbine.power';
  % Plot cell-centered velocities interpolated from their actual staggered faces.
  uc=.5*(sol.u+[sol.u(2:end,:);sol.u(end,:)]);
  vc=.5*(sol.v+[sol.v(:,2:end),sol.v(:,end)]);
  u=single(uc);v=single(vc);speed=single(hypot(uc,vc)); %#ok<NASGU>
  heading_deg=headings';power_W=power;wind_from_deg=direction;time_s=k*4;step=k; %#ok<NASGU>
  save(fullfile(cfolder,sprintf('step_%02d.mat',k)),'x','y','u','v','speed','heading_deg','power_W','wind_from_deg','time_s','step','obs','actions','rates','maxResidual','maxContinuity','-v7');
  history(k,:)=[k,k*4,direction,headings',power/1e6,sum(power)/1e6,rates',actions',maxResidual];
  fprintf('%s step%02d/%02d dir%d t%.0fs P%.6fMW nonlinear%.2e continuity%.2e picard%d wall%.1fs\n',kind,k,nsteps,direction,sol.time,sum(power)/1e6,maxResidual,maxContinuity,maxIterations,toc(tWall));
  T=array2table(history(1:k,:),'VariableNames',{'step','time_s','wind_from_deg','H1','H2','H3','H4','H5','H6','P1_MW','P2_MW','P3_MW','P4_MW','P5_MW','P6_MW','Total_MW','rate1','rate2','rate3','rate4','rate5','rate6','action1','action2','action3','action4','action5','action6','nonlinear_residual'});
  writetable(T,fullfile(cfolder,'power_history.csv'));
  clear uc vc u v speed
 end
 save(fullfile(cfolder,'complete.mat'),'history','config');allHist.(kind)=history;
 clear Wp sol sys
end
result=allHist;save(fullfile(folder,'comparison_complete.mat'),'allHist','config');
end
function x=wrap(x),x=mod(x+180,360)-180;end
function a=actor(w,x)
x=ln(x,w.base_feature_norm_weight,w.base_feature_norm_bias);
x=max(single(w.base_mlp_fc1_0_weight)*x+single(w.base_mlp_fc1_0_bias(:)),0);x=ln(x,w.base_mlp_fc1_2_weight,w.base_mlp_fc1_2_bias);
x=max(single(w.base_mlp_fc2_0_0_weight)*x+single(w.base_mlp_fc2_0_0_bias(:)),0);x=ln(x,w.base_mlp_fc2_0_2_weight,w.base_mlp_fc2_0_2_bias);
mu=single(w.act_action_out_fc_mean_weight)*x+single(w.act_action_out_fc_mean_bias);a=double(6*tanh(mu/6));
end
function x=ln(x,w,b),x=(x-mean(x))./sqrt(mean((x-mean(x)).^2)+single(1e-5)).*single(w(:))+single(b(:));end

