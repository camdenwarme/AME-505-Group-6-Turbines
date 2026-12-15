function [Wp,sol,sys,options]=initialize_steady_case(cfg,warm)
% Common six-turbine setup; warm starts only accelerate a steady solve.
if nargin<2,warm=[];end
here=fileparts(mfilename('fullpath'));
curve=readmatrix(fullfile(here,'iea10mw_project_curve.csv'));
Wp.description='AME505 calibrated steady WFSim';
Wp.sim=struct('h',cfg.dt,'startUniform',true);
shift=[-cfg.domainD(1),-cfg.domainD(3)];
Wp.turbine=struct('Crx',(cfg.layoutD(:,1)'+shift(1))*cfg.D,...
    'Cry',(cfg.layoutD(:,2)'+shift(2))*cfg.D,'Drotor',cfg.D,...
    'powerscale',cfg.powerScale,'forcescale',cfg.forceScale,'curve',curve,...
    'disabled',false,'yawPowerExponent',1.88,'implicitSource',true);
Wp.site=struct('u_Inf',cfg.windSpeed,'v_Inf',0,'p_init',0,...
    'lm_slope',cfg.mixingSlope,'d_lower',cfg.mixingStartD*cfg.D,...
    'd_upper',cfg.mixingEndD*cfg.D,'Rho',cfg.rho);
Wp.mesh=struct('Lx',diff(cfg.domainD(1:2))*cfg.D,...
    'Ly',diff(cfg.domainD(3:4))*cfg.D,'Nx',cfg.Nx,'Ny',cfg.Ny);
if isfield(cfg,'mixingFilterRadius_m'),Wp.site.mixingFilterRadius_m=cfg.mixingFilterRadius_m;end
if isfield(cfg,'mixingProfileSampling'),Wp.site.mixingProfileSampling=cfg.mixingProfileSampling;end
if isfield(cfg,'mixingCoordinateConvention'),Wp.site.mixingCoordinateConvention=cfg.mixingCoordinateConvention;end
if isfield(cfg,'actuatorSampling'),Wp.turbine.actuatorSampling=cfg.actuatorSampling;end
options=solverSet_default(Wp);options.max_it=1;options.max_it_dyn=1;
options.conv_eps=1e-8;
[Wp,sol,sys]=InitWFSim(Wp,options,false);
for i=1:6
    j=Wp.mesh.yline{i};y=Wp.mesh.ldyy(1,j);dy=Wp.mesh.dyy2(1,j);
    lo=Wp.turbine.Cry(i)-cfg.D/2;hi=lo+cfg.D;
    Wp.turbine.weights{i}=max(0,min(y+dy/2,hi)-max(y-dy/2,lo));
    assert(abs(sum(Wp.turbine.weights{i})-cfg.D)<1e-7);
end
if ~isempty(warm)
    % Between grids interpolate only velocity on the actual staggered locations.
    % Compatible same-grid pressure is retained separately below.
    oy=warm.Wp.mesh.ldyy(1,:);ox=warm.Wp.mesh.ldxx2(:,1);
    sol.u=interp2(oy,ox,warm.sol.u,min(max(Wp.mesh.ldyy,min(oy)),max(oy)),...
        min(max(Wp.mesh.ldxx2,min(ox)),max(ox)),'linear');
    oy=warm.Wp.mesh.ldyy2(1,:);ox=warm.Wp.mesh.ldxx(:,1);
    sol.v=interp2(oy,ox,warm.sol.v,min(max(Wp.mesh.ldyy2,min(oy)),max(oy)),...
        min(max(Wp.mesh.ldxx,min(ox)),max(ox)),'linear');
    assert(all(isfinite(sol.u(:)))&&all(isfinite(sol.v(:))),'Invalid warm interpolation.');
    sol.uu=sol.u;sol.vv=sol.v;
end
if cfg.useReflectionSymmetry
    assert(cfg.windFromDeg==270 && all(abs(cfg.yawDeg)<1e-12),'Symmetry case requires270-degree inflow and zero yaw.');
    assert(max(abs(cfg.layoutD(1:3,1)-cfg.layoutD(4:6,1)))<1e-12 && max(abs(cfg.layoutD(1:3,2)+cfg.layoutD(4:6,2)))<1e-12,'Layout is not the assumed mirror pairing.');
    assert(abs(sum(cfg.domainD(3:4)))<1e-12,'Domain is not symmetric.');
    sol.u=.5*(sol.u+fliplr(sol.u));
    sol.v(:,2:end)=.5*(sol.v(:,2:end)-fliplr(sol.v(:,2:end)));
    sol.v(:,1)=sol.v(:,2);sol.uu=sol.u;sol.vv=sol.v;
    [options.symmetryQ,options.symmetryCounts]=reflection_symmetry_basis(Wp);
end
options.linearSolver='direct';
if isfield(cfg,'linearSolver'),options.linearSolver=cfg.linearSolver;end
if isfield(cfg,'advectionScheme'),options.advectionScheme=cfg.advectionScheme;end
if ~isempty(warm) && warm.Wp.mesh.Nx==cfg.Nx && warm.Wp.mesh.Ny==cfg.Ny && isfield(warm.sol,'x')
    % A same-grid restart has a compatible pressure gauge and algebraic state.
    % Retain it instead of manufacturing a large zero-pressure startup defect.
    sol.p=warm.sol.p;sol.pp=sol.p;sol.x=warm.sol.x;
    sol.x(1:Wp.Nu)=reshape(sol.u(3:end-1,2:end-1)',[],1);
    sol.x(Wp.Nu+1:Wp.Nu+Wp.Nv)=reshape(sol.v(2:end-1,3:end-1)',[],1);
end
sol.turbInput=struct('t',0,'CT_prime',ones(6,1),'phi',cfg.yawDeg);
[~,sol]=Actuator(Wp,sol,options);
end
