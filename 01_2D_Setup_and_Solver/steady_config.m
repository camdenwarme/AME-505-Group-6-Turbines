function cfg=steady_config(m)
% m intervals per D: m=20 gives requested 501x301 full six-turbine grid.
if nargin<1,m=20;end
cfg=ame505_config('fine');cfg.Nx=25*m+1;cfg.Ny=15*m+1;
cfg.level=sprintf('steady_D%d',m);cfg.dt=4;
cfg.forceScale=1.7;cfg.powerScale=1;
cfg.mixingSlope=.06;cfg.mixingEndD=8;
cfg.mixingFilterRadius_m=cfg.D/20;cfg.mixingFilterMode='fixed_physical_radius';
cfg.maxSteadySteps=500;cfg.minSteadySteps=25;
cfg.maxPseudoStep=120;cfg.steadyResidualTolerance=1e-5;
cfg.steadyPowerTolerance=1e-4;
cfg.relaxation=.5;cfg.useReflectionSymmetry=true;
cfg.linearSolver='direct';
if m>=48
    % Stronger damping for the finer-grid nonlinear mixing-length iteration.
    % These solver controls cancel at the fixed point; physical fit is frozen.
    cfg.relaxation=.25;cfg.maxPseudoStep=240;
end
if m>=64,cfg.linearSolver='block_gmres';end
cfg.outputRoot=fullfile(fileparts(mfilename('fullpath')),'results','steady_calibrated');
end
