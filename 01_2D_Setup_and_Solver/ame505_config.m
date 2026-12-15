function cfg = ame505_config(level)
% Project inputs and numerical choices are intentionally kept separate.
if nargin == 0, level = 'coarse'; end
cfg.level = char(level);
cfg.D = 198; cfg.rho = 1.225; cfg.hubHeight = 119;
cfg.layoutD = [0 -2.5;5 -2.5;10 -2.5;0 2.5;5 2.5;10 2.5];
cfg.windSpeed = 8; cfg.windFromDeg = 270;
cfg.dt = 4; cfg.duration = 1600; cfg.averageStart = 1200;
cfg.yawDeg = zeros(6,1); % Positive is WFSim's yaw convention, not meteorological heading.
cfg.forceScale = 1; % Explicit untuned choice. Upstream examples often use 1.5.
cfg.mixingSlope = 0.05; % WFSim heuristic, NOT a conversion of TI=3% or 6%.
cfg.mixingStartD = 0.25; cfg.mixingEndD = 3.5;
cfg.domainD = [-5 20 -7.5 7.5]; % x_min,x_max,y_min,y_max in project coordinates.
cfg.maxIterations = 5; cfg.iterationTolerance = 1e-7;
cfg.disableTurbines = false; cfg.makePlots = true; cfg.visible = 'off';
cfg.outputRoot = fullfile(fileparts(mfilename('fullpath')), 'results');
switch lower(cfg.level)
    case 'smoke', cfg.Nx = 51; cfg.Ny = 31; cfg.duration = 40; cfg.averageStart = 20;
    case 'starter', cfg.Nx = 51; cfg.Ny = 31; % Same physics/time as coarse, very low spatial resolution.
    case 'coarse', cfg.Nx = 101; cfg.Ny = 61; % dx=dy=D/4
    case 'medium', cfg.Nx = 151; cfg.Ny = 91; % D/6
    case 'fine', cfg.Nx = 201; cfg.Ny = 121; % D/8
    otherwise, error('AME505:Grid', 'Use smoke, starter, coarse, medium or fine.');
end
end
