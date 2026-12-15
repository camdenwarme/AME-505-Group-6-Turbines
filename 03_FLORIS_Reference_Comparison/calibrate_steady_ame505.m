function fit=calibrate_steady_ame505(m)
% Global three-parameter calibration on one declared high-density grid.
% The target is the explicitly selected matched-table FLORIS TI=6% case.
here=fileparts(mfilename('fullpath'));out=fullfile(here,'results','steady_calibrated');
searchTarget=.02;
if nargin<1
    m=20;definition=fullfile(here,'steady_study_definition.json');
    if isfile(definition)
        definition=jsondecode(fileread(definition));m=definition.calibrationCellsPerD;
        if isfield(definition,'calibrationSearchTarget'),searchTarget=definition.calibrationSearchTarget;end
    end
end
assert(isscalar(m) && m>=4 && m==round(m),'Invalid calibration grid.');
assert(searchTarget>0 && searchTarget<=.02,'Search target must be no looser than2%%.');
if ~isfolder(out),mkdir(out);end
finished=fullfile(out,'calibration.mat');
if isfile(finished)
    a=load(finished,'fit');fit=a.fit;
    assert(isequal(fit.grid,[25*m+1 15*m+1]),'Cached calibration grid differs from the declared study.');
    declared=steady_config(m);
    for key={'D','rho','windSpeed','windFromDeg','layoutD','yawDeg','domainD','mixingStartD','powerScale','mixingFilterRadius_m','useReflectionSymmetry'}
        assert(isfield(fit.cfg,key{1}) && isequal(fit.cfg.(key{1}),declared.(key{1})),...
            'Cached physical configuration differs. Start a separate study directory.');
    end
    keys={'mixingProfileSampling','advectionScheme','actuatorSampling','mixingCoordinateConvention'};
    defaults={'point','native_donor','native_single_face','native_secondary_labels'};
    for j=1:numel(keys)
        old=defaults{j};now=defaults{j};
        if isfield(fit.cfg,keys{j}),old=fit.cfg.(keys{j});end
        if isfield(declared,keys{j}),now=declared.(keys{j});end
        assert(strcmp(old,now),'Cached discrete model differs. Start a separate study directory.');
    end
    refNow=readtable(fullfile(here,'results','convergence_validation','reference','floris_reference.csv'));
    targetNow=refNow.Power_MW(strcmp(refNow.Reference,'matched_TI06'));
    assert(numel(targetNow)==6 && max(abs(targetNow(:)-fit.target_MW(:)))<1e-10,'Reference changed; do not reuse calibration.');
    if isfield(fit,'result')
        curveNow=readmatrix(fullfile(here,'iea10mw_project_curve.csv'));
        assert(isequal(size(curveNow),size(fit.result.Wp.turbine.curve)) && max(abs(curveNow-fit.result.Wp.turbine.curve),[],'all')<1e-12,...
            'Turbine curve changed; do not reuse calibration.');
    end
    return
end
ref=readtable(fullfile(here,'results','convergence_validation','reference','floris_reference.csv'));
target=ref.Power_MW(strcmp(ref.Reference,'matched_TI06'));target=target(:);
assert(numel(target)==6);
target3=(target(1:3)+target(4:6))/2;
cfg=steady_config(m);cfg.makePlots=false;
lower=[.6 .005 3.5];upper=[3 .35 18];
x=log([cfg.forceScale cfg.mixingSlope cfg.mixingEndD]);
logrows=[];stageLabels=strings(0,1);evalCount=0;warm=[];J=nan(3);stalls=0;
cache=fullfile(out,'calibration_checkpoint.mat');
if isfile(cache)
    a=load(cache);x=a.x;base=a.base;logrows=a.logrows;evalCount=a.evalCount;
    assert(base.cfg.Nx==cfg.Nx && base.cfg.Ny==cfg.Ny,'Checkpoint calibration grid differs.');
    if isfield(a,'J'),J=a.J;end
    if isfield(a,'stageLabels'),stageLabels=a.stageLabels;else,stageLabels=repmat("resumed",size(logrows,1),1);end
    tracefile=fullfile(out,'calibration_history.csv');
    if isfile(tracefile)
        recorded=readtable(tracefile);
        if height(recorded)>size(logrows,1),logrows=recorded{:,1:15};stageLabels=string(recorded.Stage);evalCount=height(recorded);end
    end
else
    prior=fullfile(here,'results','steady_calibrated_before_symmetry','calibration_checkpoint.mat');
    if isfile(prior),a=load(prior,'base');warm=a.base;
    else
        priorCoarse=fullfile(here,'results','convergence_validation','D4.mat');
        if isfile(priorCoarse),a=load(priorCoarse,'r');warm=a.r;end
    end
    [base,e]=evaluate(x,warm,'initial'); %#ok<ASGLU>
end
for iteration=1:15
    p=base.summary.Mean_MW;
    allerr=abs([p;sum(p)]-[target;sum(target)])./[target;sum(target)];
    fprintf('CALIBRATION outer=%d max_error=%.4f%% cf=%.6g ls=%.6g endD=%.6g\n',iteration,100*max(allerr),exp(x));
    save(cache,'x','base','logrows','stageLabels','evalCount','target','J','-v7.3');
    if max(allerr)<=searchTarget,break;end
    p3=(p(1:3)+p(4:6))/2;e=log(p3./target3);
    h=[.04 .08 .08];
    if any(~isfinite(J(:))) || (iteration>1 && mod(iteration-1,3)==0)
        for j=1:3
            xp=x;xp(j)=min(log(upper(j)),x(j)+h(j));
            if xp(j)==x(j),xp(j)=x(j)-h(j);end
            [trial,ej]=evaluate(xp,base,sprintf('jacobian_%d',j)); %#ok<ASGLU>
            J(:,j)=(ej-e)/(xp(j)-x(j));
        end
    end
    step=-(J'*J+1e-4*eye(3))\(J'*e);
    step=max(-.35,min(.35,step));accepted=false;
    for backtrack=0:4
        xn=min(log(upper),max(log(lower),x+step'/2^backtrack));
        [trial,en]=evaluate(xn,base,'candidate');
        if norm(en)<norm(e)
            dx=(xn-x)';
            if norm(dx)>1e-10,J=J+(en-e-J*dx)*dx'/(dx'*dx);end
            x=xn;base=trial;accepted=true;break
        end
    end
    if ~accepted
        stalls=stalls+1;
        if stalls<2,J=nan(3);continue;end
        warning('AME505:CalibrationStall','Bounded calibration stalled; retaining best actual CFD result.');break
    end
    stalls=0;
end
p=base.summary.Mean_MW;errs=abs([p;sum(p)]-[target;sum(target)])./[target;sum(target)];
fit=struct('cfg',base.cfg,'result',base,'target_MW',target,'relativeErrors',errs,...
    'passed',max(errs)<=.02,'parameters',exp(x),'parameterNames',{{'forceScale','mixingSlope','mixingEndD'}},...
    'reference','matched-table FLORIS 4.7, TI=0.06, shear=0, fixed270deg, zero yaw',...
    'history',logrows,'grid',[cfg.Nx cfg.Ny],'powerScale',1,'calibrationSearchTarget',searchTarget);
save(finished,'fit','-v7.3');
writetable(table([string(fit.parameterNames(:));"mixingFilterRadius_m"],[fit.parameters(:);cfg.mixingFilterRadius_m],...
    'VariableNames',{'Parameter','Value'}),fullfile(out,'calibrated_parameters.csv'));
calibrationFolder=sprintf('calibration_%dx%d',cfg.Nx,cfg.Ny);
fid=fopen(fullfile(out,'calibration_status.json'),'w');fprintf(fid,'%s',jsonencode(struct('passed',fit.passed,'maximumError_pct',100*max(errs),'evaluations',evalCount,'grid',fit.grid,'calibrationFolder',calibrationFolder,'searchTarget_pct',100*searchTarget)));fclose(fid);
cfg=base.cfg;cfg.makePlots=true;
% Export the actual converged fitted solution without another physical solve.
base.outputFolder=fullfile(out,calibrationFolder);if ~isfolder(base.outputFolder),mkdir(base.outputFolder);end
base.cfg=cfg;result=base;
save(fullfile(base.outputFolder,'results.mat'),'result','-v7.3');
write_steady_manifest(base);
writetable(base.summary,fullfile(base.outputFolder,'turbine_power.csv'));writetable(base.total,fullfile(base.outputFolder,'farm_power.csv'));
hist=array2table([base.times base.power_W/1e6 sum(base.power_W,2)/1e6],'VariableNames',{'time_s','T1_MW','T2_MW','T3_MW','T4_MW','T5_MW','T6_MW','Total_MW'});
writetable(hist,fullfile(base.outputFolder,'power_history.csv'));plot_ame505(base);
if ~fit.passed,error('AME505:CalibrationTarget','Best actual field was exported but does not meet2%%. Do not claim success.');end
fprintf('CALIBRATION PASSED maximum error %.6f%%\n',100*max(errs));

    function [r,e3]=evaluate(z,initial,label)
        cc=cfg;v=exp(z);cc.forceScale=v(1);cc.mixingSlope=v(2);cc.mixingEndD=v(3);
        if ~isempty(initial),cc.minSteadySteps=15;end
        r=solve_steady_ame505(cc,initial,false);
        if ~r.converged,error('AME505:NotSteady','A calibration evaluation did not converge; do not fit transient outputs.');end
        pp=r.summary.Mean_MW;e3=log(((pp(1:3)+pp(4:6))/2)./target3);
        evalCount=evalCount+1;
        logrows(end+1,:)=[evalCount v pp' sum(pp) max(abs([pp;sum(pp)]-[target;sum(target)])./[target;sum(target)])*100 r.stationaryResidual(end) r.iterations r.total.WallTime_s];
        names={'Evaluation','forceScale','mixingSlope','mixingEndD','T1_MW','T2_MW','T3_MW','T4_MW','T5_MW','T6_MW','Total_MW','MaxError_pct','StationaryResidual','Iterations','WallTime_s'};
        stageLabels(end+1,1)=string(label);
        trace=array2table(logrows,'VariableNames',names);trace.Stage=stageLabels;
        writetable(trace,fullfile(out,'calibration_history.csv'));
        fprintf('CALIB EVAL %d %s cf=%.5g ls=%.5g endD=%.5g maxerr=%.4f%%\n',evalCount,label,v,logrows(end,12));
    end
end
