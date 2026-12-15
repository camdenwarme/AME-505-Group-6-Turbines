function r=solve_steady_ame505(cfg,warm,export)
% Pseudo-transient continuation of the SAME stationary WFSim equations.
% Pseudo-time is an iteration coordinate, NOT a validated physical transient.
if nargin<2,warm=[];end
if nargin<3,export=true;end
here=fileparts(mfilename('fullpath'));
clear solve_projected_block_gmres % Release/reset preconditioners between distinct CFD cases.
cfg.warmStart=~isempty(warm);
if ~isempty(warm) && isfield(warm,'cfg') && warm.cfg.Nx==cfg.Nx && warm.cfg.Ny==cfg.Ny
    cfg.dt=20; % Nearby-parameter restart on the SAME grid; final equations unchanged.
end
vendor=fullfile(here,'vendor','TUDelft-DataDrivenControl-WFSim-6561455');
old=path;cleanup=onCleanup(@()path(old)); %#ok<NASGU>
addpath(fullfile(vendor,'bin','core'),fullfile(vendor,'solverDefinitions'));
addpath(fullfile(here,'overrides'),'-begin');
[Wp,sol,sys,options]=initialize_steady_case(cfg,warm);
N=cfg.maxSteadySteps;
t=zeros(N+1,1);P=zeros(N+1,6);P(1,:)=sol.turbine.power';
defect=nan(N+1,1);flowChange=defect;dtHist=zeros(N+1,1);
linearHistory=nan(N+1,7);
clock=tic;progress=tic;dt=cfg.dt;converged=false;lastDefect=Inf;
aaEnabled=isfield(cfg,'andersonDepth') && cfg.andersonDepth>0;
aaHistory=nan(N+1,5);aaCount=0;
if aaEnabled
    assert(isfield(options,'symmetryQ') && cfg.andersonDepth<=6);
    aaVelocity=sum(options.symmetryCounts(1:2));
    aaG=zeros(size(options.symmetryQ,2),cfg.andersonDepth);aaF=zeros(aaVelocity,cfg.andersonDepth);
end
for k=1:N
    previous=sol;Wp.sim.h=dt;
    input=sol.turbInput;input.t=sol.time;
    accepted=false;
    for retry=1:8
        Wp.sim.h=dt;
        try
            [sol,sys]=WFSim_timestepping(previous,sys,Wp,input,options);
        catch failure
            if strcmp(failure.identifier,'AME505:LinearTolerance')
                dt=dt/2;fprintf('Rejected linear solve; reducing pseudo-step to %.4g\n',dt);continue
            end
            rethrow(failure)
        end
        [~,sol]=Actuator(Wp,sol,options);
        if all(isfinite(sol.u(:))) && all(isfinite(sol.v(:))) && max([abs(sol.u(:));abs(sol.v(:))])<5*cfg.windSpeed,accepted=true;break;end
        dt=dt/2;
        fprintf('Rejected pseudo-step; retrying with dt=%.4g\n',dt);
    end
    if ~accepted
        error('AME505:SteadyFailure','Pseudo-transient retry limit reached.');
    end
    if isfield(sys,'linearSolverInfo')
        info=sys.linearSolverInfo;
        linearHistory(k+1,:)=[info.totalIterations info.relativeInf info.pressureRelativeInf info.setupSeconds info.totalSeconds retry-1 info.preconditionerReused];
    end
    if aaEnabled,aaRawX=sol.x;end
    % Under-relax both velocity and algebraic pressure. This also cancels at
    % the fixed point; it is a solver setting, not a calibrated flow parameter.
    alpha=cfg.relaxation;
    sol.u=previous.u+alpha*(sol.u-previous.u);
    sol.v=previous.v+alpha*(sol.v-previous.v);
    sol.p=previous.p+alpha*(sol.p-previous.p);
    sol.x(1:Wp.Nu)=reshape(sol.u(3:end-1,2:end-1)',[],1);
    sol.x(Wp.Nu+1:Wp.Nu+Wp.Nv)=reshape(sol.v(2:end-1,3:end-1)',[],1);
    ids=Wp.Nu+Wp.Nv+1:numel(sol.x);
    pressureAlpha=alpha;
    if sol.k==1,pressureAlpha=.1*alpha;end % Native MapSolution first-step relaxation.
    if isfield(previous,'x'),sol.x(ids)=previous.x(ids)+pressureAlpha*(sol.x(ids)-previous.x(ids));
    else,sol.x(ids)=alpha*.1*sol.x(ids);end
    [~,sol]=Actuator(Wp,sol,options);
    t(k+1)=sol.time;P(k+1,:)=sol.turbine.power';dtHist(k+1)=dt;
    flowChange(k+1)=max(norm(sol.u-previous.u,'fro'),norm(sol.v-previous.v,'fro'))/max(norm(sol.u,'fro'),1);
    if mod(k,5)==0 || k==N
        aaAccepted=false;
        % Assemble with dt=Inf to assess the STATIONARY nonlinear equations.
        [defect(k+1),absoluteDefect]=steady_stationary_residual(Wp,sys,sol,options);
        if aaEnabled && k>=3
            raw=sol;raw.x=aaRawX;[raw,~]=MapSolution(Wp,raw,1,options);[~,raw]=Actuator(Wp,raw,options);
            [~,~,rawResidual]=steady_stationary_residual(Wp,sys,raw,options);
            if aaCount==cfg.andersonDepth
                aaG(:,1:end-1)=aaG(:,2:end);aaF(:,1:end-1)=aaF(:,2:end);
            else,aaCount=aaCount+1;end
            aaG(:,aaCount)=options.symmetryQ'*raw.x;aaF(:,aaCount)=rawResidual(1:aaVelocity);
            clear raw rawResidual
        end
        if aaEnabled && aaCount>=2
            [candidate,aaInfo,candidateResidual]=anderson_steady_candidate(Wp,sys,sol,options,aaF(:,1:aaCount),aaG(:,1:aaCount),cfg,defect(k+1),absoluteDefect);
            if ~isempty(candidate) && modified_continuity(Wp,candidate,sys,cfg)<1e-8
                sol=candidate;defect(k+1)=aaInfo(4);aaInfo(5)=1;aaAccepted=true;aaCount=1;
                aaG(:,1)=options.symmetryQ'*sol.x;aaF(:,1)=candidateResidual(1:aaVelocity);
                P(k+1,:)=sol.turbine.power';
                flowChange(k+1)=max(norm(sol.u-previous.u,'fro'),norm(sol.v-previous.v,'fro'))/max(norm(sol.u,'fro'),1);
                fprintf('ANDERSON accepted at it=%d stationary residual %.3g\n',k,defect(k+1));
            end
            aaHistory(k+1,:)=aaInfo;
        end
        if k>=10
            tail=P(k-8:k+1,:);
            span=max((max(tail)-min(tail))./max(mean(tail),1));
        else,span=Inf;end
        fprintf('STEADY %dx%d it=%d pseudo_t=%.1f P=%.6fMW residual=%.3g span=%.3g dt=%.1f\n',...
            cfg.Nx,cfg.Ny,k,sol.time,sum(P(k+1,:))/1e6,defect(k+1),span,dt);
        massCheck=modified_continuity(Wp,sol,sys,cfg);
        if k>=cfg.minSteadySteps && defect(k+1)<cfg.steadyResidualTolerance && span<cfg.steadyPowerTolerance && massCheck<1e-8
            converged=true;break
        end
        if isfield(cfg,'pseudoStepController') && strcmp(cfg.pseudoStepController,'ser')
            % Residual-ratio evolution avoids comparing velocity increments
            % across accepted extrapolation jumps. Steady equations unchanged.
            factor=2;
            if isfinite(lastDefect),factor=max(.7,min(2,sqrt(lastDefect/max(defect(k+1),eps))));end
            dt=max(.5,min(cfg.maxPseudoStep,dt*factor));
        elseif (~aaAccepted && k>10 && flowChange(k+1)>1.5*flowChange(k-4)) || defect(k+1)>1.25*lastDefect
            dt=max(.5,dt*.6);
        else,dt=min(cfg.maxPseudoStep,dt*1.25);end
        lastDefect=defect(k+1);
        if mod(k,25)==0
            latestWarm=struct('Wp',Wp,'sol',sol); %#ok<NASGU>
            if ~isfolder(cfg.outputRoot),mkdir(cfg.outputRoot);end
            save(fullfile(cfg.outputRoot,'latest_steady_warm.mat'),'latestWarm','cfg','-v7.3');
        end
        progress=tic;
    elseif toc(progress)>45
        fprintf('STEADY %dx%d it=%d P=%.6fMW\n',cfg.Nx,cfg.Ny,k,sum(P(k+1,:))/1e6);progress=tic;
    end
end
t=t(1:k+1);P=P(1:k+1,:);defect=defect(1:k+1);flowChange=flowChange(1:k+1);dtHist=dtHist(1:k+1);
means=mean(P(max(1,end-9):end,:),1);
summary=table((1:6)',cfg.layoutD(:,1)*cfg.D,cfg.layoutD(:,2)*cfg.D,cfg.yawDeg,...
    P(end,:)'/1e6,means'/1e6,nan(6,1),sol.turbine.diskSpeed,sol.turbine.referenceSpeed,...
    'VariableNames',{'Turbine','x_m','y_m','Yaw_deg','Final_MW','Mean_MW','Episode_MWh','DiskSpeed_m_s','EstimatedReferenceSpeed_m_s'});
continuity=modified_continuity(Wp,sol,sys,cfg);
total=table(sum(P(end,:))/1e6,sum(means)/1e6,NaN,toc(clock),continuity,...
    'VariableNames',{'Final_MW','Mean_MW','Episode_MWh','WallTime_s','MaxModifiedContinuityResidual'});
cfg.duration=t(end);cfg.averageStart=t(max(1,end-9));
r=struct('cfg',cfg,'Wp',Wp,'sol',sol,'options',options,'times',t,'power_W',P,...
    'summary',summary,'total',total,'stationaryResidual',defect,'flowChange',flowChange,...
    'pseudoStep',dtHist,'converged',converged,'iterations',k,...
    'linearHistory',linearHistory(1:k+1,:),...
    'historyType','pseudo_time_not_physical_time','steadyWindowRelativeChange',span);
if aaEnabled,r.andersonHistory=aaHistory(1:k+1,:);end
clear solve_projected_block_gmres
clear sys previous ss check rr bb aaG aaF f candidate aaRawX candidateResidual % Work arrays are no longer needed for export.
if export
    stamp=char(datetime('now','Format','yyyyMMdd_HHmmss_SSS'));
    folder=fullfile(cfg.outputRoot,[cfg.level '_' stamp]);if ~isfolder(folder),mkdir(folder);end
    r.outputFolder=folder;
    hist=array2table([t P/1e6 sum(P,2)/1e6],'VariableNames',{'time_s','T1_MW','T2_MW','T3_MW','T4_MW','T5_MW','T6_MW','Total_MW'});
    writetable(hist,fullfile(folder,'power_history.csv'));
    linear=array2table([(0:k)' r.linearHistory],...
        'VariableNames',{'Iteration','KrylovIterations','TrueRelativeResidual','PressureRelativeResidual','SetupTime_s','LinearTime_s','RejectedAttempts','PreconditionerReused'});
    writetable(linear,fullfile(folder,'linear_solver_history.csv'));
    if aaEnabled
        acceleration=array2table([(0:k)' r.andersonHistory],...
            'VariableNames',{'Iteration','HistoryCount','WeightL1','NormalStationaryResidual','CandidateStationaryResidual','Accepted'});
        writetable(acceleration,fullfile(folder,'anderson_history.csv'));
    end
    writetable(summary,fullfile(folder,'turbine_power.csv'));writetable(total,fullfile(folder,'farm_power.csv'));
    result=r;save(fullfile(folder,'results.mat'),'result','-v7.3');
    write_steady_manifest(r);
    if cfg.makePlots,plot_ame505(r);end
    fprintf('STEADY SAVED %s converged=%d\n',folder,converged);
end
end

function value=modified_continuity(Wp,sol,sys,cfg)
mom=[reshape(sol.u(3:end-1,2:end-1)',[],1);reshape(sol.v(2:end-1,3:end-1)',[],1)];
bc=sys.B1'*mom(1:Wp.Nu)+2*sys.B2'*mom(Wp.Nu+1:end)-sys.bc;
bc([(cfg.Ny-2)*(cfg.Nx-3)+1,numel(bc)])=[];
value=norm(bc,inf)/(cfg.windSpeed*Wp.mesh.dyy2(1,2));
end
