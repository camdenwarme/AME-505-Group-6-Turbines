function study=run_calibrated_mesh_validation(stopAfterCellsPerD)
% Calibrate ONCE on501x301, freeze parameters, then start from101x61.
% Optional limit pauses safely after saving a completed grid; it is not a pass.
if nargin<1,stopAfterCellsPerD=Inf;end
levels=[4 6 8 12 16 20 24 32 48 64 80 96 128];
assert(ismember(stopAfterCellsPerD,levels) || isinf(stopAfterCellsPerD),'Choose a listed cells-per-D level.');
fit=calibrate_steady_ame505();assert(fit.passed);
calibrationCellsPerD=(fit.grid(1)-1)/25;
root=fileparts(mfilename('fullpath'));out=fullfile(root,'results','steady_calibrated','mesh_validation');
if ~isfolder(out),mkdir(out);end
known=table();index=fullfile(out,'mesh_convergence.csv');
if isfile(index),known=readtable(index);end
rows=[];folders={};streak=0;warm=[];
for m=levels
    cache=fullfile(out,sprintf('D%d.mat',m));
    if isfile(cache),a=load(cache,'r');r=a.r;
    elseif ~isempty(find_export(out,known,m))
        a=load(find_export(out,known,m),'result');r=a.result;
    elseif m==calibrationCellsPerD && isfield(fit.cfg,'reuseCalibrationGridSolution') && fit.cfg.reuseCalibrationGridSolution
        r=fit.result;assert(r.converged);
        r.cfg.reusedCalibrationGridSolution=true;r.cfg.makePlots=true;r.cfg.outputRoot=out;
        r=export_steady_result(r,fullfile(out,sprintf('calibration_grid_D%d',m)));
        save(cache,'r','-v7.3');
        fprintf('REUSED actual same-parameter calibration field at D/%d; no second physical solve.\n',m);
    else
        cfg=steady_config(m);cfg.forceScale=fit.parameters(1);cfg.mixingSlope=fit.parameters(2);cfg.mixingEndD=fit.parameters(3);
        if isfield(fit.cfg,'mixingFilterRadius_m'),cfg.mixingFilterRadius_m=fit.cfg.mixingFilterRadius_m;end
        if isfield(fit.cfg,'mixingProfileSampling'),cfg.mixingProfileSampling=fit.cfg.mixingProfileSampling;end
        if isfield(fit.cfg,'advectionScheme'),cfg.advectionScheme=fit.cfg.advectionScheme;end
        for name={'actuatorSampling','mixingCoordinateConvention'}
            if isfield(fit.cfg,name{1}),cfg.(name{1})=fit.cfg.(name{1});end
        end
        cfg.outputRoot=out;
        restart=fullfile(out,sprintf('restart_D%d.mat',m));
        if isfile(restart)
            a=load(restart,'latestWarm','cfg');
            recorded=[a.cfg.forceScale a.cfg.mixingSlope a.cfg.mixingEndD];
            assert(all(abs(recorded-fit.parameters)<1e-10),'Restart parameters differ from the frozen fit.');
            assert(a.cfg.Nx==cfg.Nx && a.cfg.Ny==cfg.Ny,'Restart grid differs.');
            warm=a.latestWarm;warm.cfg=a.cfg;
            cfg.resumeCheckpoint=sprintf('restart_D%d.mat',m);
        end
        r=solve_steady_ame505(cfg,warm,true);assert(r.converged,'Stationary CFD did not converge.');
        save(cache,'r','-v7.3');
    end
    assert(r.converged && r.cfg.Nx==25*m+1 && r.cfg.Ny==15*m+1,'Invalid completed-grid cache.');
    actual=[r.cfg.forceScale r.cfg.mixingSlope r.cfg.mixingEndD];
    assert(all(abs(actual-fit.parameters)<1e-10),'Cached parameters differ from the frozen fit. Use a new results directory.');
    if isfield(fit.cfg,'mixingFilterRadius_m')
        assert(isfield(r.cfg,'mixingFilterRadius_m') && abs(r.cfg.mixingFilterRadius_m-fit.cfg.mixingFilterRadius_m)<1e-10,...
            'Cached physical filter scale differs. Do not reuse native one-cell grid results.');
    end
    if isfield(fit.cfg,'mixingProfileSampling')
        assert(isfield(r.cfg,'mixingProfileSampling') && strcmp(r.cfg.mixingProfileSampling,fit.cfg.mixingProfileSampling),...
            'Cached mixing-length quadrature differs from the frozen calibration.');
    end
    if isfield(fit.cfg,'advectionScheme')
        assert(isfield(r.cfg,'advectionScheme') && strcmp(r.cfg.advectionScheme,fit.cfg.advectionScheme),...
            'Cached advection discretization differs from the frozen calibration.');
    end
    for name={'actuatorSampling','mixingCoordinateConvention'}
        if isfield(fit.cfg,name{1})
            assert(isfield(r.cfg,name{1}) && strcmp(r.cfg.(name{1}),fit.cfg.(name{1})),...
                'Cached source/closure coordinates differ from the frozen calibration.');
        end
    end
    [~,localName]=fileparts(r.outputFolder);r.outputFolder=fullfile(out,localName);r.cfg.outputRoot=out;
    warm=r;p=r.summary.Mean_MW';curr=[p sum(p)];
    if isempty(rows),delta=nan(1,7);else,delta=100*abs(curr-rows(end,4:10))./max(abs(curr),eps);end
    if all(delta<1),streak=streak+1;else,streak=0;end
    err=100*abs(curr-[fit.target_MW' sum(fit.target_MW)])./[fit.target_MW' sum(fit.target_MW)];
    rows(end+1,:)=[m r.cfg.Nx r.cfg.Ny curr delta err r.stationaryResidual(end) r.iterations r.total.WallTime_s]; %#ok<AGROW>
    folders{end+1}=r.outputFolder; %#ok<AGROW>
    names={'CellsPerD','Nx','Ny','T1_MW','T2_MW','T3_MW','T4_MW','T5_MW','T6_MW','Total_MW',...
        'T1Change_pct','T2Change_pct','T3Change_pct','T4Change_pct','T5Change_pct','T6Change_pct','TotalChange_pct',...
        'T1Error_pct','T2Error_pct','T3Error_pct','T4Error_pct','T5Error_pct','T6Error_pct','TotalError_pct',...
        'StationaryResidual','Iterations','WallTime_s'};
    study=array2table(rows,'VariableNames',names);study.OutputFolder=string(folders(:));
    writetable(study,fullfile(out,'mesh_convergence.csv'));save(fullfile(out,'study.mat'),'study','streak','fit');
    fprintf('FROZEN MESH D/%d maxchange=%.4f%% maxreferror=%.4f%% streak=%d\n',m,max(delta),max(err),streak);
    if streak>=2 && m>=calibrationCellsPerD
        fprintf('FROZEN-PARAMETER MESH CRITERION PASSED. Reference error %.4f%% (2%% comparison is a separate criterion).\n',max(err));return
    end
    if m==stopAfterCellsPerD
        fprintf('PAUSED after completed D/%d. Mesh-independence criterion is NOT passed. Resume without the optional limit.\n',m);return
    end
end
error('AME505:NotMeshIndependent','Maximum grid reached without two consecutive passes.');
end
function filename=find_export(out,known,m)
% Portable completed results can replace the duplicate D*.mat warm caches.
filename='';
if isempty(known),return;end
j=find(known.CellsPerD==m,1);if isempty(j),return;end
parts=split(replace(string(known.OutputFolder(j)),char(92),'/'),'/');
candidate=fullfile(out,parts(end),'results.mat');
if isfile(candidate),filename=candidate;end
end
