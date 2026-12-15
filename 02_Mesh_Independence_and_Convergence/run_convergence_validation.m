function study=run_convergence_validation()
% Reproducible local MATLAB mesh study. All turbines AND farm must converge.
% A pass requires <1% change on TWO successive refinements and <0.25%
% temporal drift per turbine; no force or mixing coefficients are fitted.
root=fileparts(mfilename('fullpath'));
out=fullfile(root,'results','convergence_validation');
if ~isfolder(out),mkdir(out);end
resolutions=[2 4 6 8 12 16 24 32 48 64];
rows=[]; history={}; streak=0;
for i=1:numel(resolutions)
    m=resolutions(i); cache=fullfile(out,sprintf('D%d.mat',m));
    if isfile(cache)
        a=load(cache,'r');r=a.r;
    elseif m==2 || m==4
        if m==2,previous='starter_20261118_160354_855';else,previous='coarse_20261118_160209_486';end
        a=load(fullfile(root,'results',previous,'results.mat'),'result');r=a.result;
    else
        o=struct('Nx',25*m+1,'Ny',15*m+1,'outputRoot',out);
        r=run_ame505('fine',o);
    end
    % Re-run longer only if a grid has not settled. Do not accept transient means.
    while r.steadyWindowRelativeChange>0.0025
        o=struct('Nx',25*m+1,'Ny',15*m+1,'outputRoot',out,...
            'duration',r.cfg.duration+800,'averageStart',r.cfg.duration+400);
        r=run_ame505('fine',o);
        if r.cfg.duration>=8000 && r.steadyWindowRelativeChange>0.0025
            error('AME505:Unsteady','Grid D/%d is not steady by 8000 s. No steady mesh-independence claim is possible.',m);
        end
    end
    % Always take final 400 s, with time weighting.
    mask=r.times>=r.times(end)-400;
    p=trapz(r.times(mask),r.power_W(mask,:),1)/400/1e6;
    current=[p sum(p)];
    if isempty(rows),delta=NaN(1,7);else,delta=100*abs(current-rows(end,5:11))./max(abs(current),eps);end
    if all(delta<1),streak=streak+1;else,streak=0;end
    rows(end+1,:)=[m r.cfg.Nx r.cfg.Ny r.times(end) current delta r.steadyWindowRelativeChange*100 r.total.WallTime_s]; %#ok<AGROW>
    history{end+1}=r.outputFolder; %#ok<AGROW>
    save(cache,'r','-v7.3');
    names={'CellsPerD','Nx','Ny','EndTime_s','T1_MW','T2_MW','T3_MW','T4_MW','T5_MW','T6_MW','Total_MW',...
        'T1Change_pct','T2Change_pct','T3Change_pct','T4Change_pct','T5Change_pct','T6Change_pct','TotalChange_pct','TemporalDrift_pct','WallTime_s'};
    study=array2table(rows,'VariableNames',names);
    study.OutputFolder=string(history(:));
    writetable(study,fullfile(out,'mesh_convergence.csv'));
    save(fullfile(out,'study.mat'),'study','streak');
    fprintf('MESH CHECK D/%d: total %.6f MW; max individual/farm change %.4f%%; temporal drift %.4f%%; consecutive passes %d\n',...
        m,sum(p),max(delta),r.steadyWindowRelativeChange*100,streak);
    if streak>=2
        fprintf('MESH CRITERION PASSED on two successive refinements. Finest grid %d x %d.\n',r.cfg.Nx,r.cfg.Ny);
        return
    end
end
error('AME505:MeshNotConverged','The maximum grid was reached without two successive passes. Do not claim mesh independence.');
end
