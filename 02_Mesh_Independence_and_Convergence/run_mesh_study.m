function study = run_mesh_study(levels)
% Run identical physics and duration at increasing resolution. Not a claim of independence.
if nargin<1, levels={'coarse','medium','fine'};end
root=fileparts(mfilename('fullpath')); n=numel(levels);
values=zeros(n,11);labels=string(levels(:));
for i=1:n
    r=run_ame505(levels{i});
    values(i,:)=[r.cfg.Nx r.cfg.Ny r.total.Mean_MW r.summary.Mean_MW' r.steadyWindowRelativeChange max(r.continuityResidual)];
end
study=array2table(values,'VariableNames',{'Nx','Ny','TotalMean_MW','T1_MW','T2_MW','T3_MW','T4_MW','T5_MW','T6_MW','LastWindowChange','ContinuityResidual'});
study.Level=labels;
study.TotalChange_pct=[NaN;100*abs(diff(study.TotalMean_MW))./max(abs(study.TotalMean_MW(2:end)),eps)];
writetable(study,fullfile(root,'results','mesh_study.csv'));disp(study);
end
