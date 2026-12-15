function study = run_time_step_study(level)
% Same grid, physics and physical/model-time interval; change only dt.
if nargin<1, level='coarse';end
dts=[4 2 1]; values=zeros(numel(dts),9);
for i=1:numel(dts)
    r=run_ame505(level,struct('dt',dts(i),'makePlots',false));
    values(i,:)=[dts(i),r.total.Mean_MW,r.summary.Mean_MW',max(r.continuityResidual)];
end
study=array2table(values,'VariableNames',{'dt_s','TotalMean_MW','T1_MW','T2_MW','T3_MW','T4_MW','T5_MW','T6_MW','ContinuityResidual'});
study.TotalChange_pct=[NaN;100*abs(diff(study.TotalMean_MW))./max(abs(study.TotalMean_MW(2:end)),eps)];
writetable(study,fullfile(fileparts(mfilename('fullpath')),'results','time_step_study.csv'));
disp(study);
end
