function r=export_steady_result(r,folder)
% Export an already-computed solution without changing any velocity or power.
if ~isfolder(folder),mkdir(folder);end
r.outputFolder=folder;
h=array2table([r.times r.power_W/1e6 sum(r.power_W,2)/1e6],...
    'VariableNames',{'time_s','T1_MW','T2_MW','T3_MW','T4_MW','T5_MW','T6_MW','Total_MW'});
writetable(h,fullfile(folder,'power_history.csv'));
writetable(r.summary,fullfile(folder,'turbine_power.csv'));writetable(r.total,fullfile(folder,'farm_power.csv'));
if isfield(r,'linearHistory')
    t=array2table([(0:r.iterations)' r.linearHistory],...
        'VariableNames',{'Iteration','KrylovIterations','TrueRelativeResidual','PressureRelativeResidual','SetupTime_s','LinearTime_s','RejectedAttempts','PreconditionerReused'});
    writetable(t,fullfile(folder,'linear_solver_history.csv'));
end
if isfield(r,'andersonHistory')
    t=array2table([(0:r.iterations)' r.andersonHistory],...
        'VariableNames',{'Iteration','HistoryCount','WeightL1','NormalStationaryResidual','CandidateStationaryResidual','Accepted'});
    writetable(t,fullfile(folder,'anderson_history.csv'));
end
result=r;save(fullfile(folder,'results.mat'),'result','-v7.3');
write_steady_manifest(r);if r.cfg.makePlots,plot_ame505(r);end
end
