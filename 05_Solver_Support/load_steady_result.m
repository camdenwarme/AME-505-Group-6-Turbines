function r=load_steady_result(m,dataFolder)
% Prefer the exported MAT file that is actually included in the portable ZIP.
if nargin<2,dataFolder='steady_calibrated';end
here=fileparts(mfilename('fullpath'));out=fullfile(here,'results',dataFolder,'mesh_validation');
index=fullfile(out,'mesh_convergence.csv');
if isfile(index)
    t=readtable(index);j=find(t.CellsPerD==m,1);
    if ~isempty(j)
        [~,name]=fileparts(t.OutputFolder{j});filename=fullfile(out,name,'results.mat');
        if isfile(filename),a=load(filename,'result');r=a.result;r.outputFolder=fileparts(filename);r.cfg.outputRoot=out;return;end
    end
end
a=load(fullfile(out,sprintf('D%d.mat',m)),'r');r=a.r;
[~,name]=fileparts(r.outputFolder);r.outputFolder=fullfile(out,name);r.cfg.outputRoot=out;
end
