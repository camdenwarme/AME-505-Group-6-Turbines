function [candidate,info,acceptedResidual]=anderson_steady_candidate(Wp,sys,sol,options,F,G,cfg,normalResidual,normalAbsolute)
% A fixed-point extrapolation accepted ONLY by the actual stationary equations.
candidate=[];acceptedResidual=[];info=[size(F,2) NaN normalResidual NaN 0];
H=F'*F;H=H+(1e-12*trace(H)/max(1,size(H,1))+eps)*eye(size(H));
w=H\ones(size(H,1),1);
if ~all(isfinite(w)) || abs(sum(w))<1e-15,return;end
w=w/sum(w);info(2)=sum(abs(w));
if max(abs(w))>200 || sum(abs(w))>400,return;end
trial=sol;trial.x=options.symmetryQ*(G*w);
[trial,~]=MapSolution(Wp,trial,1,options);[~,trial]=Actuator(Wp,trial,options);
if ~all(isfinite(trial.u),'all') || ~all(isfinite(trial.v),'all') || max([abs(trial.u(:));abs(trial.v(:))])>=5*cfg.windSpeed,return;end
[relative,absolute,res]=steady_stationary_residual(Wp,sys,trial,options);info(4)=relative;
if relative<.95*normalResidual && absolute<.95*normalAbsolute,candidate=trial;acceptedResidual=res;end
end
