function [relative,absolute,res]=steady_stationary_residual(Wp,sys,sol,options)
% True residual of the nonlinear steady operator; no pseudo-time term.
Wp.sim.startUniform=false;sol.k=1;
[~,check]=Make_Ax_b(Wp,sys,sol,options);
res=check.A*sol.x-check.b;rhs=check.b;
if isfield(options,'symmetryQ'),res=options.symmetryQ'*res;rhs=options.symmetryQ'*rhs;end
absolute=norm(res,inf);relative=absolute/max(1,norm(rhs,inf));
end
