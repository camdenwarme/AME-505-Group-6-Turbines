function [sol,sys]=Computesol(sys,sol,~,options)
if strcmp(options.linearSolver,'block_gmres')
 initial=[];if isfield(sol,'x'),initial=sol.x;end
 [sol.x,sys.linearSolverInfo]=solve_projected_block_gmres(sys.A,sys.b,options.nVelocity,initial,'ilutp');
else
 sol.x=sys.A\sys.b;
end
sys.pRCM=(1:size(sys.A,1))';
end
