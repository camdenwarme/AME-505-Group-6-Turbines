function [A,b]=implicit_actuator_linearization(A,b,Sm,sol,Wp)
% For sink S(u)=-K*u^2, use positive approximate -dS/du=2*K*|u|.
% Add D to LHS and D*u_old to RHS. At a fixed point these cancel EXACTLY;
% thus the stationary nonlinear equations and all physical parameters stay fixed.
% Ct's nonlocal velocity derivative is omitted from this approximate Jacobian.
u=sol.u(3:end-1,2:end-1);
diagonal=reshape((2*abs(Sm.x)./max(abs(u),.5))',[],1);
old=reshape(u',[],1);n=Wp.Nu;
A(1:n,1:n)=A(1:n,1:n)+spdiags(diagonal,0,n,n);
b(1:n)=b(1:n)+diagonal.*old;
end
