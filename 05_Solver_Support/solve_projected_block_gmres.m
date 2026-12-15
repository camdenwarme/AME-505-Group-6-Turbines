function [x,stats]=solve_projected_block_gmres(A,b,nVelocity,x0,velocityMode)
% Solve the SAME coupled saddle-point system, with verified true residuals.
% Optional memory-saving alternative; does not alter A, b, or flow parameters.
% Velocity ILU and a pressure-Poisson commutator approximation precondition
% right-preconditioned GMRES. Pressure gauges are already removed from A.
if nargin<4 || isempty(x0),x0=zeros(size(b));end
if nargin<5,velocityMode='ilutp';end
timer=tic;n=size(A,1);v=1:nVelocity;p=nVelocity+1:n;
persistent preconditioner
reused=~isempty(preconditioner) && preconditioner.n==n && preconditioner.nVelocity==nVelocity ...
    && strcmp(preconditioner.mode,velocityMode) && preconditioner.age<8;
if ~reused
    M=A(v,v);G=A(v,p);C=A(p,v);F=A(p,p);
    d=diag(M);assert(all(d>0),'Positive momentum diagonal is required.');
    Dinv=spdiags(1./d,0,nVelocity,nVelocity);
    if strcmp(velocityMode,'nofill')
        [L,U]=ilu(M,struct('type','nofill','milu','row'));
    else
        assert(strcmp(velocityMode,'ilutp'),'Unknown velocity preconditioner.');
        [L,U]=ilu(M,struct('type','ilutp','droptol',1e-4,'thresh',0,'udiag',1));
    end
    Q=C*Dinv*G-F;Q=.5*(Q+Q');
    pressure=decomposition(Q,'chol');H=C*Dinv*M*Dinv*G;
    preconditioner=struct('n',n,'nVelocity',nVelocity,'mode',velocityMode,'age',0,...
        'L',L,'U',U,'C',C,'G',G,'pressure',pressure,'H',H);
end
L=preconditioner.L;U=preconditioner.U;C=preconditioner.C;G=preconditioner.G;
pressure=preconditioner.pressure;H=preconditioner.H;
preconditioner.age=preconditioner.age+1;
setupSeconds=toc(timer);
x=x0;flag=0;relres=Inf;iteration=[0 0];totalIterations=0;solves=0;
% MATLAB's M1/M2 syntax is left preconditioning. Form A*P^-1 explicitly
% so Krylov convergence refers to the true, unpreconditioned residual.
for refinement=1:3
    residual=b-A*x;
    if norm(residual,inf)<1e-11*max(1,norm(b,inf)) && norm(residual(p),inf)<1e-11*max(1,norm(b(p),inf)),break;end
    tolerance=max(5e-14,min(.1,1e-12*max(1,norm(b))/norm(residual)));
    [correction,flag,relres,iteration]=gmres(@(z)A*apply(z),residual,min(40,n),tolerance,20);
    totalIterations=totalIterations+max(0,iteration(1)-1)*min(40,n)+iteration(2);solves=solves+1;
    x=x+apply(correction);
end
res=A*x-b;relativeInf=norm(res,inf)/max(1,norm(b,inf));
pressureInf=norm(res(p),inf)/max(1,norm(b(p),inf));
stats=struct('flag',flag,'reportedResidual',relres,'iteration',iteration,...
    'velocityPreconditioner',velocityMode,...
    'preconditionerReused',reused,...
    'totalIterations',totalIterations,'refinementSolves',solves,...
    'relativeInf',relativeInf,'pressureRelativeInf',pressureInf,...
    'setupSeconds',setupSeconds,'totalSeconds',toc(timer));
valid=all(isfinite(x)) && relativeInf<1e-10 && pressureInf<1e-10;
if ~valid,preconditioner=[];disp(stats);
elseif totalIterations>60,preconditioner.age=8;end
assert(valid,...
    'AME505:LinearTolerance','Block GMRES did not satisfy the true momentum/continuity residual checks.');

    function y=apply(rhs)
        w=U\(L\rhs(v));
        z=pressure\(C*w-rhs(p));
        z=pressure\(H*z);
        y=[w-U\(L\(G*z));z];
    end
end
