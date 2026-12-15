function [sol,sys] = Computesol(sys,sol,it,options)
% COMPUTESOL  This function solves A*x=b for x to obtain the flow fields.

    % AME505 exact geometric-symmetry reduction; no reference powers enter here.
    if isfield(options,'symmetryQ')
        Q=options.symmetryQ;Ar=Q'*sys.A*Q;br=Q'*sys.b;
        if isfield(options,'linearSolver') && strcmp(options.linearSolver,'block_gmres')
            initial=[];
            if isfield(sol,'x') && numel(sol.x)==size(Q,1),initial=Q'*sol.x;end
            [xr,sys.linearSolverInfo]=solve_projected_block_gmres(Ar,br,sum(options.symmetryCounts(1:2)),initial);
            sys.pRCM=(1:size(Ar,1))'; % Valid nonempty identity order for native time-step bookkeeping.
            sol.x=Q*xr;return
        end
        if numel(sys.pRCM)~=size(Ar,1),sys.pRCM=symrcm(Ar);end
        p=sys.pRCM;xr=zeros(size(Ar,1),1);xr(p)=Ar(p,p)\br(p);
        sol.x=Q*xr;return
    end

    % Import variables
    k               = sol.k;
    input           = sol.turbInput;
    Projection      = options.Projection;
    exportLinearSol = options.exportLinearSol;

    % Find the solution
    if  Projection
        % Solve by projecting away the continuity equation
        if (it==1 && k==1)
            % Define initial condition
            sol.alpha = sys.Qsp\([vec(sol.u(3:end-1,2:end-1)');vec(sol.v(2:end-1,3:end-1)')]-sys.Bsp);
        end
        beta                  = 1/4*input.CT_prime;
        Ft                    = sys.At*sol.alpha + sys.Bt*[beta;input.phi] + sys.St;
        sol.alpha(sys.pRCM,1) = sys.Et(sys.pRCM,sys.pRCM)\Ft(sys.pRCM);
        sol.x                 = sys.Qsp*sol.alpha + sys.Bsp;

        if  exportLinearSol
            if (it==1 && k==1);sol.dalpha = zeros(size(sys.Qsp,2),1);end
            dbeta                   = 1/4*input.dCT_prime;
            Ftl                     = sys.Atl*sol.dalpha + sys.Btl*[dbeta;input.dphi];
            sol.dalpha(sys.pRCM,1)  = sys.Etl(sys.pRCM,sys.pRCM)\Ftl(sys.pRCM);
            sol.dx                  = sys.Qsp*sol.dalpha;
        end

    else
        % Otherwise, it is the simple solution x = A\b
        sol.x(sys.pRCM,1) = sys.A(sys.pRCM,sys.pRCM)\sys.b(sys.pRCM);

        if  exportLinearSol
            if (it==1 && k==1); sol.dx = zeros(size(sys.Al,2),1);end
            bll                 = sys.Al*sol.dx+sys.bl;
            sol.dx(sys.pRCM,1)  = sys.A(sys.pRCM,sys.pRCM)\bll(sys.pRCM);
        end
    end
end
