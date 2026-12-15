function [output,sol] = Actuator(Wp,sol,options)
% Adapted from TU Delft WFSim Actuator.m, MIT license, pinned vendor source.
% AME505 changes: fractional rotor weights; project Cp/Ct table; scalar
% single-turbine inversion for reference speed; no copied empirical power gain.
% The upstream WFSim lateral-force placement (three rows) is retained explicitly.
assert(~options.Linearversion && ~options.Projection,'Nonlinear nonprojected branch only.');
nx=Wp.mesh.Nx; ny=Wp.mesh.Ny; n=Wp.turbine.N;
Sm.x=sparse(nx-3,ny-2); Sm.y=sparse(nx-2,ny-3);
Sm.dx=Sm.x; Sm.dy=Sm.y;
P=zeros(n,1); U=zeros(n,1); Uref=U; CTp=U;
centered=isfield(Wp.turbine,'actuatorSampling') && strcmp(Wp.turbine.actuatorSampling,'centered_faces');
if centered,assert(all(abs(sol.turbInput.phi)<1e-12),'Centered actuator is verified for zero yaw only.');end
for i=1:n
    ix=Wp.mesh.xline(i); j=Wp.mesh.yline{i}; jv=Wp.mesh.ylinev{i};
    w=Wp.turbine.weights{i};
    if centered
        assert(ix>=3 && ix+1<=nx-1,'Centered actuator must lie inside the active momentum grid.');
        u=.5*(sol.u(ix,j)+sol.u(ix+1,j));
    else
        u=sol.u(ix,j);
    end
    v=0.5*(sol.v(ix,jv(1:end-1))+sol.v(ix,jv(2:end)));
    speed=hypot(u,v); U(i)=sum(w.*speed)/sum(w);
    % This inversion is a non-yawed 1D induction approximation, not a measurement.
    ref=max(U(i),0.01);
    for it=1:40
        ct=interp1(Wp.turbine.curve(:,1),Wp.turbine.curve(:,3),ref,'linear',0);
        ct=max(0,min(ct,0.95)); a=0.5*(1-sqrt(1-ct));
        next=U(i)/(1-a);
        if abs(next-ref)<1e-8, ref=next; break; end
        ref=0.5*(ref+next);
    end
    Uref(i)=ref;
    ct=interp1(Wp.turbine.curve(:,1),Wp.turbine.curve(:,3),ref,'linear',0);
    cp=interp1(Wp.turbine.curve(:,1),Wp.turbine.curve(:,2),ref,'linear',0);
    ct=max(0,min(ct,0.95)); cp=max(0,cp);
    a=0.5*(1-sqrt(1-ct)); CTp(i)=ct/(1-a)^2;
    yaw=sol.turbInput.phi(i); un=cosd(yaw)*speed;
    if Wp.turbine.disabled, CTp(i)=0; cp=0; end
    thrust=Wp.turbine.forcescale*0.5*Wp.site.Rho*CTp(i)*un.^2;
    fx=thrust*cosd(yaw); fy=thrust*sind(yaw);
    if centered
        Sm.x(ix-2,j-1)=Sm.x(ix-2,j-1)-.5*(fx.*w);
        Sm.x(ix-1,j-1)=Sm.x(ix-1,j-1)-.5*(fx.*w);
    else
        Sm.x(ix-2,j-1)=Sm.x(ix-2,j-1)-(fx.*w);
    end
    % Native WFSim sign and empirical three-row lateral deposition retained.
    for row=ix-1:ix+1
        Sm.y(row,j(2:end)-2)=Sm.y(row,j(2:end)-2)+(fy(2:end).*w(2:end));
    end
    area=pi*Wp.turbine.Drotor^2/4;
    P(i)=min(1e7,Wp.turbine.powerscale*0.5*Wp.site.Rho*area*cp*ref^3*cosd(yaw)^Wp.turbine.yawPowerExponent);
end
sol.turbine.power=P; sol.turbine.CT_prime=CTp;
sol.turbine.diskSpeed=U; sol.turbine.referenceSpeed=Uref;
output.Sm=Sm;
end
