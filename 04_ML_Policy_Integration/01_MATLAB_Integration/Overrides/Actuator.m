function [output,sol]=Actuator(Wp,sol,~)
% Rotated 2D actuator line. Force integrates per unit vertical depth.
% Same 130m package power/Ct targets; no prior 198m power fitting.
nx=Wp.mesh.Nx;ny=Wp.mesh.Ny;[xp,yp,xu,yv]=staggered_field_coordinates(Wp);
Fu=griddedInterpolant({xu,yp},sol.u,'linear','nearest');
Fv=griddedInterpolant({xp,yv},sol.v,'linear','nearest');
P=zeros(6,1);U=P;Ur=P;Ctprime=P;gamma=P;
Sm.x=sparse(nx-3,ny-2);Sm.y=sparse(nx-2,ny-3);Sm.dx=Sm.x;Sm.dy=Sm.y;
D=Wp.turbine.Drotor;ds=D/128;s=((1:128)-.5)*ds-D/2;
for i=1:6
 head=sol.turbInput.heading(i);alpha=deg2rad(270-head);normal=[cos(alpha),sin(alpha)];tangent=[-normal(2),normal(1)];
 x=Wp.turbine.Crx(i)+tangent(1)*s;y=Wp.turbine.Cry(i)+tangent(2)*s;
 u=Fu(x,y);v=Fv(x,y);speed=hypot(u,v);U(i)=mean(speed);
 direction=mod(270-atan2d(mean(v),mean(u)),360);g=mod(direction-head+180,360)-180;gamma(i)=g;
 cg=max(cosd(g),0);ref=max(U(i),.01);
 for j=1:60
  ct=interp1(Wp.turbine.curve(:,1),Wp.turbine.curve(:,3),ref,'linear',0);ct=max(0,min(ct,.95));
  a=.5*(1-sqrt(1-ct*cg^2));next=U(i)/max(1-a,.5);
  if abs(next-ref)<1e-8,ref=next;break;end
  ref=.5*(next+ref);
 end
 Ur(i)=ref;ct=interp1(Wp.turbine.curve(:,1),Wp.turbine.curve(:,3),ref,'linear',0);ct=max(0,min(ct,.95));
 a=.5*(1-sqrt(1-ct*cg^2));Ctprime(i)=ct/max((1-a)^2,.25);
 un=max(u*normal(1)+v*normal(2),0);
 q=.5*Wp.site.Rho*Wp.turbine.forcescale*Ctprime(i).*un.^2*ds;
 Sm.x=Sm.x+deposit(x,y,-q*normal(1),xu,yp,3,2,nx-3,ny-2);
 Sm.y=Sm.y+deposit(x,y,-q*normal(2),xp,yv,2,3,nx-2,ny-3);
 P(i)=interp1(Wp.turbine.curve(:,1),Wp.turbine.curve(:,2),ref,'linear',0)*cg^1.88;
end
sol.turbine=struct('power',P,'diskSpeed',U,'referenceSpeed',Ur,'CT_prime',Ctprime,'localYawDeg',gamma);
output.Sm=Sm;
end
function S=deposit(x,y,f,xgrid,ygrid,xstart,ystart,nx,ny)
dx=xgrid(2)-xgrid(1);dy=ygrid(2)-ygrid(1);
ix=(x-xgrid(1))/dx+1;iy=(y-ygrid(1))/dy+1;
a=floor(ix);b=floor(iy);wx=ix-a;wy=iy-b;
rr=[];cc=[];vv=[];
for i=0:1
 for j=0:1
  w=(i*wx+(1-i)*(1-wx)).*(j*wy+(1-j)*(1-wy));
  rr=[rr,a+i-xstart+1];cc=[cc,b+j-ystart+1];vv=[vv,f.*w]; %#ok<AGROW>
 end
end
assert(all(rr>=1 & rr<=nx & cc>=1 & cc<=ny));
S=sparse(rr,cc,vv,nx,ny);
end
