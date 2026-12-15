function rhs=limited_face_flux_correction(phi,Fx,Fy)
% Conservative MUSCL/minmod deferred correction to donor-cell advection.
% Fx/Fy are signed mass fluxes through shared internal CV faces.
[nx,ny]=size(phi);sx=zeros(nx,ny);sy=sx;
sx(2:end-1,:)=minmod(phi(2:end-1,:)-phi(1:end-2,:),phi(3:end,:)-phi(2:end-1,:));
sy(:,2:end-1)=minmod(phi(:,2:end-1)-phi(:,1:end-2),phi(:,3:end)-phi(:,2:end-1));
deltaX=.5*Fx.*((Fx>=0).*sx(1:end-1,:)-(Fx<0).*sx(2:end,:));
deltaY=.5*Fy.*((Fy>=0).*sy(:,1:end-1)-(Fy<0).*sy(:,2:end));
rhs=zeros(nx,ny);
rhs(1:end-1,:)=rhs(1:end-1,:)-deltaX;
rhs(2:end,:)=rhs(2:end,:)+deltaX;
rhs(:,1:end-1)=rhs(:,1:end-1)-deltaY;
rhs(:,2:end)=rhs(:,2:end)+deltaY;
end
function s=minmod(a,b)
s=sign(a).*max(0,min(abs(a),sign(a).*b));
end
