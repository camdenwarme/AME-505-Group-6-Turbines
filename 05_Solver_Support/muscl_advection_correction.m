function [cx,cy,flux]=muscl_advection_correction(Wp,sol)
% Same staggered face mass fluxes as native SpatialDiscr_Hybrid.
% Only the advected face value changes from donor-cell to MUSCL/minmod.
% At the fixed point M_upwind*x = b + correction is the limited FV scheme.
u=sol.u;v=sol.v;[nx,ny]=size(u);
rho=Wp.site.Rho;dx=Wp.mesh.dxx(1,1);dy=Wp.mesh.dyy(1,1);
assert(max(abs(Wp.mesh.dxx(:)-dx))<1e-9 && max(abs(Wp.mesh.dyy(:)-dy))<1e-9,...
    'MUSCL correction currently requires the declared uniform mesh.');
fxu=.5*rho*dy*(u(1:end-1,:)+u(2:end,:));
fyu=zeros(nx,ny-1);fyu(2:end,:)=.5*rho*dx*(v(2:end,2:end)+v(1:end-1,2:end));
fxv=zeros(nx-1,ny);fxv(:,2:end)=.5*rho*dy*(u(2:end,2:end)+u(2:end,1:end-1));
fyv=.5*rho*dx*(v(:,1:end-1)+v(:,2:end));
cx=limited_face_flux_correction(u,fxu,fyu);
cy=limited_face_flux_correction(v,fxv,fyv);
if nargout>2,flux=struct('xu',fxu,'yu',fyu,'xv',fxv,'yv',fyv);end
end
