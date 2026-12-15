function [Q,counts]=reflection_symmetry_basis(Wp)
% Orthonormal basis for the symmetric steady branch of this mirror layout.
% u,p are even, v is odd. Native two pressure gauge removals are a mirror pair.
nx=Wp.mesh.Nx;ny=Wp.mesh.Ny;
Qu=kron(speye(nx-3),basis(ny-2,1));
Qv=kron(speye(nx-2),basis(ny-3,-1));
Qp=blkdiag(kron(speye(nx-3),basis(ny-2,1)),basis(ny-4,1));
Q=blkdiag(Qu,Qv,Qp);
counts=[size(Qu,2),size(Qv,2),size(Qp,2)];
assert(size(Q,1)==Wp.Nu+Wp.Nv+(nx-2)*(ny-2)-2);
end
function H=basis(n,parity)
i=(1:n)';j=min(i,n+1-i);v=ones(n,1)/sqrt(2);
if parity<0,v(i>(n+1)/2)=-v(i>(n+1)/2);end
if mod(n,2)==1
    if parity>0,v((n+1)/2)=1;else,v((n+1)/2)=0;end
end
H=sparse(i,j,v,n,ceil(n/2));
if parity<0 && mod(n,2)==1,H(:,end)=[];end
end
