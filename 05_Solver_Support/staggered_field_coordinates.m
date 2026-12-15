function [xp,yp,xu,yv]=staggered_field_coordinates(Wp)
% Coordinates inferred from B1/B2 gradients and MapSolution's array indexing.
% u(i,j) lies between p(i-1,j) and p(i,j); v between p(i,j-1),p(i,j).
% Native mesh.ldxx2/ldyy2 instead contain FORWARD midpoint labels.
xp=Wp.mesh.ldxx(:,1);yp=Wp.mesh.ldyy(1,:);
xu=[xp(1)-(xp(2)-xp(1))/2;(xp(1:end-1)+xp(2:end))/2];
yv=[yp(1)-(yp(2)-yp(1))/2,(yp(1:end-1)+yp(2:end))/2];
end
