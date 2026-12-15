function plot_steady_mesh(cfg,wp,out)
% Actual primary grid plus a fixed-cell-count close-up; no grid subsampling.
[x,y,xu]=staggered_field_coordinates(wp);
x=x/cfg.D+cfg.domainD(1);y=y/cfg.D+cfg.domainD(3);
xu=xu/cfg.D+cfg.domainD(1);h=median(diff(x));
f=figure('Visible',cfg.visible,'Color','w','Position',[50 50 1250 620]);
a=axes(f,'Position',[.07 .14 .65 .77]);
gridLines(a,x,y,[x(1) x(end)],[y(1) y(end)]);hold(a,'on');
for i=1:6,source(i);text(cfg.layoutD(i,1)+.12,cfg.layoutD(i,2)+.65,sprintf('T%d',i),'FontWeight','bold');end
axis(a,'equal');xlim(a,[x(1) x(end)]);ylim(a,[y(1) y(end)]);
xlabel(a,'x / D');ylabel(a,'y / D');
title(a,sprintf('All primary grid lines | %d x %d',cfg.Nx,cfg.Ny));
b=axes(f,'Position',[.79 .15 .17 .74]);
cx=cfg.layoutD(1,1);cy=cfg.layoutD(1,2);
xrange=cx+[-3 3]*h;yrange=cy+[-6 6]*h;
gridLines(b,x(x>=xrange(1)-1e-12 & x<=xrange(2)+1e-12),...
    y(y>=yrange(1)-1e-12 & y<=yrange(2)+1e-12),xrange,yrange);
hold(b,'on');source(1);axis(b,'equal');xlim(b,xrange);ylim(b,yrange);
xlabel(b,'x / D');ylabel(b,'y / D');title(b,{'T1 cell close-up',sprintf('h/D = %.5g',h)});
exportgraphics(f,fullfile(out,'mesh.png'),'Resolution',180);close(f);
    function source(i)
        xx=cfg.layoutD(i,1);yy=cfg.layoutD(i,2);
        plot([xx xx],yy+[-.5 .5],'k-','LineWidth',1.7);
        faces=xu(wp.mesh.xline(i));
        if isfield(wp.turbine,'actuatorSampling') && strcmp(wp.turbine.actuatorSampling,'centered_faces')
            faces=[faces xu(wp.mesh.xline(i)+1)];
        end
        for face=faces,plot([face face],yy+[-.5 .5],'m--','LineWidth',1.1);end
    end
end
function gridLines(a,x,y,xrange,yrange)
vx=[x;x;nan(size(x))];vy=[yrange(1)+zeros(size(x));yrange(2)+zeros(size(x));nan(size(x))];
plot(a,vx(:),vy(:),'Color',[.75 .75 .75],'LineWidth',.4);hold(a,'on');
hy=[y;y;nan(size(y))];hx=[xrange(1)+zeros(size(y));xrange(2)+zeros(size(y));nan(size(y))];
plot(a,hx(:),hy(:),'Color',[.75 .75 .75],'LineWidth',.4);
end
