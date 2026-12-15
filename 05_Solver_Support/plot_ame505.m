function plot_ame505(r)
% Rainbow contour, actual native staggered mesh, and per-turbine power plots.
cfg=r.cfg; wp=r.Wp; s=r.sol; out=r.outputFolder;
timeLabel='Time (s)';timePrefix='t';meanLabel=sprintf('Mean %.0f-%.0f s',cfg.averageStart,cfg.duration);
if isfield(r,'historyType') && strcmp(r.historyType,'pseudo_time_not_physical_time')
    timeLabel='Pseudo-time (s), steady iterations';timePrefix='pseudo-t';meanLabel='Mean of last 10 steady iterations';
    write_steady_manifest(r);
end
[x,y,xu,yv]=staggered_field_coordinates(wp);
left=xu(wp.mesh.xline)+cfg.domainD(1)*cfg.D;right=left;count=ones(6,1);
if isfield(wp.turbine,'actuatorSampling') && strcmp(wp.turbine.actuatorSampling,'centered_faces')
    right=xu(wp.mesh.xline+1)+cfg.domainD(1)*cfg.D;count(:)=2;
end
positions=table((1:6)',cfg.layoutD(:,1)*cfg.D,.5*(left+right),cfg.layoutD(:,2)*cfg.D,left,right,count,...
    'VariableNames',{'Turbine','NominalX_m','DiscreteSourceX_m','Y_m','LeftFaceX_m','RightFaceX_m','SourceFaceCount'});
writetable(positions,fullfile(out,'actuator_grid_positions.csv'));
x=x/cfg.D+cfg.domainD(1);y=y/cfg.D+cfg.domainD(3);
xu=xu/cfg.D+cfg.domainD(1);yv=yv/cfg.D+cfg.domainD(3);
[X,Y]=meshgrid(x,y);
% Clamp the half-cell boundary queries consistently with zero-gradient BCs.
uc=interp2(y,xu,s.u,Y,min(max(X,min(xu)),max(xu)),'linear');
vc=interp2(yv,x,s.v,min(max(Y,min(yv)),max(yv)),X,'linear');
speed=hypot(uc,vc); speed(~isfinite(speed))=NaN;
f=figure('Visible',cfg.visible,'Color','w','Position',[50 50 1250 620]);
contourf(X,Y,speed,40,'LineColor','none'); hold on; colormap(f,jet(256));
c=colorbar; c.Label.String='Speed magnitude (m/s)'; clim([0 cfg.windSpeed*1.15]);
drawTurbines(cfg,wp); axis equal tight; xlabel('x / D'); ylabel('y / D');
title(sprintf('WFSim 2D | %d x %d | %s = %.0f s | total P = %.3f MW',cfg.Nx,cfg.Ny,timePrefix,s.time,sum(r.power_W(end,:))/1e6));
exportgraphics(f,fullfile(out,'velocity_contour.png'),'Resolution',180); savefig(f,fullfile(out,'velocity_contour.fig')); close(f);
plot_steady_mesh(cfg,wp,out);
f=figure('Visible',cfg.visible,'Color','w','Position',[50 50 1100 700]);
tiledlayout(2,1);nexttile;plot(r.times,r.power_W/1e6,'LineWidth',1.2);grid on;
ylabel('Turbine power (MW)');legend('T1','T2','T3','T4','T5','T6','Location','eastoutside');
nexttile;plot(r.times,sum(r.power_W,2)/1e6,'k','LineWidth',1.5);grid on;
xlabel(timeLabel);ylabel('Farm power (MW)');
exportgraphics(f,fullfile(out,'power_history.png'),'Resolution',180);close(f);
f=figure('Visible',cfg.visible,'Color','w');bar(r.summary.Turbine,r.summary.Mean_MW);grid on;
xlabel('Turbine');ylabel('Mean power (MW)');title(sprintf('%s | total %.3f MW',meanLabel,r.total.Mean_MW));
exportgraphics(f,fullfile(out,'mean_turbine_power.png'),'Resolution',180);close(f);
end

function drawTurbines(cfg,wp)
[~,~,xu]=staggered_field_coordinates(wp);
sourceX=xu(wp.mesh.xline)/cfg.D+cfg.domainD(1);
centered=isfield(wp.turbine,'actuatorSampling') && strcmp(wp.turbine.actuatorSampling,'centered_faces');
for i=1:6
    x=cfg.layoutD(i,1);y=cfg.layoutD(i,2);
    % Native WFSim keeps a y-aligned line and changes forces; do NOT draw a rotated disk.
    plot([x x],y+[-.5 .5],'k-','LineWidth',2,'HandleVisibility','off');
    plot([sourceX(i) sourceX(i)],y+[-.5 .5],'m--','LineWidth',1.3,'HandleVisibility','off');
    if centered
        xr=xu(wp.mesh.xline(i)+1)/cfg.D+cfg.domainD(1);
        plot([xr xr],y+[-.5 .5],'m--','LineWidth',1.3,'HandleVisibility','off');
    end
    text(x+.12,y+.65,sprintf('T%d',i),'Color','k','FontWeight','bold');
end
h1=plot(nan,nan,'k-','LineWidth',2);h2=plot(nan,nan,'m--','LineWidth',1.3);
label='Discrete u-source';if centered,label='Source faces (centroid at rotor)';end
legend([h1 h2],{'Nominal rotor',label},'Location','northeast','FontSize',8);
end
