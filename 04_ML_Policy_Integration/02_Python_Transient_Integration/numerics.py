"""Physical-time staggered-grid projection for the project's modified2D WFSim PDE.
Not the old pseudo-transient steady iteration. See README for transfer limits.
"""
from pathlib import Path
import os,time,json,csv,argparse,sys
ROOT=Path(__file__).resolve().parents[2];BASE=ROOT/'Global_Wind_260step_Comparison'
os.environ.setdefault('OPENBLAS_NUM_THREADS','1');os.environ.setdefault('OMP_NUM_THREADS','2')
import numpy as np
from scipy.fft import dct,idct
from scipy.ndimage import map_coordinates
from scipy.signal import fftconvolve
from scipy.io import savemat
from numba import njit
sys.path.insert(0,str(Path(__file__).resolve().parent))
from export_actors import load,act,SRC
D=130.;RHO=1.225;LAYOUT=np.array([[0,-125],[0,125],[500,-125],[500,125],[1000,-125],[1000,125]],float)
FORCE=1.8523038634539586;SLOPE=.044331002473704584;END=5.996343397527401
X0=-650.;Y0=-975.;LX=3250.;LY=1950.
def wrap(x):return (x+180)%360-180
@njit(cache=True)
def predict(u,v,lmu,lmv,dx,dy,dt,uin,vin):
 ny,nxp=u.shape;nx=nxp-1
 un=u.copy();vn=v.copy()
 # Upwind advective momentum, then implicit shear-dependent cross diffusion.
 for j in range(ny):
  jm=max(0,j-1);jp=min(ny-1,j+1)
  for i in range(1,nx):
   a=u[j,i];b=.25*(v[j,i-1]+v[j+1,i-1]+v[j,i]+v[j+1,i])
   gx=(u[j,i]-u[j,i-1])/dx if a>=0 else (u[j,i+1]-u[j,i])/dx
   gy=(u[j,i]-u[jm,i])/dy if b>=0 else (u[jp,i]-u[j,i])/dy
   un[j,i]=u[j,i]-dt*(a*gx+b*gy)
 for j in range(1,ny):
  for i in range(nx):
   im=max(0,i-1);ip=min(nx-1,i+1)
   a=.25*(u[j-1,i]+u[j-1,i+1]+u[j,i]+u[j,i+1]);b=v[j,i]
   left=v[j,im] if i>0 else 2*vin-v[j,0]
   gx=(v[j,i]-left)/dx if a>=0 else (v[j,ip]-v[j,i])/dx
   gy=(v[j,i]-v[j-1,i])/dy if b>=0 else (v[j+1,i]-v[j,i])/dy
   vn[j,i]=v[j,i]-dt*(a*gx+b*gy)
 # u diffusion in y: exact implicit tridiagonal solve for frozen eddy viscosity.
 for i in range(1,nx):
  cp=np.zeros(ny);rp=np.zeros(ny)
  for j in range(ny):
   aa=0.;cc=0.
   if j>0:
    lm=.5*(lmu[j,i]+lmu[j-1,i]);aa=dt*(1.5e-5+lm*lm*abs(u[j,i]-u[j-1,i])/dy)/(dy*dy)
   if j<ny-1:
    lm=.5*(lmu[j,i]+lmu[j+1,i]);cc=dt*(1.5e-5+lm*lm*abs(u[j+1,i]-u[j,i])/dy)/(dy*dy)
   diag=1+aa+cc
   if j>0:diag-=aa*cp[j-1]
   cp[j]=cc/diag;rp[j]=(un[j,i]+(aa*rp[j-1] if j>0 else 0))/diag
  un[ny-1,i]=rp[ny-1]
  for j in range(ny-2,-1,-1):un[j,i]=rp[j]+cp[j]*un[j+1,i]
 # v diffusion in x; left tangential velocity has a prescribed inlet ghost.
 for j in range(1,ny):
  cp=np.zeros(nx);rp=np.zeros(nx)
  for i in range(nx):
   aa=0.;cc=0.
   if i>0:
    lm=.5*(lmv[j,i]+lmv[j,i-1]);aa=dt*(1.5e-5+lm*lm*abs(v[j,i]-v[j,i-1])/dx)/(dx*dx)
   if i<nx-1:
    lm=.5*(lmv[j,i]+lmv[j,i+1]);cc=dt*(1.5e-5+lm*lm*abs(v[j,i+1]-v[j,i])/dx)/(dx*dx)
   diag=1+aa+cc
   if i>0:diag-=aa*cp[i-1]
   cp[i]=cc/diag;rp[i]=(vn[j,i]+(aa*rp[i-1] if i>0 else 0))/diag
  vn[j,nx-1]=rp[nx-1]
  for i in range(nx-2,-1,-1):vn[j,i]=rp[i]+cp[i]*vn[j,i+1]
 un[:,0]=uin;un[:,-1]=un[:,-2]
 vn[0,:]=vn[1,:];vn[-1,:]=vn[-2,:]
 return un,vn
from predict_parallel import predict_parallel as predict
from numba import set_num_threads
set_num_threads(2)

class Solver:
 def __init__(self,nx,ny,enabled=True):
  self.nx=nx;self.ny=ny;self.dx=LX/nx;self.dy=LY/ny;self.enabled=enabled
  self.u=np.full((ny,nx+1),8*np.cos(np.deg2rad(10)));self.v=np.full((ny+1,nx),8*np.sin(np.deg2rad(10)))
  self.xu=X0+np.arange(nx+1)*self.dx;self.yu=Y0+(np.arange(ny)+.5)*self.dy
  self.xv=X0+(np.arange(nx)+.5)*self.dx;self.yv=Y0+np.arange(ny+1)*self.dy
  kx=2*(np.cos(np.pi*(np.arange(nx)+.5)/nx)-1)/self.dx**2
  ky=2*(np.cos(np.pi*np.arange(ny)/ny)-1)/self.dy**2
  self.eig=kx[None,:]+2*ky[:,None]
  self.curve=np.genfromtxt(SRC/'physics/power_thrust_curve_130m.csv',delimiter=',',skip_header=1);self.curve[:,1]*=1000
  # Smooth outlet fringe,9.3D downstream of the last rotor;identical for both controllers.
  self.outlet_buffer_start=2210.;self.outlet_buffer_sigma=.5
  eta_u=np.clip((self.xu-self.outlet_buffer_start)/(2600-self.outlet_buffer_start),0,1)
  eta_v=np.clip((self.xv-self.outlet_buffer_start)/(2600-self.outlet_buffer_start),0,1)
  self.fringe_u=self.outlet_buffer_sigma*eta_u**2*(3-2*eta_u)
  self.fringe_v=self.outlet_buffer_sigma*eta_v**2*(3-2*eta_v)
  self.mixing(260)
 def mixing(self,direction):
  a=np.deg2rad(270-direction);co=np.cos(a);si=np.sin(a)
  def field(x,y):
   xx,yy=np.meshgrid(x,y);lm=np.zeros_like(xx)
   for tx,ty in LAYOUT:
    along=(xx-tx)*co+(yy-ty)*si;cross=-(xx-tx)*si+(yy-ty)*co
    mask=(along>.25*D)&(along<END*D)&(np.abs(cross)<=D/2)
    lm+=np.where(mask,SLOPE*(along-.25*D),0)
   rr=32.5;ix=int(np.ceil(rr/self.dx));iy=int(np.ceil(rr/self.dy));kx,ky=np.meshgrid(np.arange(-ix,ix+1)*self.dx,np.arange(-iy,iy+1)*self.dy)
   kernel=(kx*kx+ky*ky<=rr*rr).astype(float);kernel/=kernel.sum()
   return np.maximum(fftconvolve(lm,kernel,mode='same'),0)
  self.lmu=field(self.xu,self.yu);self.lmv=field(self.xv,self.yv)
 def sample(self,x,y):
  x=np.asarray(x);y=np.asarray(y)
  u=map_coordinates(self.u,[(y-Y0)/self.dy-.5,(x-X0)/self.dx],order=1,mode='nearest',prefilter=False)
  v=map_coordinates(self.v,[(y-Y0)/self.dy,(x-X0)/self.dx-.5],order=1,mode='nearest',prefilter=False)
  return u,v
 def project(self,dt):
  rhs=((self.u[:,1:]-self.u[:,:-1])/self.dx+2*(self.v[1:,:]-self.v[:-1,:])/self.dy)/dt
  f=dct(dct(rhs,type=4,axis=1,norm='ortho',workers=2),type=2,axis=0,norm='ortho',workers=2)
  p=idct(idct(f/self.eig,type=2,axis=0,norm='ortho',workers=2),type=4,axis=1,norm='ortho',workers=2)
  self.u[:,1:-1]-=dt*(p[:,1:]-p[:,:-1])/self.dx
  self.u[:,-1]+=dt*2*p[:,-1]/self.dx
  self.v[1:-1,:]-=dt*(p[1:,:]-p[:-1,:])/self.dy
  div=(self.u[:,1:]-self.u[:,:-1])/self.dx+2*(self.v[1:,:]-self.v[:-1,:])/self.dy
  mass=np.max(np.abs(div));relative=mass/max(1.,dt*np.max(np.abs(rhs)))
  assert mass<2e-10,('projection continuity',mass)
  return relative,mass
 def rotor(self,head,deposit=False,dt=0.):
  P=[];forceSum=np.zeros(2);deposited=np.zeros(2)
  for i,(tx,ty) in enumerate(LAYOUT):
   a=np.deg2rad(270-head[i]);normal=np.array([np.cos(a),np.sin(a)]);tangent=np.array([-normal[1],normal[0]])
   s=(np.arange(128)+.5)*D/128-D/2;x=tx+tangent[0]*s;y=ty+tangent[1]*s
   u,v=self.sample(x,y);speed=np.hypot(u,v);U=speed.mean();direction=(270-np.rad2deg(np.arctan2(v.mean(),u.mean())))%360
   cg=max(np.cos(np.deg2rad(wrap(direction-head[i]))),0.);ref=max(U,.01)
   for _ in range(60):
    ct=np.clip(np.interp(ref,self.curve[:,0],self.curve[:,2],left=0,right=0),0,.95)
    ind=.5*(1-np.sqrt(1-ct*cg*cg));new=U/max(1-ind,.5)
    if abs(new-ref)<1e-8:ref=new;break
    ref=.5*(new+ref)
   ct=np.clip(np.interp(ref,self.curve[:,0],self.curve[:,2],left=0,right=0),0,.95)
   ind=.5*(1-np.sqrt(1-ct*cg*cg));ctp=ct/max((1-ind)**2,.25)
   P.append(np.interp(ref,self.curve[:,0],self.curve[:,1],left=0,right=0)*cg**1.88)
   if deposit and self.enabled:
    un=np.maximum(u*normal[0]+v*normal[1],0)
    q=.5*RHO*FORCE*ctp*un*un*D/128
    for arr,fx,fy,comp,nval in [(self.u,0,.5,0,normal[0]),(self.v,.5,0,1,normal[1])]:
     ix=(x-X0)/self.dx-fx;iy=(y-Y0)/self.dy-fy;ii=np.floor(ix).astype(int);jj=np.floor(iy).astype(int);wx=ix-ii;wy=iy-jj
     impulses=-q*nval*dt/(RHO*self.dx*self.dy)
     for di in [0,1]:
      for dj in [0,1]:
       w=(wx if di else 1-wx)*(wy if dj else 1-wy)
       np.add.at(arr,(jj+dj,ii+di),impulses*w)
       deposited[comp]+=np.sum(-q*nval*w)
     forceSum[comp]+=np.sum(-q*nval)
  if deposit and self.enabled:assert np.allclose(forceSum,deposited,rtol=1e-12,atol=1e-8)
  return np.array(P)
 def advance(self,head,dt,direction):
  a=np.deg2rad(270-direction);uin=8*np.cos(a);vin=8*np.sin(a)
  self.u[:,0]=uin
  self.u,self.v=predict(self.u,self.v,self.lmu,self.lmv,self.dx,self.dy,dt,uin,vin)
  self.rotor(head,deposit=True,dt=dt)
  # Exact relaxation for du/dt=-sigma(x)*(u-Uambient) in the outlet buffer.
  # Pressure projection follows to retain the discrete modified continuity equation.
  self.u=uin+(self.u-uin)*np.exp(-self.fringe_u[None,:]*dt)
  self.v=vin+(self.v-vin)*np.exp(-self.fringe_v[None,:]*dt)
  rel,mass=self.project(dt)
  assert np.isfinite(self.u).all() and np.isfinite(self.v).all()
  assert max(np.max(np.abs(self.u)),np.max(np.abs(self.v)))<30,'Velocity bound exceeded'
  return rel,mass
 def nodal(self):
  u=np.empty((self.ny+1,self.nx+1));u[1:-1]=.5*(self.u[1:]+self.u[:-1]);u[0]=self.u[0];u[-1]=self.u[-1]
  v=np.empty_like(u);v[:,1:-1]=.5*(self.v[:,1:]+self.v[:,:-1]);v[:,0]=self.v[:,0];v[:,-1]=self.v[:,-1]
  return u.T.astype(np.float32),v.T.astype(np.float32)
