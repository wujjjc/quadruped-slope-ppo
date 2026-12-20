// Reduced, slope-frame SRBD for a prescribed diagonal trot. C++17, no external engine.
// Contact-wrench abstraction inspired by Di Carlo et al. IROS 2018.
// The two massless stance legs transmit forces; the swing pair is kinematic.
#include <cmath>
#include <algorithm>
using std::sin;using std::cos;
static double lim(double x,double a,double b){return std::min(b,std::max(a,x));}
static double sq(double x){return x*x;}

// Per-environment state [0:12] pose/twist, [12:16] stance xy, [16] integral,
// [17:23] previous bounded residual, [23] dead, [24:28] previous contact xy.
// Domain [m,mu,gain,drag,grade,force_x,c1,c2,switch,push_start,push_end,side].
extern "C" void step(int n,int t,const double *p,const double *d,double *S,
                    const float *A,float *O,float *R,double *D,int advance){
 const double dt=p[0], h=dt/p[1], m0=p[3], z0=p[4], L=p[5],W=p[6],g=p[7];
 const int H=int(p[2]); const double T=H*dt;
 for(int i=0;i<n;i++){
  const double *b=d+12*i;double *s=S+28*i,*out=D+26*i;float *o=O+21*i;
  const double m=b[0],mu=b[1],gain=b[2],drag=b[3],slope=b[4];
  const int k=t%H; const double side=((t/H)%2?-1:1)*b[11],cmd=b[(t<b[8])?6:7];
  const double fxext=(t>=b[9]&&t<b[10])?b[5]:0;
  double &x=s[0],&y=s[1],&z=s[2],&vx=s[3],&vy=s[4],&vz=s[5],
         &r=s[6],&q=s[7],&yaw=s[8],&wx=s[9],&wy=s[10],&wz=s[11];
  const double dx0=L*cos(yaw)-side*W*sin(yaw),dy0=L*sin(yaw)+side*W*cos(yaw);
  if(!advance){
   if(k==0&&s[23]==0){
    for(int j=0;j<4;j++)s[24+j]=s[12+j];
    double offset=lim(vx*T/2+p[21]*(vx-cmd),-.135,.135);
    double lat=lim(vy*(T/2+p[21]),-.08,.08);
    s[12]=x+dx0+offset; s[13]=y+dy0+lat;s[14]=x-dx0+offset;s[15]=y-dy0+lat;
    if(t==0){s[24]=x+L;s[25]=y-side*W;s[26]=x-L;s[27]=y+side*W;}
   }
   double obs[]={cmd/1.5,2*(cmd-vx),2*vy,3*vz,10*(z-z0),3*r,3*q,3*yaw,.4*wx,.4*wy,.4*wz,
                 side,2.*k/H-1,6*((s[12]+s[14])/2-x),6*((s[13]+s[15])/2-y)};
   for(int j=0;j<15;j++)o[j]=float(lim(obs[j],-5,5));
   for(int j=0;j<6;j++)o[15+j]=float(s[17+j]);
   continue;
  }
  std::fill(out,out+26,0.); out[0]=cmd; out[1]=side;out[2]=fxext;
  if(s[23]){R[i]=p[41];continue;}
  double a[6],eff=0,slew=0;
  for(int j=0;j<6;j++){a[j]=A[6*i+j];eff+=sq(a[j]);slew+=sq(a[j]-s[17+j]);s[17+j]=a[j];}
  const double err=cmd-vx;
  s[16]=lim(p[23]*s[16]+dt*err,-p[24],p[24]);
  const double dx=(s[12]-s[14])/2,dy=(s[13]-s[15])/2,dd=dx*dx+dy*dy;
  for(int j=0;j<int(p[1]);j++){
   const double cx=(s[12]+s[14])/2-x,cy=(s[13]+s[15])/2-y;
   const double X=p[11]*(cmd-vx)+p[22]*s[16],Y=-p[12]*vy,Z=m0*g+p[13]*(z0-z)-p[14]*vz;
   const double U=-p[15]*r-p[16]*wx,V=-p[17]*q-p[18]*wy,B=-p[19]*yaw-p[20]*wz;
   const double delta=((U-cy*Z-z*Y)*dy-(V+cx*Z+z*X)*dx)/(2*dd);
   const double turn=(B-cx*Y+cy*X)/(2*dd);
   double f[6];
   for(int leg=0;leg<2;leg++){
    int u=3*leg;double sign=1-2*leg;
    double ax=gain*(X/2-sign*dy*turn+p[25]*a[u]),ay=gain*(Y/2+sign*dx*turn+p[26]*a[u+1]);
    double az=lim(gain*(Z/2+sign*delta+p[27]*a[u+2]),0,p[28]);
    double scale=std::min(1.,mu*az/(std::sqrt(ax*ax+ay*ay)+1e-12));
    f[u]=scale*ax;f[u+1]=scale*ay;f[u+2]=az;
    out[9+leg]+=double(scale<.99999)/p[1];
    for(int l=0;l<3;l++)out[3+u+l]+=f[u+l]/p[1];
    // Equivalent ideal stance torques -J^T f. FK x = l*sin(a)+l*sin(a+b).
    // Foot vector in yaw-aligned hip frame; roll/pitch terms linearized.
    const double sy=sign*side*W,sx=sign*L,c=cos(yaw),sn=sin(yaw);
    double rx=s[12+2*leg]-x,ry=s[13+2*leg]-y;
    double fx=c*f[u]+sn*f[u+1],fy=-sn*f[u]+c*f[u+1],fz=f[u+2];
    double Xh=c*rx+sn*ry-sx,Yh=-sn*rx+c*ry-sy,Hh=z+r*sy-q*sx;
    double len=std::hypot(Yh,Hh),ll=p[42];
    double beta=-std::acos(lim((sq(Xh)+sq(len))/(2*ll*ll)-1,-1,1));
    double alpha=std::atan2(Xh,len)-beta*.5,ab=std::atan2(Yh,Hh);
    const double forceL=fy*sin(ab)-fz*cos(ab);
    out[11+u]+=-(Hh*fy+Yh*fz)/p[1];
    out[12+u]+=-(len*fx-Xh*forceL)/p[1];
    out[13+u]+=-(ll*cos(alpha+beta)*fx-ll*sin(alpha+beta)*forceL)/p[1];
    // Optional cross-check: advance the same SRBD with foot forces recovered
    // from the instantaneous joint torques. No averaging before inversion.
#ifdef TORQUE_REPLAY
    const double ca=cos(ab),sa=sin(ab),lc=ll*cos(alpha+beta),ls=ll*sin(alpha+beta);
    const double tau0=-(Hh*fy+Yh*fz),tau1=-len*fx+Xh*forceL,tau2=-lc*fx+ls*forceL;
    const double det=Xh*lc-len*ls;
    if(std::abs(det)<1e-10||len<1e-10){s[23]=1;break;}
    const double gx=(ls*tau1-Xh*tau2)/det,gl=(lc*tau1-len*tau2)/det;
    const double gy=sa*gl-ca*tau0/len;
    f[u]=c*gx-sn*gy;f[u+1]=sn*gx+c*gy;f[u+2]=-ca*gl-sa*tau0/len;
#endif
    out[17+leg]=std::max(out[17+leg],std::hypot(Xh,len)/(2*ll));
    out[19+u]=ab; out[20+u]=alpha; out[21+u]=beta;
   }
   const double Fx=f[0]+f[3],Fy=f[1]+f[4],Fz=f[2]+f[5];
   const double tx=cy*Fz+dy*(f[2]-f[5])+z*Fy;
   const double ty=-cx*Fz-dx*(f[2]-f[5])-z*Fx;
   const double tz=cx*Fy-cy*Fx+dx*(f[1]-f[4])-dy*(f[0]-f[3]);
   vx+=h*((Fx+fxext-drag*vx)/m-g*sin(slope));vy+=h*(Fy-drag*vy)/m;vz+=h*(Fz/m-g*cos(slope));
   wx+=h*tx/p[8];wy+=h*ty/p[9];wz+=h*tz/p[10];
   x+=h*vx;y+=h*vy;z+=h*vz;r+=h*wx;q+=h*wy;yaw+=h*wz;
  }
  s[23]=(std::max(std::abs(r),std::abs(q))>p[29]||std::abs(yaw)>p[30]||z<p[31]||z>p[32]
       ||std::max(out[17],out[18])>1.0);
  R[i]=s[23]?p[41]:p[33]*std::exp(-sq(vx-cmd)/p[34])-p[35]*sq(vy)-p[36]*(sq(r)+sq(q))
       -p[37]*sq(z-z0)-p[38]*(sq(wx)+sq(wy)+sq(wz))-p[39]*eff/6-p[40]*slew/6;
  out[25]=slew/6;
 }
}
