#ifndef GEFC_RBF_BFGS_H
#define GEFC_RBF_BFGS_H
#include <vector>
#include <cmath>
#include <algorithm>
#include <limits>
#include <cstdio>
namespace rbf_bfgs {
using V=std::vector<double>;
inline double dot(const V&a,const V&b){double s=0;for(size_t i=0;i<a.size();++i)s+=a[i]*b[i];return s;}
// Parameters: centers, output weights, log variances (one shared or one per node).
inline double objective(const V&p,V&g,const V&x,const V&y,int d,int h,int o,bool local,double lambda){
 const size_t c=size_t(d)*h,w=c+size_t(h)*o,n=y.size()/o; g.assign(p.size(),0); V phi(h),q(h),inv(h),err(o); double loss=0;
 for(int j=0;j<h;++j){double s=p[w+(local?j:0)];if(!std::isfinite(s)||std::abs(s)>600||s<std::log(local?1e-3:1e-8))return INFINITY;inv[j]=std::exp(-s);}
 for(size_t i=0;i<n;++i){
  for(int j=0;j<h;++j){double z=0;for(int k=0;k<d;++k){double t=x[i*d+k]-p[j*d+k];z+=t*t;}q[j]=0.5*z*inv[j];phi[j]=std::exp(-q[j]);}
  for(int a=0;a<o;++a){double f=0;for(int j=0;j<h;++j)f+=p[c+j*o+a]*phi[j];err[a]=f-y[i*o+a];loss+=err[a]*err[a];}
  for(int j=0;j<h;++j){double t=0;for(int a=0;a<o;++a){g[c+j*o+a]+=2*err[a]*phi[j];t+=2*err[a]*p[c+j*o+a];}if(phi[j]==0)continue;t*=phi[j];for(int k=0;k<d;++k)g[j*d+k]+=t*(x[i*d+k]-p[j*d+k])*inv[j];g[w+(local?j:0)]+=t*q[j];}
 }
 loss/=n;for(double &v:g)v/=n;for(size_t k=c;k<w;++k){loss+=lambda*p[k]*p[k];g[k]+=2*lambda*p[k];}return loss;
}
inline bool refine(V&centers,V&variances,V&weights,const V&x,const V&y,int d,int h,int o,bool local,int iters,double tol,double lambda){
 V p=centers;p.insert(p.end(),weights.begin(),weights.end());double sum=0;for(double v:variances)sum+=v;
 for(int j=0;j<(local?h:1);++j){double v=sum;if(local){v=0;for(int k=0;k<d;++k)v+=variances[j*d+k];v=std::max(v,1e-3);}else if(v<1e-8)v=1e-3;p.push_back(std::log(v));}
 size_t m=p.size(); if(m>3000){fprintf(stderr,"RBF_BFGS: parameter limit 3000 exceeded\n");return false;}
 V H(m*m,0),g,ng,dir(m),np(m),s(m),z(m),Hz(m);for(size_t i=0;i<m;++i)H[i*m+i]=1;
 auto eval=[&](const V&a,V&b){return objective(a,b,x,y,d,h,o,local,lambda);};double f=eval(p,g),initial=f;if(!std::isfinite(f)||!std::isfinite(dot(g,g)))return false;
 int iter=0;for(;iter<iters;++iter){if(std::sqrt(dot(g,g))<=tol)break;
 for(size_t i=0;i<m;++i){dir[i]=0;for(size_t j=0;j<m;++j)dir[i]-=H[i*m+j]*g[j];}double slope=dot(g,dir);
 if(!std::isfinite(slope)||slope>=0){std::fill(H.begin(),H.end(),0);for(size_t i=0;i<m;++i){H[i*m+i]=1;dir[i]=-g[i];}slope=-dot(g,g);}
 double a=1,nf=INFINITY;bool accepted=false;for(int ls=0;ls<40;++ls,a*=0.5){for(size_t i=0;i<m;++i)np[i]=p[i]+a*dir[i];nf=eval(np,ng);if(std::isfinite(nf)&&std::isfinite(dot(ng,ng))&&nf<=f+1e-4*a*slope){accepted=true;break;}}if(!accepted)break;
 for(size_t i=0;i<m;++i){s[i]=np[i]-p[i];z[i]=ng[i]-g[i];}double ys=dot(z,s);
 if(ys>1e-12*std::sqrt(dot(z,z)*dot(s,s))){for(size_t i=0;i<m;++i){Hz[i]=0;for(size_t j=0;j<m;++j)Hz[i]+=H[i*m+j]*z[j];}double coeff=(1+dot(z,Hz)/ys)/ys;for(size_t i=0;i<m;++i)for(size_t j=0;j<m;++j)H[i*m+j]+=coeff*s[i]*s[j]-(Hz[i]*s[j]+s[i]*Hz[j])/ys;}
 p.swap(np);g.swap(ng);f=nf;
 }
 // Existing predictor sums variances and floors local widths at 1e-3.
 // Reject incompatible widths rather than silently changing the fitted function.
 size_t c=centers.size(),w=c+weights.size();for(int j=0;j<(local?h:1);++j){double v=std::exp(p[w+j]);if(!std::isfinite(v)||v<(local?1e-3:1e-8))return false;}
 std::copy_n(p.begin(),c,centers.begin());std::copy_n(p.begin()+c,weights.size(),weights.begin());for(int j=0;j<h;++j)for(int k=0;k<d;++k)variances[j*d+k]=std::exp(p[w+(local?j:0)])/(local?d:double(d)*h);
 fprintf(stderr,"RBF_BFGS iterations=%d initial_objective=%.12g final_objective=%.12g\n",iter,initial,f);return true;
}
}
#endif
