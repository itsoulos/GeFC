# include <MLMODELS/neural.h>
#include <cstdio>
#include <algorithm>
#include <cstdlib>
#include <cmath>
#include <limits>
# include <math.h>
# include <MLMODELS/gensolver.h>
# include <MLMODELS/newuoa.h>
# include <MLMODELS/levmarq.h>
# include <MLMODELS/levmar.h>
int pass=0;
double maxx=-1e+100;
double 	lmderFunmin(double *par,int x,void *fdata);
void	lmderGradient(double *g,double *par,int x,void *fdata);
static double sig(double x)
{
	return 1.0/(1.0+exp(-x));
}

static double sigder(double x)
{
	double s=sig(x);
	return s*(1-s);
}

Neural::Neural(Mapper *m):Model(m)
{
}

void Neural::setFeatureScaling(bool enabled)
{
    featureScalingEnabled=enabled;
    featureScalingReady=false;
}

// Parameters are estimated from the TRAINING patterns only.
// Use long double accumulation to avoid overflow in the variance.
bool Neural::fitFeatureScaling()
{
    featureScalingReady=false;
    if(!featureScalingEnabled) return true;
    if(xpoint.empty() || pattern_dimension<=0) return false;
    featureMean.resize(pattern_dimension);
    featureScale.resize(pattern_dimension);
    for(int j=0;j<pattern_dimension;++j) {
        long double mean=0.0L, m2=0.0L;
        for(int i=0;i<xpoint.size();++i) {
            const double value=xpoint[i][j];
            if(!std::isfinite(value)) return false;
            const long double delta=(long double)value-mean;
            mean+=delta/(i+1);
            m2+=delta*((long double)value-mean);
        }
        const long double variance=m2/xpoint.size();
        const long double sd=std::sqrt(variance);
        featureMean[j]=(double)mean;
        // Constant features have no discriminating information.
        featureScale[j]=(sd>1e-12L && std::isfinite((double)sd)) ? (double)sd : 1.0;
    }
    featureScalingReady=true;
    return true;
}

double Neural::scaledFeature(double x,int j) const
{
    if(!featureScalingEnabled || !featureScalingReady) return x;
    return (x-featureMean[j])/featureScale[j];
}

void	Neural::setWeights(Matrix x)
{
	for(int i=0;i<weight.size();i++) weight[i]=x[i];
}

double Neural::train1()
{
    if(onehot) return trainOneHot(50);
	for(int i=0;i<xpoint.size();i++) 
	{
		int d=mapper->map(origx[i],xpoint[i]);
		if(!d) return 1e+100;
		for(int j=0;j<pattern_dimension;j++)
		{
			if(isinf(xpoint[i][j])) return 1e+100;
		}
	}
	double v;
	MinInfo Info;
	Info.p = this;
	Info.iters=50;
	return tolmin(weight,Info);

	double oldval=funmin(weight);
	Matrix saveweight;
	saveweight.resize(weight.size());
	saveweight=weight;
	for(int i=1;i<=200;i++)
	{
		v=tolmin(weight,Info);
		v=v*(1.0+100.0*countViolate(10.0));
		if(v>oldval)
		{
			weight=saveweight;
			v=oldval;
			break;
		}
		oldval=v;
		saveweight=weight;
	}
	v=funmin(weight);
	return v;
}

double	Neural::countViolate(double limit)
{
	//metraei posoi komboi prokaloyn problima sta sigmoeidi
	int count = 0;
	int nodes=weight.size() / (pattern_dimension + 2);
	for(int i=0;i<xpoint.size();i++)
	{
		for(int n=1;n<=nodes;n++)
		{
              		double arg = 0.0;
              		for(int j=1;j<=pattern_dimension;j++)
              		{
                 	 int pos=(pattern_dimension+2)*n-(pattern_dimension+1)+j-1;
                  	 arg+=weight[pos]*scaledFeature(xpoint[i][j-1],j-1);
			}
              	arg+=weight[(pattern_dimension+2)*n-1];
		count+=(fabs(arg)>=limit);
	      }
	}
	return count*1.0/(xpoint.size()*nodes);
}


void devmarFunmin(double *p,double *x,int m,int n,void *data)
{
	Neural *neural = (Neural *)data;
	Matrix w = neural->getWeights();
	for(int i=0;i<m;i++) w[i]=p[i];
	neural->setWeights(w);	
	for(int i=0;i<n;i++)
	{
		double v=neural->getModelAtPoint(i);	
		x[i]=pow(v-neural->getYPoint(i),2.0);
	}
}

void devmarJac(double *p, double *jac, int m, int n, void *data)
{
	Neural *neural = (Neural *)data;
	Matrix w = neural->getWeights();
	for(int i=0;i<m;i++) w[i]=p[i];
	neural->setWeights(w);	
	for(int i=0;i<n;i++)
	{
	}
}


// Diagnostic mode: GEFC_NEURAL_DIAG=1. Does not change the optimizer,
// initialization, random-number sequence, or returned objective.
double Neural::train2()
{
    if(onehot) return trainOneHot(2001);
    const char *env=std::getenv("GEFC_NEURAL_DIAG");
    const bool diag=(env && env[0] && env[0]!='0');
    static unsigned long call=0;
    const unsigned long id=++call;
    int mapFailures=0, nonfinite=0;
    double xmin=std::numeric_limits<double>::infinity();
    double xmax=-std::numeric_limits<double>::infinity();
    double maxAbs=0.0;
    for(int i=0;i<xpoint.size();i++) {
        const int ok=mapper->map(origx[i],xpoint[i]);
        if(diag || featureScalingEnabled) {
            if(!ok) ++mapFailures;
            for(int j=0;j<pattern_dimension;j++) {
                const double z=xpoint[i][j];
                if(!std::isfinite(z)) { ++nonfinite; continue; }
                if(z<xmin) xmin=z;
                if(z>xmax) xmax=z;
                if(std::fabs(z)>maxAbs) maxAbs=std::fabs(z);
            }
        }
    }
    if(featureScalingEnabled && (mapFailures>0 || nonfinite>0 || !fitFeatureScaling())) {
        std::fprintf(stderr,"[NEURAL_SCALE] invalid training features; skipping training\n");
        return std::numeric_limits<double>::infinity();
    }
    MinInfo Info;
    Info.p=this;
    Info.iters=2001;
    randomizeWeights();
    lmargin.resize(weight.size());
    rmargin.resize(weight.size());
    for(int i=0;i<weight.size();i++) {
        lmargin[i]=-10.0;
        rmargin[i]= 10.0;
    }
    // funmin writes the same weight values back; no RNG is consumed.
    const double initial=diag ? funmin(weight) : 0.0;
    const double result=tolmin(weight,Info);
    if(diag) {
        double finalObjective=funmin(weight);
        double outMin=std::numeric_limits<double>::infinity();
        double outMax=-std::numeric_limits<double>::infinity();
        int badOutputs=0, badWeights=0;
        for(int j=0;j<weight.size();j++)
            if(!std::isfinite(weight[j])) ++badWeights;
        for(int i=0;i<xpoint.size();i++) {
            const double y=getModelAtPoint(i);
            if(!std::isfinite(y)) { ++badOutputs; continue; }
            if(y<outMin) outMin=y;
            if(y>outMax) outMax=y;
        }
        const double saturation=countViolate(10.0);
        std::fprintf(stderr,
            "[NEURAL_DIAG] call=%lu patterns=%d features=%d weights=%d map_fail=%d "
            "nonfinite_features=%d feature_min=%.9g feature_max=%.9g max_abs=%.9g "
            "initial_sse=%.9g optimizer_return=%.9g final_sse=%.9g "
            "output_min=%.9g output_max=%.9g nonfinite_outputs=%d "
            "nonfinite_weights=%d sigmoid_abs_arg_ge_10_fraction=%.9g scaling=%s\n",
            id,(int)xpoint.size(),pattern_dimension,(int)weight.size(),
            mapFailures,nonfinite,xmin,xmax,maxAbs,initial,result,finalObjective,
            outMin,outMax,badOutputs,badWeights,saturation,
            featureScalingEnabled ? "zscore" : "none");
    }
    return result;
}


double Neural::output(Matrix x)
{
    if(onehot) { Matrix r=classScores(x); return r.empty()?1e100:nclass[std::max_element(r.begin(),r.end())-r.begin()]; }
	double arg=0.0,per=0.0;
	int dimension = pattern_dimension;
	int nodes=weight.size()/(pattern_dimension+2);
        for(int i=1;i<=nodes;i++)
        {
              arg = 0.0;
              for(int j=1;j<=dimension;j++)
              {
                  int pos=(dimension+2)*i-(dimension+1)+j-1;
                  arg+=weight[pos]*scaledFeature(x[j-1],j-1);
              }
	      
              arg+=weight[(dimension+2)*i-1];
              per+=weight[(dimension+2)*i-(dimension+1)-1]*sig(arg);
        }
        return per;
}

void   Neural::getDeriv(Matrix x,Matrix &g)
{
  	double arg;
        double s;
        int nodes=weight.size()/(pattern_dimension+2);
	int dimension = pattern_dimension;
        double f,f2;
        for(int i=1;i<=nodes;i++)
        {
                arg = 0.0;
                for(int j=1;j<=dimension;j++)
                {
                  	int pos=(dimension+2)*i-(dimension+1)+j-1;
                        arg+=weight[pos]*scaledFeature(x[j-1],j-1);
                }
                arg+=weight[(dimension+2)*i-1];
                f=sig(arg);
		f2=f*(1.0 -f );
                g[(dimension+2)*i-1]=weight[(dimension+2)*i-(dimension+1)-1]*f2;
                g[(dimension+2)*i-(dimension+1)-1]=f;
                for(int k=1;k<=dimension;k++)
                {
                        g[(dimension+2)*i-(dimension+1)+k-1]=
                             scaledFeature(x[k-1],k-1)*f2*weight[(dimension+2)*i-(dimension+1)-1];
                }
        }
}

/** par: neural weigthts
    x:   index in train set
    fdata: pointer to Neural object **/

double 	lmderFunmin(double *par,int x,void *fdata)
{
	Neural *neural =(Neural *)fdata;
	Matrix xx;
	xx=neural->getWeights();
	for(int i=0;i<xx.size();i++) {xx[i]=par[i]; }
	neural->setWeights(xx);
	double v=neural->getModelAtPoint(x);	
	return v;
}

void	lmderGradient(double *g,double *par,int x,void *fdata)
{
	Neural *neural =(Neural *)fdata;
	Matrix xx;
	xx=neural->getWeights();
	for(int i=0;i<xx.size();i++) xx[i]=par[i];
	neural->setWeights(xx);
	Matrix gg;
	gg.resize(xx.size());
	Data xpoint = neural->getXpoint(x);
	neural->getDeriv(xpoint,gg);
	for(int i=0;i<gg.size();i++) g[i]=gg[i];
}

Neural::~Neural()
{
}

// Shared sigmoid hidden layer, linear class scores, mean squared one-hot loss.
Matrix Neural::classScores(Matrix x) {
    int d=pattern_dimension, h=num_weights, k=nclass.size(), base=h*(d+1);
    if(int(x.size())!=d || int(weight.size())!=base+k*(h+1)) return {};
    Matrix r(k), a(h);
    for(int j=0;j<h;++j) { double t=weight[j*(d+1)+d]; for(int l=0;l<d;++l) t+=weight[j*(d+1)+l]*scaledFeature(x[l],l); a[j]=sig(t); }
    for(int c=0;c<k;++c) { int b=base+c*(h+1); r[c]=weight[b+h]; for(int j=0;j<h;++j) r[c]+=weight[b+j]*a[j]; }
    for(double v:r) if(!std::isfinite(v)) return {};
    return r;
}
double Neural::oneHotObjective(const Matrix &x, Matrix *g) {
    weight=x; int d=pattern_dimension,h=num_weights,k=nclass.size(),base=h*(d+1);
    if(k<1 || xpoint.empty() || int(x.size())!=base+k*(h+1)) return 1e100;
    if(g) g->assign(x.size(),0.0);
    double loss=0, norm=1.0/(double(xpoint.size())*k); Matrix a(h), delta(h), z(d);
    for(size_t i=0;i<xpoint.size();++i) {
        int label=classIndex(ypoint[i]); if(label<0) return 1e100;
        for(int l=0;l<d;++l) z[l]=scaledFeature(xpoint[i][l],l);
        for(int j=0;j<h;++j) { double t=x[j*(d+1)+d]; for(int l=0;l<d;++l) t+=x[j*(d+1)+l]*z[l]; a[j]=sig(t); delta[j]=0; }
        for(int c=0;c<k;++c) { int b=base+c*(h+1); double y=x[b+h]; for(int j=0;j<h;++j) y+=x[b+j]*a[j]; double e=y-(c==label); loss+=e*e*norm;
            if(g) { double q=2*e*norm; (*g)[b+h]+=q; for(int j=0;j<h;++j) { (*g)[b+j]+=q*a[j]; delta[j]+=q*x[b+j]; } }
        }
        if(g) for(int j=0;j<h;++j) { double q=delta[j]*a[j]*(1-a[j]); (*g)[j*(d+1)+d]+=q; for(int l=0;l<d;++l) (*g)[j*(d+1)+l]+=q*z[l]; }
    }
    return std::isfinite(loss)?loss:1e100;
}
double Neural::funmin(Matrix x) { return onehot?oneHotObjective(x,nullptr):Model::funmin(x); }
void Neural::granal(Matrix x,Matrix &g) { if(onehot) oneHotObjective(x,&g); else Model::granal(x,g); }
double Neural::trainOneHot(int iters) {
    for(size_t i=0;i<xpoint.size();++i) { if(!mapper->map(origx[i],xpoint[i])) return 1e100; for(double v:xpoint[i]) if(!std::isfinite(v)) return 1e100; }
    if(nclass.empty() || !fitFeatureScaling()) return 1e100;
    size_t n=size_t(num_weights)*(pattern_dimension+1)+nclass.size()*(num_weights+1);
    weight.resize(n); setDimension(n); lmargin.assign(n,-10); rmargin.assign(n,10);
    for(double &v:weight) v=0.1*(2*drand48()-1);
    MinInfo info{}; info.p=this; info.iters=iters;
    double result=tolmin(weight,info); return std::isfinite(result)?funmin(weight):1e100;
}
