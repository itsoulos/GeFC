#include <GE/featurefitness.h>
#include <numeric>
#include <cmath>
#include <vector>
#include <limits>
# include <MLMODELS/model.h>
# include <stdlib.h>
# include <string.h>
# include <stdio.h>
# include <math.h>

//# define SCALEFACTOR

Matrix xmin,xmax,xmean,xstd,xcurrent;

static int isone(double x)
{
	return fabs(x-0.0)<1e-5;
}

static int iszero(double x)
{
	return fabs(x-1.0)<1e-5;
}

double scale_factor = 1.0;

Model::Model(Mapper *m)
{
	num_weights = 1;
	pattern_dimension = 0;
	mapper = m;
	isvalidation=0;
}

Matrix	Model::getWeights()
{
	return weight;
}


int	Model::getOriginalDimension() const
{
	return original_dimension;
}


int	Model::getNumPatterns() const
{
	return ypoint.size();
}

void	Model::randomizeWeights()
{
	weight.resize((pattern_dimension+2)*num_weights);
	setDimension(weight.size());
	for(int i=0;i<weight.size();i++) weight[i]=0.1*(2.0*drand48()-1.0);
}

void	Model::setPatternDimension(int d)
{
	if(pattern_dimension!=d)
	{
		pattern_dimension = d;
		for(int i=0;i<xpoint.size();i++) 
			xpoint[i].resize(pattern_dimension);
	}
	xcurrent.resize(d);
}

void 	Model::readPatterns(char *filename)
{
	FILE *fp;
	fp = fopen(filename,"r");
	if(!fp) return;
	int count,d;
	fscanf(fp,"%d",&d);
	if(d<=0) 
	{
		d=0;
		fclose(fp);
		return;
	}
	original_dimension =d ;
	fscanf(fp,"%d",&count);
	if(count<=0)
	{
		d=0;
		fclose(fp);
		return;
	}
	origx.resize(count);
	xpoint.resize(count);
	origy.resize(count);
	ypoint.resize(count);
	xmax.resize(d);
	xmin.resize(d);
	xmean.resize(d);
	xstd.resize(d);
	for(int i=0;i<d;i++)
	{
		xmax[i]=-1e+100;
		xmin[i]= 1e+100;
		xmean[i]=0.0;
		xstd[i]=0.0;
	}
	int count1=0,count2=0,two_classes_flag=1;
	for(int i=0;i<count;i++)
	{
		origx[i].resize(d);
		for(int j=0;j<d;j++)
		{
			fscanf(fp,"%lf",&origx[i][j]);
			if(origx[i][j]>xmax[j]) xmax[j]=origx[i][j];
			if(origx[i][j]<xmin[j]) xmin[j]=origx[i][j];
			xmean[j]+=origx[i][j];
			xstd[j]+=origx[i][j]*origx[i][j];
		}
		fscanf(fp,"%lf",&ypoint[i]);
		if(iszero(ypoint[i])) count1++;
		else 
		if(isone(ypoint[i])) count2++;
		else	two_classes_flag=0;
		origy[i]=ypoint[i];
	}
	fclose(fp);


	for(int i=0;i<count;i++)
	{
		bool found = false;
		for(int j=0;j<nclass.size();j++)
			if(fabs(nclass[j]-ypoint[i])<1e-5) 
			{
				found = true;
				break;
			}
		if(!found) nclass.push_back(ypoint[i]);
	}
	
/**/
/**/

	if(two_classes_flag) scale_factor=count1*1.0/count2;
	return ;
	scale_factor=1;
	for(int i=0;i<d;i++)
	{
		xstd[i]=sqrt(fabs(
			xstd[i]/d-xmean[i]/d*xmean[i]/d
		));
		xmean[i]=xmean[i]/d;
	}
	
	if(count1>count2)
	{
		int k=count1-count2;
		for(int i=0;i<k;i++)
		{
			int pos=0;
			do	
			{
				pos=rand() % count;
				if(ypoint[pos]==1) break;
			}while(1);
			int s=origx.size();
			origx.resize(s+1);
			origx[s].resize(d);
			origx[s]=origx[pos];
			origy.resize(s+1);
			origy[s]=origy[pos];	
			ypoint.push_back(origy[pos]);
		}
	}
	else
	{
		int k=count2-count1;
		for(int i=0;i<k;i++)
		{
			int pos=0;
			do	
			{
				pos=rand() % count;
				if(ypoint[pos]==0) break;
			}while(1);
			int s=origx.size();
			origx.resize(s+1);
			origx[s].resize(d);
			origx[s]=origx[pos];
			origy.resize(s+1);
			origy[s]=origy[pos];	
			ypoint.push_back(origy[pos]);
		}
	}
	xpoint.resize(origx.size());
	for(int i=0;i<xpoint.size();i++) xpoint[i].resize(d);
	
}

double Model::trainClassError()
{
	int sum = 0;
	vector<int> belong;
	vector<int> found;
	belong.resize(nclass.size());
	found.resize(nclass.size());
	for(int i=0;i<nclass.size();i++)
	{
		belong[i]=0;
		found[i]=0;
	}
	for(int i=0;i<ypoint.size();i++)
	{
		int realClassIndex=-1;
		double realClassDist = 1e+100;
		for(int j=0;j<nclass.size();j++)
		{
			if(fabs(nclass[j]-ypoint[i])<realClassDist)
			{
				realClassDist=fabs(nclass[j]-ypoint[i]);
				realClassIndex=j;
			}
		}
		belong[realClassIndex]++;
		double v = output(xpoint[i]);
		int minClass=-1;
		double dmin=1e+100;
		for(int j=0;j<nclass.size();j++)
		{
			if(fabs(nclass[j]-v)<dmin)
			{
				dmin = fabs(nclass[j]-v);
				minClass = j;
			}
		}
		if(minClass==realClassIndex)
			found[realClassIndex]++;
		sum+= fabs(nclass[minClass]-ypoint[i])>1e-5; //pow(nclass[minClass]-ypoint[i],2.0);
	}
	double dsum = 0.0;
	for(int i=0;i<nclass.size();i++)
	{
//		printf("Error[%d]=%.2lf%%\n",i,found[i]*100.0/belong[i]);
		double dv = 1.0 - found[i]*1.0/belong[i];
		dv = dv * 100.0;
		dsum = dsum +dv*dv ;
	}
	return sqrt(dsum)/nclass.size();
	return sum * 100.0/ypoint.size();
}

static double sig(double x) {return 1.0/(1.0+exp(-x));}
void	Model::transform(Matrix x,Matrix &x1)
{
	for(int  i=0;i<x.size();i++) 
	//x1[i]=sig(x[i]);
		//x1[i]=(x[i]-xmean[i])/(xstd[i]);
	x1[i]=x[i];
	//x1[i]=(x[i]-xmin[i])/(xmax[i]-xmin[i]);
}

void	Model::setNumOfWeights(int w)
{
	num_weights = w;
}

Matrix	Model::getXpoint(int pos)
{
	return xpoint[pos];
}

double  Model::getYPoint(int pos)
{
	return ypoint[pos];
}

double  Model::getModelAtPoint(int pos)
{
	double v = output(xpoint[pos]);
	return v;
}

int	Model::getPatternDimension() const
{
	return pattern_dimension;
}

double	Model::valError()
{
	double s=0.0;
	for(int i=4*xpoint.size()/5;i<xpoint.size();i++)
	{
		double v = output(xpoint[i]);
		s+=(v-ypoint[i])*(v-ypoint[i]);
	}
	return s;
}

double	Model::funmin(Matrix x)
{
	if(weight.size()!=x.size()) weight.resize(x.size());
	for(int i=0;i<x.size();i++) weight[i] = x[i];
	double s=0.0;
	int end=xpoint.size();
	if(isvalidation) end=4*xpoint.size()/5;
	int correct1=0;
	int correct2=0;
	int count1=0,count2=0;
	for(int i=0;i<end;i++)
	{
		double v = output(xpoint[i]);
		double e=v-ypoint[i];
		e=e*e;
#ifdef SCALEFACTOR
		if(!isone(scale_factor))
		{
			if(scale_factor>1) 
			{
				if(isone(ypoint[i])) e=e*scale_factor;
			}
			else
			{
				if(iszero(ypoint[i])) e=e*1.0/scale_factor;
			}
		}
#endif
		if(isnan(v) || isinf(v)) return 1e+100;
		s+=e;
		if(isnan(s) || isinf(s)) return 1e+100;
	}
	return s;
}

void  Model::granal(Matrix x,Matrix &g)
{
	if(weight.size()!=x.size())
	weight.resize(x.size());
	for(int i=0;i<x.size();i++) 
	{
		weight[i] = x[i];
		g[i]=0.0;
	}
	double s=0.0;
	Matrix gtemp;
	gtemp.resize(g.size());
	int end=xpoint.size();
	if(isvalidation) end=4*xpoint.size()/5;
	for(int i=0;i<end;i++)
	{
		double	e=output(xpoint[i])-ypoint[i];
#ifdef SCALEFACTOR
		if(!isone(scale_factor))
		{
			if(scale_factor>1) 
			{
				if(isone(ypoint[i])) e=e*scale_factor;
			}
			else
			{
				if(iszero(ypoint[i])) e=e*1.0/scale_factor;
			}
		}
#endif
		getDeriv(xpoint[i],gtemp);
		for(int j=0;j<g.size();j++)
		{
			g[j]+=2.0*e*gtemp[j];
		}
	}
}

/*	Grafei to apotelemsa tou mapping 
 *	sto arxeio train. Diabazei apo to arxeio itest
 *	ta test patterns kai ta grafei sto arxeio otest.
 *	O skopos einai na xrisimopoiithoyn ta patterns 
 *	gia epexergasia apo kapoio montelo poy den 
 *	kalyptetai sto paketo.
 * */
void	Model::print(char *train,char *itest, char *otest)
{
	FILE *fp=fopen(train,"w");
	if(!fp) return;
	fprintf(fp,"%d\n%d\n",pattern_dimension,origx.size());
	for(int i=0;i<origx.size();i++)
	{
		mapper->map(origx[i],xpoint[i]);
		for(int j=0;j<pattern_dimension;j++)
			fprintf(fp,"%lf ",xpoint[i][j]);
		fprintf(fp,"%lf\n",ypoint[i]);
	}
	fclose(fp);
	FILE *fin=fopen(itest,"r");
	if(!fin) return;
	FILE *fout=fopen(otest,"w");
	int d,count;
	fscanf(fin,"%d",&d);
	fscanf(fin,"%d",&count);
	Matrix testx;
	testx.resize(d);
	double testy;
	Matrix xx;
	xx.resize(pattern_dimension);
	fprintf(fout,"%d\n%d\n",pattern_dimension,count);
	for(int i=0;i<count;i++)
	{
		for(int j=0;j<d;j++)
			fscanf(fin,"%lf",&testx[j]);
		fscanf(fin,"%lf",&testy);
		mapper->map(testx,xx);
		for(int j=0;j<pattern_dimension;j++)
			fprintf(fout,"%lf ",xx[j]);
		fprintf(fout,"%lf\n",testy);
	}
	fclose(fin);
	fclose(fout);
}

double	Model::testError(char *filename)
{
	double testy;
	Matrix testx;
	int count;
	int dim;
	FILE *fp;
	fp=fopen(filename,"r");
	if(!fp) return -1.0;
	fscanf(fp,"%d",&dim);
	if(dim<=0) 
	{
		fclose(fp);
		return -1.0;
	}	
	fscanf(fp,"%d",&count);
	if(count<=0)
	{
		fclose(fp);
		return -1.0;
	}
	testx.resize(pattern_dimension);
	Matrix xx;
	xx.resize(dim);
	double sum = 0.0;
	Matrix xx2;
	xx2.resize(dim);
	for(int i=0;i<count;i++)
	{
		for(int j=0;j<dim;j++) fscanf(fp,"%lf",&xx[j]);
		transform(xx,xx2);
		mapper->map(xx2,testx);
		fscanf(fp,"%lf",&testy);
		double d=output(testx);
		sum+=pow(d-testy,2.0);
	}
	fclose(fp);
	return (sum);
}

double Model::classTestError(char *filename, double &precision, double &recall)
{
    precision = recall = 0.0;
    FILE *fp = fopen(filename, "r");
    if (!fp) return -1.0;
    int dim = 0, count = 0;
    if (fscanf(fp, "%d%d", &dim, &count) != 2 || dim <= 0 || count <= 0 ||
        dim != original_dimension || nclass.empty()) {
        fclose(fp);
        return -1.0;
    }
    const size_t k = nclass.size();
    std::vector<long long> tp(k, 0), predicted(k, 0), actual(k, 0);
    Matrix raw(dim), mapped(pattern_dimension);
    long long correct = 0;
    for (int i = 0; i < count; ++i) {
        for (int j = 0; j < dim; ++j) {
            if (fscanf(fp, "%lf", &raw[j]) != 1 || !std::isfinite(raw[j])) {
                fclose(fp);
                return -1.0;
            }
        }
        double label;
        if (fscanf(fp, "%lf", &label) != 1 || !std::isfinite(label)) {
            fclose(fp);
            return -1.0;
        }
        size_t true_id = k;
        for (size_t j = 0; j < k; ++j)
            if (fabs(nclass[j] - label) < 1e-5) { true_id = j; break; }
        if (true_id == k) {
            fprintf(stderr, "classTestError: unknown test class %.17g\n", label);
            fclose(fp);
            return -1.0;
        }
        mapper->map(raw, mapped);
        const double value = output(mapped);
        if (!std::isfinite(value)) {
            fclose(fp);
            return -1.0;
        }
        size_t pred_id = 0;
        double best = fabs(nclass[0] - value);
        for (size_t j = 1; j < k; ++j) {
            const double dist = fabs(nclass[j] - value);
            if (dist < best) { best = dist; pred_id = j; }
        }
        ++actual[true_id];
        ++predicted[pred_id];
        if (pred_id == true_id) { ++tp[true_id]; ++correct; }
    }
    fclose(fp);
    double macro_p = 0.0, macro_r = 0.0, macro_f1 = 0.0;
    printf("CLASS METRICS (training class labels):\n");
    for (size_t j = 0; j < k; ++j) {
        const double p = predicted[j] ? double(tp[j]) / predicted[j] : 0.0;
        const double r = actual[j] ? double(tp[j]) / actual[j] : 0.0;
        const double f1 = (p + r > 0.0) ? 2.0 * p * r / (p + r) : 0.0;
        macro_p += p; macro_r += r; macro_f1 += f1;
        printf("  CLASS %.10g: support=%lld precision=%.8f recall=%.8f f1=%.8f\n",
               nclass[j], actual[j], p, r, f1);
    }
    precision = macro_p / k;
    recall = macro_r / k;
    macro_f1 /= k;
    printf("MACRO PRECISION=%.8f MACRO RECALL=%.8f MACRO F1=%.8f ACCURACY=%.8f CLASS ERROR=%.8f%%\n",
           precision, recall, macro_f1, double(correct) / count,
           100.0 * (1.0 - double(correct) / count));
    return 1.0 - double(correct) / count;
}

ClassificationReport Model::evaluateTest(char *filename)
{
    ClassificationReport r;
    FILE *fp = fopen(filename, "r");
    if (!fp) return r;
    int dim=0, count=0;
    if (fscanf(fp, "%d%d", &dim, &count)!=2 || dim<=0 || count<=0 ||
        dim!=original_dimension || nclass.empty()) { fclose(fp); return r; }
    const size_t k=nclass.size();
    r.labels.assign(nclass.begin(),nclass.end());
    r.confusion.assign(k*k,0);
    Matrix raw(dim), mapped(pattern_dimension);
    for (int i=0;i<count;++i) {
        for (int j=0;j<dim;++j) {
            if (fscanf(fp,"%lf",&raw[j])!=1 || !std::isfinite(raw[j])) {
                fclose(fp); return ClassificationReport();
            }
        }
        double truth;
        if (fscanf(fp,"%lf",&truth)!=1 || !std::isfinite(truth)) {
            fclose(fp); return ClassificationReport();
        }
        size_t a=k;
        for (size_t j=0;j<k;++j) if (fabs(nclass[j]-truth)<1e-5) {a=j;break;}
        if (a==k) {fclose(fp); return ClassificationReport();}
        if(!mapper->map(raw,mapped)) {fclose(fp); return ClassificationReport();}
        double y=output(mapped);
        if (!std::isfinite(y) || (onehot && classIndex(y)<0)) {fclose(fp);return ClassificationReport();}
        size_t b=0;
        double best=fabs(nclass[0]-y);
        for (size_t j=1;j<k;++j) {
            double d=fabs(nclass[j]-y);
            if (d<best) {best=d;b=j;}
        }
        ++r.confusion[a*k+b];
    }
    fclose(fp);
    long long correct=0;
    for (size_t j=0;j<k;++j) correct+=r.confusion[j*k+j];
    r.accuracy=double(correct)/count;
    r.error=1.0-r.accuracy;
    for (size_t j=0;j<k;++j) {
        long long support=0,predicted=0;
        for (size_t t=0;t<k;++t) {
            support+=r.confusion[j*k+t];
            predicted+=r.confusion[t*k+j];
        }
        const double tp=double(r.confusion[j*k+j]);
        const double precision=predicted ? tp/predicted : 0.0;
        const double recall=support ? tp/support : 0.0;
        const double f1=(precision+recall)>0 ? 2*precision*recall/(precision+recall) : 0.0;
        r.macro_precision+=precision; r.macro_recall+=recall; r.macro_f1+=f1;
        r.weighted_precision+=support*precision;
        r.weighted_recall+=support*recall;
        r.weighted_f1+=support*f1;
    }
    r.macro_precision/=k; r.macro_recall/=k; r.macro_f1/=k;
    r.weighted_precision/=count; r.weighted_recall/=count; r.weighted_f1/=count;
    r.valid=true;
    return r;
}

RegressionReport Model::evaluateRegressionTest(char *filename)
{
    RegressionReport report;
    FILE *fp=fopen(filename,"r");
    if(!fp) return report;
    int dim=0,count=0;
    if(fscanf(fp,"%d%d",&dim,&count)!=2 || dim<=0 || count<=0 || dim!=original_dimension) {
        fclose(fp); return report;
    }
    Matrix raw(dim), mapped(pattern_dimension);
    std::vector<double> truth, predictions;
    truth.reserve(count); predictions.reserve(count);
    for(int i=0;i<count;++i) {
        for(int j=0;j<dim;++j) {
            if(fscanf(fp,"%lf",&raw[j])!=1 || !std::isfinite(raw[j])) {fclose(fp);return RegressionReport();}
        }
        double y;
        if(fscanf(fp,"%lf",&y)!=1 || !std::isfinite(y)) {fclose(fp);return RegressionReport();}
        mapper->map(raw,mapped);
        const double pred=output(mapped);
        if(!std::isfinite(pred)) {fclose(fp);return RegressionReport();}
        truth.push_back(y); predictions.push_back(pred);
    }
    fclose(fp);
    const double mean=std::accumulate(truth.begin(),truth.end(),0.0)/truth.size();
    double squared=0.0,absolute=0.0,total=0.0;
    for(size_t i=0;i<truth.size();++i) {
        const double diff=truth[i]-predictions[i];
        squared+=diff*diff; absolute+=std::fabs(diff);
        const double centered=truth[i]-mean; total+=centered*centered;
    }
    report.mse=squared/truth.size();
    report.rmse=std::sqrt(report.mse);
    report.mae=absolute/truth.size();
    report.r2=(total>0.0) ? 1.0-squared/total : (squared==0.0 ? 1.0 : 0.0);
    report.valid=std::isfinite(report.mse) && std::isfinite(report.rmse) &&
                 std::isfinite(report.mae) && std::isfinite(report.r2);
    return report;
}

void	Model::enableValidation()
{
	isvalidation=1;
}

Model::~Model()
{
}

// Scores are losses (smaller is better); NNprogram negates them for GE maximization.
// Absent classes are excluded: the class universe comes from the training labels.
double Model::scoreLabels(const std::vector<double> &truth, const std::vector<double> &pred,
                          const std::string &mode)
{
    constexpr double bad=1e100;
    if(truth.empty() || truth.size()!=pred.size()) return bad;
    std::vector<double> labels;
    for(double y:truth) {
        if(!std::isfinite(y)) return bad;
        bool exists=false;
        for(double v:labels) if(v==y) {exists=true;break;}
        if(!exists) labels.push_back(y);
    }
    const size_t k=labels.size();
    if(k==0) return bad;
    std::vector<double> tp(k,0.0), fp(k,0.0), fn(k,0.0), support(k,0.0);
    double correct=0.0;
    for(size_t i=0;i<truth.size();++i) {
        if(!std::isfinite(pred[i])) return bad;
        size_t actual=0, predicted=0;
        while(actual<k && labels[actual]!=truth[i]) ++actual;
        double best=std::numeric_limits<double>::infinity();
        for(size_t j=0;j<k;++j) {
            const double distance=std::fabs(labels[j]-pred[i]);
            if(distance<best) {best=distance;predicted=j;}
        }
        if(actual==k || !std::isfinite(best)) return bad;
        ++support[actual];
        if(actual==predicted) {++tp[actual];++correct;}
        else {++fn[actual];++fp[predicted];}
    }
    const double n=static_cast<double>(truth.size());
    if(mode=="error") return 1.0-correct/n;
    double macroP=0,macroR=0,macroF=0,weightedF=0,logR=0;
    for(size_t j=0;j<k;++j) {
        const double p=tp[j]+fp[j]>0?tp[j]/(tp[j]+fp[j]):0;
        const double r=tp[j]+fn[j]>0?tp[j]/(tp[j]+fn[j]):0;
        const double f=p+r>0?2*p*r/(p+r):0;
        macroP+=p;macroR+=r;macroF+=f;weightedF+=support[j]*f;
        if(r==0) logR=-std::numeric_limits<double>::infinity();
        else if(std::isfinite(logR)) logR+=std::log(r);
    }
    macroP/=k;macroR/=k;macroF/=k;weightedF/=n;
    if(mode=="balanced_error") return 1-macroR;
    if(mode=="macro_precision") return 1-macroP;
    if(mode=="macro_recall") return 1-macroR;
    if(mode=="macro_f1") return 1-macroF;
    if(mode=="weighted_f1") return 1-weightedF;
    if(mode=="gmean") return 1-(std::isfinite(logR)?std::exp(logR/k):0.0);
    if(mode=="mcc") {
        // Gorodkin's multiclass MCC from confusion-matrix marginals.
        double sumPred2=0,sumTrue2=0;
        for(size_t j=0;j<k;++j) {
            const double predictedCount=tp[j]+fp[j];
            sumPred2+=predictedCount*predictedCount;
            sumTrue2+=support[j]*support[j];
        }
        double dot=0;
        for(size_t j=0;j<k;++j) dot+=(tp[j]+fp[j])*support[j];
        const double denom=std::sqrt((n*n-sumPred2)*(n*n-sumTrue2));
        const double mcc=denom>0?(n*correct-dot)/denom:0.0;
        return 1.0-mcc;
    }
    return bad;
}

double Model::classificationFitness(const std::string &mode)
{
    if(onehot && mode=="mse") {
        if(xpoint.empty() || nclass.empty()) return 1e100;
        double sum=0;
        for(size_t i=0;i<xpoint.size();++i) {
            Matrix scores=classScores(xpoint[i]); int c=classIndex(ypoint[i]);
            if(c<0 || scores.size()!=nclass.size()) return 1e100;
            for(size_t j=0;j<scores.size();++j) { double e=scores[j]-(int(j)==c); sum+=e*e; }
        }
        return std::isfinite(sum)?sum/xpoint.size()/nclass.size():1e100;
    }
    // Continuous-output training MSE; no class rounding.
    if(mode=="mse") {
        if(xpoint.empty() || xpoint.size()!=ypoint.size()) return 1e100;
        double sum=0.0;
        for(size_t i=0;i<xpoint.size();++i) {
            const double prediction=output(xpoint[i]);
            if(!std::isfinite(prediction) || !std::isfinite(ypoint[i])) return 1e100;
            const double difference=prediction-ypoint[i];
            if(!std::isfinite(difference)) return 1e100;
            sum+=difference*difference;
            if(!std::isfinite(sum)) return 1e100;
        }
        return sum/static_cast<double>(xpoint.size());
    }

    if(mode=="legacy") return trainClassError();
    if(xpoint.empty() || xpoint.size()!=ypoint.size()) return 1e100;
    std::vector<double> truth,pred;
    truth.reserve(ypoint.size());pred.reserve(ypoint.size());
    for(size_t i=0;i<xpoint.size();++i) {
        truth.push_back(ypoint[i]);
        pred.push_back(output(xpoint[i]));
    }
    return scoreLabels(truth,pred,mode);
}

bool Model::featureScores(bool fisher,bool diversity,double &f,double &r) {
    FeatureFitness::Rows z(origx.size(), Matrix(pattern_dimension));
    for(size_t i=0;i<origx.size();++i) if(!mapper->map(origx[i],z[i])) return false;
    return FeatureFitness::scores(z,origy,fisher,diversity,f,r);
}

vector<double> Model::errorWeights(double alpha) {
    vector<double> result;
    if(nclass.empty() || xpoint.size()!=ypoint.size()) return result;
    for(size_t i=0;i<ypoint.size();++i) {
        double v=output(xpoint[i]);
        if(!std::isfinite(v) || fabs(v)>=1e100) return {};
        double label=nclass[0];
        for(double c:nclass) if(fabs(c-v)<fabs(label-v)) label=c;
        result.push_back(1.0+alpha*(fabs(label-ypoint[i])>=1e-5));
    }
    return result;
}
double Model::weightedClassError(const vector<double>& weights) {
    auto errors=errorWeights(1.0);
    if(errors.empty() || errors.size()!=weights.size()) return 1e100;
    double sum=0, total=0;
    for(size_t i=0;i<weights.size();++i) {sum+=weights[i]*(errors[i]-1.0); total+=weights[i];}
    return total>0?sum/total:1e100;
}
