# include <MLMODELS/knn.h>
# include <stdlib.h>
# include <stdio.h>
# include <math.h>
#include <utility>
#include <cmath>
#include <limits>
#include <algorithm>
# include <MLMODELS/gensolver.h>

static double getDistance(double *x1,double *x2,int d)
{
	double s=0.0;
	for(int i=0;i<d;i++) s+=pow(x1[i]-x2[i],2.0);
	return sqrt(s);
}

static double getDistance(vector<double> x1,vector<double> x2)
{
	double s=0.0;
	int d=x1.size();
	for(int i=0;i<d;i++) s+=pow(x1[i]-x2[i],2.0);
	return sqrt(s);
}

KNN::KNN(Mapper *m):Model(m)
{
}

double KNN::train1()
{
	extern int random_seed;
	srand48(random_seed);

	vector<double> classes;
	double v;
	for(int i=0;i<xpoint.size();i++) 
	{
		int d=mapper->map(origx[i],xpoint[i]);
		if(!d) return 1e+100;
		int found=0;
		for(int j=0;j<classes.size();j++)
		{
			if(fabs(classes[j]-ypoint[i])<1e-7)
			{
				found=1;
				break;
			}
		}
		if(found) continue;
		classes.push_back(ypoint[i]);
	}
	vector<double> distance;
	distance.resize(num_weights);
	vector<int> index;
	index.resize(num_weights);
	vector<int> winner;
	winner.resize(classes.size());

	double sum=0.0;
	for(int i=0;i<xpoint.size();i++)
	{
		for(int j=0;j<num_weights;j++)
		{
			distance[j]=1e+100;
			index[j]=-1;
		}
		for(int j=0;j<num_weights;j++)
		{
//			for(int m=0;m<num_weights * 5;m++)
			for(int k=0;k<xpoint.size();k++)
			{
				//int k=(int)(drand48() * xpoint.size());
				if(i==k) continue;
				double d=getDistance(xpoint[i],xpoint[k]);
				if(d<distance[j])
				{
					int found=0;
					for(int l=0;l<j;l++)
					{
						if(index[l]==k) {found=1;break;}
					}
					if(found) continue;
					distance[j]=d;
					index[j]=k;
				}
			}
		}
		for(int j=0;j<winner.size();j++) winner[j]=0;
		for(int j=0;j<num_weights;j++)
		{
			double d=ypoint[index[j]];
			for(int k=0;k<classes.size();k++)
			{
				if(fabs(d-classes[k])<1e-5) 
				{
					winner[k]++;
				}
			}
		}
		int maxv=0;
		int maxclass=0;
		for(int j=0;j<winner.size();j++) 
		{
			if(winner[j]>maxv)
			{
				maxv=winner[j];
				maxclass=j;
			}
		}
		sum+=fabs(classes[maxclass]-ypoint[i])>1e-5;

		//if(fabs(classes[maxclass]-ypoint[i])>1e-5) 
		//sum+=pow(classes[maxclass]-ypoint[i],2.0);
	}
	return sum*100.0/ypoint.size();
}

double KNN::train2()
{
	return train1();
}

double KNN::output(Matrix x)
{
    if(xpoint.empty() || num_weights<1) return std::numeric_limits<double>::quiet_NaN();
    std::vector<std::pair<double,size_t>> nearest;
    const size_t neighbors=std::min(static_cast<size_t>(num_weights),xpoint.size());
    for(size_t j=0;j<xpoint.size();++j) {
        const double d=getDistance(x,xpoint[j]);
        if(!std::isfinite(d)) return std::numeric_limits<double>::quiet_NaN();
        size_t pos=0;
        while(pos<nearest.size() && nearest[pos].first<=d) ++pos;
        if(pos<neighbors) {
            nearest.insert(nearest.begin()+pos,std::make_pair(d,j));
            if(nearest.size()>neighbors) nearest.pop_back();
        } else if(nearest.size()<neighbors) nearest.emplace_back(d,j);
    }
    std::vector<double> labels,counts;
    for(double y:ypoint) {
        bool found=false;
        for(double v:labels) if(v==y) {found=true;break;}
        if(!found) {labels.push_back(y);counts.push_back(0);}
    }
    if(labels.empty()) return std::numeric_limits<double>::quiet_NaN();
    for(const auto &item:nearest)
        for(size_t c=0;c<labels.size();++c)
            if(labels[c]==ypoint[item.second]) {++counts[c];break;}
    size_t best=0;
    for(size_t c=1;c<counts.size();++c) if(counts[c]>counts[best]) best=c;
    return labels[best];
}

void   KNN::getDeriv(Matrix x,Matrix &g)
{
	/*	NOTHING TO DO
	 * */
}

void	KNN::sortArray(Matrix &x,vector<int> &index)
{
	for(int i=0;i<x.size();i++)
	{
		for(int j=0;j<x.size()-1;j++)
			if(x[j+1]<x[j])
			{
				double t=x[j];
				x[j]=x[j+1];
				x[j+1]=t;
				int k=index[j];
				index[j]=index[j+1];
				index[j+1]=k;
			}
	}
}


void	KNN::makeDistance(vector<Matrix> &testx,vector<Matrix> &distance)
{
	distance.resize(testx.size());
	
	for(int i=0;i<testx.size();i++)
	{
		distance[i].resize(testx.size());
		for(int j=0;j<i;j++)
		{
			distance[i][j]=distance[j][i]=(i==j)?1e+100:getDistance(testx[i],testx[j]);
		}
		distance[i][i]=1e+100;
	}
}

void	KNN::loadTest(char *filename,vector<Matrix> &testx,Matrix &testy)
{
	FILE *fp;
	fp=fopen(filename,"r");
	if(!fp) return ;
	int dim;
	fscanf(fp,"%d",&dim);
	if(dim<=0) 
	{
		fclose(fp);
		return ;
	}	
	int count;
	fscanf(fp,"%d",&count);
	if(count<=0)
	{
		fclose(fp);
		return ;
	}
	testx.resize(count);
	for(int i=0;i<count;i++) testx[i].resize(pattern_dimension);
	testy.resize(count);
	Matrix xx;
	xx.resize(dim);
	double sum = 0.0;
	for(int i=0;i<count;i++)
	{
		for(int j=0;j<dim;j++) fscanf(fp,"%lf",&xx[j]);
		mapper->map(xx,testx[i]);
		fscanf(fp,"%lf",&testy[i]);
	}
	fclose(fp);
}

static void findKNN(int k,Matrix &distance,vector<int> &index)
{
	index.resize(k);
	for(int i=0;i<k;i++) index[i]=-1;
	for(int i=0;i<k;i++)
	{
		double mindist=1e+100;
		int imindist=0;
		for(int j=0;j<distance.size();j++)
		{
			if(distance[j]<mindist)
			{
				int found=0;
				for(int l=0;l<i;l++) 
				{
					if(index[l]==j) {found=1;break;}
				}
				if(found) continue;
				mindist=distance[j];
				imindist=j;
			}
		}
		index[i]=imindist;
	}	
}

double	KNN::KNNtestError(vector<Matrix> &testx,Matrix &testy,vector<Matrix> &distance)
{
	int count=testx.size();
	int dim;
	vector<double> classes;
	double v;
	for(int i=0;i<xpoint.size();i++) 
	{
		int found=0;
		for(int j=0;j<classes.size();j++)
		{
			if(fabs(classes[j]-ypoint[i])<1e-7)
			{
				found=1;
				break;
			}
		}
		if(found) continue;
		classes.push_back(ypoint[i]);
	}

	vector<int> winner;
	winner.resize(classes.size());
	vector<int> index;

	double sum=0.0;
	for(int i=0;i<count;i++)
	{
		findKNN(num_weights,distance[i],index);
		for(int j=0;j<winner.size();j++) winner[j]=0;	
		for(int j=0;j<num_weights;j++)
		{
			double d=testy[index[j]];
			int pos=0;
			for(int k=0;k<classes.size();k++)
			{
				if(fabs(classes[k]-d)<1e-5) 
				{
					pos=k;
					break;
				}
			}
			winner[pos]++;
		}
		int maxw=winner[0];
		int imaxw=0;
		for(int j=0;j<winner.size();j++) if(winner[j]>maxw) {maxw=winner[j];imaxw=j;}
		if(fabs(testy[i]-classes[imaxw])>1e-5) sum=sum+1.0;
	}

	return (sum)*1.0/count;
}
KNN::~KNN()
{
}

double KNN::classificationFitness(const std::string &mode)
{
    if(mode=="legacy") return train1();
    const size_t n=xpoint.size();
    if(n<2 || n!=ypoint.size() || num_weights<1 || static_cast<size_t>(num_weights)>=n) return 1e100;
    std::vector<double> truth,pred;
    truth.reserve(n);pred.reserve(n);
    for(size_t i=0;i<n;++i) {
        std::vector<std::pair<double,size_t>> nearest;
        nearest.reserve(num_weights);
        for(size_t j=0;j<n;++j) {
            if(i==j) continue;
            double dist=getDistance(xpoint[i],xpoint[j]);
            if(!std::isfinite(dist)) return 1e100;
            size_t pos=0;
            while(pos<nearest.size() && nearest[pos].first<=dist) ++pos;
            if(pos<static_cast<size_t>(num_weights)) {
                nearest.insert(nearest.begin()+pos,std::make_pair(dist,j));
                if(nearest.size()>static_cast<size_t>(num_weights)) nearest.pop_back();
            } else if(nearest.size()<static_cast<size_t>(num_weights)) nearest.emplace_back(dist,j);
        }
        std::vector<double> labels,counts;
        for(double y:ypoint) {
            bool found=false;
            for(double v:labels) if(v==y) {found=true;break;}
            if(!found) {labels.push_back(y);counts.push_back(0);}
        }
        for(const auto &neighbor:nearest)
            for(size_t c=0;c<labels.size();++c)
                if(labels[c]==ypoint[neighbor.second]) {++counts[c];break;}
        size_t best=0;
        for(size_t c=1;c<counts.size();++c) if(counts[c]>counts[best]) best=c;
        truth.push_back(ypoint[i]);pred.push_back(labels[best]);
    }
    if(mode=="mse") {
        double sum=0.0;
        for(size_t i=0;i<n;++i) {
            const double difference=pred[i]-truth[i];
            if(!std::isfinite(difference)) return 1e100;
            sum+=difference*difference;
            if(!std::isfinite(sum)) return 1e100;
        }
        return sum/static_cast<double>(n);
    }
    return scoreLabels(truth,pred,mode);
}
