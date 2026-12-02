#include <MLMODELS/rbf_model.h>
#include "rbf_bfgs.h"
#include <MLMODELS/rbfsolver.h>
#include <algorithm>
#include <cmath>
#include <limits>
#include <new>
#include <stdexcept>
#include <vector>

namespace {
constexpr double kFailure=1e100;
bool safeProduct(size_t a,size_t b) {
    return b==0 || a<=std::vector<double>().max_size()/b;
}
}

Rbf::Rbf(Mapper *m):Model(m) { weight.resize(0); }

bool Rbf::prepareBuffers(int hidden,int outputs) {
    const size_t h=static_cast<size_t>(hidden), d=static_cast<size_t>(pattern_dimension);
    const size_t n=static_cast<size_t>(xpoint.size());
    const size_t o=static_cast<size_t>(outputs);
    if(hidden<=0 || outputs<=0 || pattern_dimension<=0 || n==0 ||
       !safeProduct(h,d) || !safeProduct(n,d) || !safeProduct(h,o)) return false;
    centers.resize(h*d);
    variances.resize(h*d);
    weights.resize(h*o);
    input.resize(n*d);
    return true;
}

bool Rbf::preparePatterns(std::vector<double>& targets,int outputs) {
    const size_t n=static_cast<size_t>(xpoint.size());
    if(!safeProduct(n,static_cast<size_t>(outputs)) || ypoint.size()!=xpoint.size() ||
       origx.size()!=xpoint.size()) return false;
    targets.resize(n*static_cast<size_t>(outputs));
    for(size_t i=0;i<n;++i) {
        if(!mapper->map(origx[i],xpoint[i])) return false;
        if(xpoint[i].size()!=static_cast<size_t>(pattern_dimension)) return false;
        for(int j=0;j<pattern_dimension;++j) {
            const double v=xpoint[i][j];
            if(!std::isfinite(v) || std::fabs(v)>=1e10) return false;
            input[i*static_cast<size_t>(pattern_dimension)+j]=v;
        }
        if(!std::isfinite(ypoint[i])) return false;
        if(onehot) { int c=classIndex(ypoint[i]); if(c<0) return false; for(int j=0;j<outputs;++j) targets[i*outputs+j]=(j==c); }
        else if(outputs==1) targets[i]=ypoint[i];
        else {
            targets[2*i]=ypoint[i]>0?0.0:1.0;
            targets[2*i+1]=ypoint[i]>0?1.0:0.0;
        }
    }
    // Keep xpoint in mapped, unscaled coordinates: all Model evaluation
    // paths call classScores/output, which apply the fitted transform once.
    featureMean.clear(); featureScale.clear();
    if(featureScaling) {
        featureMean.resize(pattern_dimension);
        featureScale.resize(pattern_dimension);
        const size_t d=static_cast<size_t>(pattern_dimension);
        for(size_t j=0;j<d;++j) {
            long double mean=0, m2=0;
            for(size_t i=0;i<n;++i) {
                const long double v=input[i*d+j];
                const long double delta=v-mean;
                mean+=delta/(i+1);
                m2+=delta*(v-mean);
            }
            featureMean[j]=static_cast<double>(mean);
            const double sd=static_cast<double>(std::sqrt(std::max(0.0L,m2/n)));
            featureScale[j]=sd>0 ? sd : 1.0;
            for(size_t i=0;i<n;++i) {
                input[i*d+j]=(input[i*d+j]-featureMean[j])/featureScale[j];
                if(!std::isfinite(input[i*d+j])) return false;
            }
        }
    }
    return true;
}

double Rbf::train1() {
    trained=false;
#ifdef CLASS
    const int noutput=2;
#else
    const int noutput=onehot?int(nclass.size()):1;
#endif
    outputCount=noutput;
    try {
        if(!prepareBuffers(num_weights,noutput)) return kFailure;
        std::vector<double> targets;
        if(!preparePatterns(targets,noutput)) return kFailure;
        weight.resize(num_weights*noutput);
        setDimension(num_weights*noutput);
        Kmeans(input.data(),centers.data(),variances.data(),
               static_cast<int>(xpoint.size()),pattern_dimension,num_weights);
        if(train_rbf(pattern_dimension,num_weights,noutput,static_cast<int>(xpoint.size()),
                     centers.data(),variances.data(),weights.data(),input.data(),targets.data(),widthMode)!=0)
            return kFailure;
        if(bfgs && !rbf_bfgs::refine(centers,variances,weights,input,targets,pattern_dimension,num_weights,noutput,widthMode==RbfWidthMode::Local,bfgsIters,bfgsTol,bfgsLambda)) return std::numeric_limits<double>::quiet_NaN();
        expCount=violCount=0;
        for(int i=0;i<num_weights*noutput;++i) weight[i]=weights[i];
        trained=true;
        if(onehot) return classificationFitness("mse");
        if(bfgs) { double loss=0; for(size_t i=0;i<xpoint.size();++i) { double e=output(xpoint[i])-ypoint[i]; loss+=e*e; } return std::isfinite(loss)?loss:kFailure; }
#ifdef CLASS
        double loss=0.0;
        for(size_t i=0;i<xpoint.size();++i) {
            double predicted[2]={0,0};
            if(create_rbf(pattern_dimension,num_weights,noutput,centers.data(),variances.data(),
                          weights.data(),input.data()+i*static_cast<size_t>(pattern_dimension),
                          predicted,expCount,violCount,widthMode)!=0) {trained=false;return kFailure;}
            for(int o=0;o<2;++o) loss+=std::pow(predicted[o]-targets[2*i+o],2.0);
        }
        return std::isfinite(loss)?loss:kFailure;
#else
        const double loss=trainClassError();
        return std::isfinite(loss)?loss:kFailure;
#endif
    } catch(const std::bad_alloc&) {trained=false;return kFailure;}
      catch(const std::length_error&) {trained=false;return kFailure;}
}

double Rbf::setWeightValuesFromPattern(double *pattern,int size) {
    trained=false; outputCount=1;
    if(onehot) return kFailure;
    if(!pattern || size<=0 || size%2!=0) return kFailure;
    int count=0;
    for(int i=0;i<size/2;++i) {
        if(!std::isfinite(pattern[i])) return kFailure;
        if(std::fabs(pattern[i])>0.5) ++count;
    }
    if(count==0) return kFailure;
    num_weights=count;
    try {
        if(!prepareBuffers(num_weights,1)) return kFailure;
        std::vector<double> targets;
        if(!preparePatterns(targets,1)) return kFailure;
        weight.resize(num_weights);
        setDimension(num_weights);
        // Preserve existing semantics: selected entries in the first half.
        // train_rbf overwrites these provisional weights, as in the original.
        int pos=0;
        for(int i=0;i<size/2;++i)
            if(std::fabs(pattern[i])>0.5) weights[pos++]=pattern[2*i];
        Kmeans(input.data(),centers.data(),variances.data(),
               static_cast<int>(xpoint.size()),pattern_dimension,num_weights);
        if(train_rbf(pattern_dimension,num_weights,1,static_cast<int>(xpoint.size()),
                     centers.data(),variances.data(),weights.data(),input.data(),targets.data(),widthMode)!=0)
            return kFailure;
        for(int i=0;i<num_weights;++i) weight[i]=weights[i];
        trained=true;
        const double v=funmin(weight);
        return std::isfinite(v)?v:kFailure;
    } catch(const std::bad_alloc&) {trained=false;return kFailure;}
      catch(const std::length_error&) {trained=false;return kFailure;}
}

double Rbf::train2() { return train1(); }

Matrix Rbf::classScores(Matrix x) {
    if(!trained || int(x.size())!=pattern_dimension || num_weights<=0 || centers.empty() || variances.empty() || weights.empty()) return {};
    for(double v:x) if(!std::isfinite(v)) return {};
    if(featureScaling) {
        if(featureMean.size()!=x.size() || featureScale.size()!=x.size()) return {};
        for(size_t j=0;j<x.size();++j) {
            x[j]=(x[j]-featureMean[j])/featureScale[j];
            if(!std::isfinite(x[j])) return {};
        }
    }
    Matrix result(outputCount);
    if(create_rbf(pattern_dimension,num_weights,outputCount,centers.data(),variances.data(),weights.data(),x.data(),result.data(),expCount,violCount,widthMode)!=0) return {};
    return result;
}
double Rbf::output(Matrix x) {
    Matrix r=classScores(x); if(r.empty()) return kFailure;
    if(onehot) return nclass[std::max_element(r.begin(),r.end())-r.begin()];
#ifdef CLASS
    return r[0]>r[1]?0.0:1.0;
#else
    return r[0];
#endif
}

void Rbf::getDeriv(Matrix,Matrix &) {}
