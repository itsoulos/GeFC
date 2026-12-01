#pragma once
#include <vector>
#include <cmath>
#include <algorithm>
#include <map>
// Scores only training data. Standardization is internal to the criterion.
namespace FeatureFitness {
using Rows=std::vector<std::vector<double>>;
inline bool scores(Rows &z,const std::vector<double>& y,bool fisher,bool diversity,double &f,double &r) {
 const size_t n=z.size(); if(n<2 || y.size()!=n || z[0].empty()) return false;
 const size_t k=z[0].size(); f=0; r=0;
 std::map<double,size_t> labels; std::vector<size_t> ids(n), counts;
 if(fisher) { for(size_t i=0;i<n;++i){ if(!std::isfinite(y[i])) return false; auto p=labels.emplace(y[i],labels.size()); ids[i]=p.first->second; } counts.resize(labels.size()); for(auto i:ids) ++counts[i]; if(counts.size()<2) return false; }
 for(size_t j=0;j<k;++j){
  double scale=0; for(auto &row:z){ if(row.size()!=k || !std::isfinite(row[j])) return false; scale=std::max(scale,std::abs(row[j])); }
  if(scale==0) return false;
  double mean=0; for(auto &row:z) mean+=row[j]/scale; mean/=n;
  double ss=0; for(auto &row:z){ row[j]=row[j]/scale-mean; ss+=row[j]*row[j]; }
  if(ss/n<=1e-24) return false;
  double norm=std::sqrt(ss); for(auto &row:z) row[j]/=norm;
  if(fisher){ std::vector<double> sums(counts.size()); for(size_t i=0;i<n;++i) sums[ids[i]]+=z[i][j]; double between=0; for(size_t c=0;c<counts.size();++c) between+=sums[c]*sums[c]/counts[c]; f+=1-std::min(1.0,std::max(0.0,between)); }
 }
 if(fisher) f/=k;
 if(diversity && k>1){ for(size_t a=0;a<k;++a) for(size_t b=a+1;b<k;++b){ double dot=0; for(auto &row:z) dot+=row[a]*row[b]; r+=std::min(1.0,std::abs(dot)); } r*=2.0/(double(k)*(k-1)); }
 return std::isfinite(f)&&std::isfinite(r);
}
}
