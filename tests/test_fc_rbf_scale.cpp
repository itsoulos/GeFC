#include <MLMODELS/rbf_model.h>
#include <cassert>
#include <cstdio>
#include <cmath>
#include <unistd.h>
int random_seed=1;
double sig(const double* x){return 1.0/(1.0+std::exp(-x[0]));}
int main(){
 char path[]="/tmp/gefc_scale_XXXXXX"; int fd=mkstemp(path); assert(fd>=0); FILE* f=fdopen(fd,"w");
 fprintf(f,"3\n12\n"); for(int i=0;i<12;++i) fprintf(f,"%.17g %.17g 7 %d\n",double(i/4)*40000+100*(i%4),double(i/4)*2+.01*(i%4),i/4); fclose(f);
 Mapper m(3); m.setExpr({"x1","x2","x3"}); Rbf a(&m); a.setOneHot(true); a.setFeatureScaling(true); a.readPatterns(path); a.setPatternDimension(3); a.setNumOfWeights(3); srand48(1); assert(a.train1()<1e100); auto rep=a.evaluateTest(path); assert(rep.valid && rep.accuracy>.8); assert(a.getXpoint(4)[0]==40000); assert(a.output({40000,2,7})==1); printf("scaled onehot accuracy=%g\n",rep.accuracy);
 m.setExpr({"x1*2+10","x2*3-5","x3"}); srand48(1); assert(a.train1()<1e100); auto rep2=a.evaluateTest(path); assert(rep2.valid && fabs(rep2.accuracy-rep.accuracy)<1e-12); assert(a.output({80010,1,7})==1); unlink(path); puts("refit and affine invariance OK");
}
