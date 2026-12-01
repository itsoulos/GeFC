#include <GE/featurefitness.h>
#include <cassert>
int main(){using namespace FeatureFitness; double f,r; std::vector<double> y{0,0,1,1}; Rows z{{0,0},{0,0},{1,2},{1,2}}; assert(scores(z,y,true,true,f,r)); assert(f<1e-12 && std::abs(r-1)<1e-12); z={{0,0},{1,1},{0,1},{1,0}}; assert(scores(z,y,true,true,f,r)); assert(std::abs(f-1)<1e-12 && r<1e-12); z={{0},{0},{0},{0}}; assert(!scores(z,y,true,true,f,r)); }
