#ifndef __FC_RBF__H
#define __FC_RBF__H
#include <MLMODELS/model.h>
#include <MLMODELS/Rbf.h>
#include <vector>

class Rbf : public Model {
private:
    std::vector<double> input, centers, variances, weights;
    int expCount=0, violCount=0;
    bool trained=false;
    RbfWidthMode widthMode=RbfWidthMode::Global;
    bool prepareBuffers(int hidden, int outputs);
    bool preparePatterns(std::vector<double>& targets, int outputs);
public:
    explicit Rbf(Mapper *m);
    void setWidthMode(RbfWidthMode mode) { if (widthMode != mode) { widthMode=mode; trained=false; } }
    RbfWidthMode getWidthMode() const { return widthMode; }
    double setWeightValuesFromPattern(double *pattern, int size);
    double train1() override;
    double train2() override;
    double output(Matrix x) override;
    void getDeriv(Matrix x, Matrix &g) override;
    ~Rbf() = default;
};
#endif
