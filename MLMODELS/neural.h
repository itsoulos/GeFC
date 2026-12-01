# ifndef __NEURAL__H
# define __NEURAL__H
# include <MLMODELS/model.h>
class Neural :public Model
{
    Matrix classScores(Matrix x) override;
    double trainOneHot(int iters);
    double oneHotObjective(const Matrix &x, Matrix *g);
    bool featureScalingEnabled = false;
    bool featureScalingReady = false;
    Matrix featureMean, featureScale;
    double scaledFeature(double x, int j) const;
    bool fitFeatureScaling();
	public:
		Neural(Mapper *m);
        double funmin(Matrix x) override;
        void granal(Matrix x,Matrix &g) override;
        void setFeatureScaling(bool enabled);
		double	countViolate(double limit);
		virtual double train1();
		virtual double train2();
		virtual double output(Matrix x);
		virtual void   getDeriv(Matrix x,Matrix &g);
		void	setWeights(Matrix x);
		~Neural();
};

# endif
