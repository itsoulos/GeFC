# ifndef __MODEL__H
# define __MODEL__H

# include <MLMODELS/problem.h>
# include <MLMODELS/mapper.h>
# include <string>

extern Matrix		xmax;
extern Matrix		xmin;
extern Matrix		xmean;
extern Matrix		xstd;
extern Matrix		xcurrent;

struct ClassificationReport {
    double accuracy = 0.0, error = 0.0;
    double macro_precision = 0.0, macro_recall = 0.0, macro_f1 = 0.0;
    double weighted_precision = 0.0, weighted_recall = 0.0, weighted_f1 = 0.0;
    std::vector<double> labels;
    std::vector<long long> confusion; // row=true, column=predicted
    bool valid = false;
};

struct RegressionReport {
    double mse=0.0, rmse=0.0, mae=0.0, r2=0.0;
    bool valid=false;
};

class Model :public Problem
{
	protected:
		int    isvalidation;
        bool onehot=false;
        virtual Matrix classScores(Matrix x) { return {}; }
        int classIndex(double y) const { for(size_t i=0;i<nclass.size();++i) if(fabs(nclass[i]-y)<1e-5) return i; return -1; }
		Matrix 	weight;
		int	num_weights;
		int	pattern_dimension;
		int	original_dimension;
		vector<Matrix> 	origx;
		Matrix	  	origy;
		vector<Matrix> 	xpoint;
		Matrix		ypoint;
		Matrix		nclass;

	public:

		Mapper	*mapper;
        void setOneHot(bool enabled) { onehot=enabled; }
		Model(Mapper *m);
		void	setPatternDimension(int d);
		void	setNumOfWeights(int w);
		void 	readPatterns(char *filename);
		void	replacePattern(int pos,Matrix x,double y);
		int	getPatternDimension() const;
		int	getOriginalDimension() const;
		int	getNumOfWeights() const;
		int	getNumPatterns() const;
		Matrix	getWeights();
		Matrix	getXpoint(int pos);
		double  getYPoint(int pos);
		double  getModelAtPoint(int pos);
		/*	BASIKH SHMEIOSI
		 *	train1: Kaleitai gia tin ekpaideysi toy genetikou.
		 *	train2: Kaleitai otan teleiosei i parapano ekpaideysi.
		 * */
		virtual	double 	train1()=0;
		virtual double	train2()=0;
		virtual double	output(Matrix x)=0;
		virtual void	getDeriv(Matrix x,Matrix &g)=0;
		
		virtual double	funmin(Matrix x);
		virtual void    granal(Matrix x,Matrix &g);
		void	transform(Matrix x,Matrix &xx);
		double  valError();
		void	enableValidation();
		double	testError(char *filename);
		double	classTestError(char *filename,double &precision,double &recall);
        ClassificationReport evaluateTest(char *filename);
        RegressionReport evaluateRegressionTest(char *filename);
		void	print(char *train,char *itest,char *otest);
		void	randomizeWeights();
		double trainClassError();
		vector<double> errorWeights(double alpha);
        double weightedClassError(const vector<double>& weights);
        bool featureScores(bool fisher,bool diversity,double &f,double &r);
        virtual double classificationFitness(const std::string &mode);
		static double scoreLabels(const std::vector<double> &truth, const std::vector<double> &pred, const std::string &mode);
		virtual ~Model();
};

# endif
