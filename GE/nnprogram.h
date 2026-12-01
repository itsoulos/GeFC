# ifndef __NNPROGRAM__H
# include <GE/program.h>
# include <GE/cprogram.h>
# include <MLMODELS/model.h>
# include <MLMODELS/neural.h>
# include <MLMODELS/rbf_model.h>
# include <MLMODELS/knn.h>
# include <MLMODELS/mapper.h>
# include <vector>
using namespace std;

# define MODEL_NEURAL		1
# define MODEL_RBF		2
# define MODEL_KNN		3

class NNprogram	:public Program
{
	private:
		vector<string> pstring;
		vector<int>    pgenome;
        vector<int> prefix;
        vector<double> errorWeights;
		int	model_type;
		int	pattern_dimension;
		Cprogram *program;
		Model	 *model;
		Mapper	 *mapper;
	public:
		NNprogram(int type,int pdimension,char *filename);
		void configureStage(int dimension, const vector<int>& fixed, const vector<double>& weights);
        vector<double> nextErrorWeights(double alpha);
        string	printF(vector<int> &genome);
		virtual double 	fitness(vector<int> &genome);
		Model	*getModel();
		Mapper	*getMapper();
		~NNprogram();
};
# define __NNPROGRAM__H
# endif
