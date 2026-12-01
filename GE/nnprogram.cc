# include <GE/nnprogram.h>
NNprogram::NNprogram(int type,int pdimension,char *filename)
{
	FILE *fp=fopen(filename,"r");
	if(!fp) return;
	int d;
	fscanf(fp,"%d",&d);
	mapper=new Mapper(d);
	fclose(fp);	
	model_type = type;
	if(type == MODEL_NEURAL)
		model = new Neural(mapper);
	else
	if(type == MODEL_RBF)
		model = new Rbf(mapper);
	else
		model = new KNN(mapper);
	pattern_dimension = pdimension;
	program = new Cprogram(d,pdimension);
	setStartSymbol(program->getStartSymbol());
	extern bool class_onehot;
    model->setOneHot(class_onehot && type!=MODEL_KNN);
    model->readPatterns(filename);
	pstring.resize(pattern_dimension);
	pgenome.resize(0);
}

void NNprogram::configureStage(int dimension, const vector<int>& fixed, const vector<double>& weights) {
    pattern_dimension=dimension; prefix=fixed; errorWeights=weights;
    pstring.resize(dimension); model->setPatternDimension(dimension);
}
vector<double> NNprogram::nextErrorWeights(double alpha) {
    return model->errorWeights(alpha);
}
string NNprogram::printF(vector<int> &candidate)
{
    vector<int> genome=prefix; genome.insert(genome.end(),candidate.begin(),candidate.end());
	string ret="";
	if(pgenome.size()!=genome.size()/pattern_dimension)
		pgenome.resize(genome.size()/pattern_dimension);
	for(int i=0;i<pattern_dimension;i++)
	{
		for(int j=0;j<genome.size()/pattern_dimension;j++)
			pgenome[j]=genome[i*genome.size()/pattern_dimension+j];
		int redo=0;
		pstring[i]=printRandomProgram(pgenome,redo);
		if(redo>=REDO_MAX) return "";
		char str[10];
		sprintf(str,"f%d(x)=",i+1);
		ret+=str;
		ret+=pstring[i];
		ret+="\n";
	}
	return ret;
}

double 	NNprogram::fitness(vector<int> &candidate)
{
    vector<int> genome=prefix; genome.insert(genome.end(),candidate.begin(),candidate.end());
	double value=0.0;
	extern std::string fitness_mode;
	if(pgenome.size()!=genome.size()/pattern_dimension)
		pgenome.resize(genome.size()/pattern_dimension);
	for(int i=0;i<pattern_dimension;i++)
	{
		for(int j=0;j<pgenome.size();j++)
			pgenome[j]=genome[i*genome.size()/pattern_dimension+j];
		int redo=0;
		pstring[i]=printRandomProgram(pgenome,redo);
		if(redo>=REDO_MAX) return -1e+100;
	}
	mapper->setExpr(pstring);
	extern double diversity_lambda;
    const bool fisher=fitness_mode=="fisher" || fitness_mode=="fisher_diversity";
    const bool diversity=fitness_mode=="fisher_diversity" || fitness_mode=="mse_diversity" || fitness_mode=="macro_f1_diversity";
    double f=0,r=0;
    model->setPatternDimension(pattern_dimension);
    if((fisher || diversity) && !model->featureScores(fisher,diversity,f,r)) return -1e100;
    if(fisher) return -(f+diversity_lambda*r);
    const std::string base=fitness_mode=="mse_diversity"?"mse":fitness_mode=="macro_f1_diversity"?"macro_f1":fitness_mode;
    int iters;
	double avgvalue=0.0;
	extern int random_seed;
	const int maxiters=1;
	for(iters=1;iters<=maxiters;iters++)
	{
	srand48(random_seed+iters);
	model->setPatternDimension(pattern_dimension);
	if(model_type==MODEL_NEURAL) model->randomizeWeights();
	value=model->train1();
	if(std::isfinite(value) && fabs(value)<1e100 && fitness_mode!="legacy")
		value=errorWeights.empty()?model->classificationFitness(base):model->weightedClassError(errorWeights);
	if(isnan(value) || isinf(value)) return -1e+100;
	if(fabs(value)>=1e+100) return -1e+100;
	avgvalue+=value;
	}
	return -(avgvalue/maxiters+diversity_lambda*r);
	return -value;
}

Model	*NNprogram::getModel()
{
	return model;
}

Mapper	*NNprogram::getMapper()
{
	return mapper;
}

NNprogram::~NNprogram()
{
	delete program;
	delete model;
	delete mapper;
}

