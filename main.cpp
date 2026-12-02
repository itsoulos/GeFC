#include <iostream>
#include <vector>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <MLMODELS/knn.h>
# include <CORE/parameterlist.h>
# include <GE/population.h>
# include <GE/nnprogram.h>
# include <QDebug>
# include <QFile>
# include <QDir>
# include <QTextStream>
# include <QCoreApplication>

using namespace std;
int random_seed=1;
std::string fitness_mode="legacy";
bool class_onehot=false;
double diversity_lambda=0.1;

ParameterList   params;
Population      *pop;
NNprogram       *program;
char train_file[1024];
char test_file[1024];
int pattern_dimension;
int num_weights=10;

void init();
void run();
void done();

/**
 * @brief makeParams creates the parameter list.
 */
void makeParams()
{
    params.addParam(Parameter("train_file","","The used train file"));
    params.addParam(Parameter("test_file","","The used test file"));
    params.addParam(Parameter("data_dir",
        QDir::homePath()+"/Desktop/ERGASIES/FcCon/datasets/tenfolding/",
            "Directory with patterns"));
    params.addParam(Parameter("chromosomes",500,10,2000,"Number of chromosomes"));
    params.addParam(Parameter("generations",500,10,2000,"Number of generations"));
    params.addParam(Parameter("length",50,10,200,"Chromosome length per feature"));
    params.addParam(Parameter("selection_rate",0.1,0.0,1.0,"The used selection rate"));
    params.addParam(Parameter("mutation_rate",0.05,0.0,1.0,"The used mutation rate"));
    params.addParam(Parameter("features",1,1,100,"Number of created features"));
    params.addParam(Parameter("weights",10,1,100,"Number of used weights for ML MODEL"));
    params.addParam(Parameter("seed",1,1,2000,"Random seed"));
    QStringList widthModes;
    widthModes << "global" << "local";
    params.addParam(Parameter("rbf_width", "global", widthModes, "Gaussian width mode for RBF: global or local"));
    QStringList fitnessModes;
    fitnessModes << "legacy" << "mse" << "error" << "balanced_error" << "macro_precision"
                 << "macro_recall" << "macro_f1" << "weighted_f1" << "gmean" << "mcc" << "fisher" << "fisher_diversity" << "mse_diversity" << "macro_f1_diversity";
    params.addParam(Parameter("fitness", "legacy", fitnessModes, "Fitness metric for feature evolution"));
    QStringList fcModes; fcModes << "standard" << "sequential" << "error_guided";
    params.addParam(Parameter("fc_method","standard",fcModes,"Feature construction strategy"));
    params.addParam(Parameter("fc_refinement",0,0,1,"Joint refinement stage"));
    params.addParam(Parameter("fc_error_alpha",1.0,0.0,1000.0,"Weight increment for misclassified training patterns"));
    params.addParam(Parameter("diversity_lambda",0.1,0.0,1000.0,"Feature redundancy penalty"));
    params.addParam(Parameter("eval_rbf_bfgs",0,0,1,"Enable final RBF-BFGS evaluation"));
    params.addParam(Parameter("rbf_bfgs_maxiters",200,1,10000,"BFGS iteration limit"));
    params.addParam(Parameter("rbf_bfgs_tol",1e-6,1e-12,1.0,"BFGS gradient tolerance"));
    params.addParam(Parameter("rbf_bfgs_lambda",0.0,0.0,1000.0,"BFGS output weight penalty"));
    params.addParam(Parameter("eval_runs",30,1,1000,"Evaluation repetitions per classifier"));
    QStringList encodings; encodings << "scalar" << "onehot";
    params.addParam(Parameter("class_encoding","scalar",encodings,"Class output encoding"));
    params.addParam(Parameter("eval_weights",10,1,1000,"Hidden units (MLP/RBF) or neighbors (KNN)"));
    QStringList neuralScaleModes;
    neuralScaleModes << "none" << "zscore";
    params.addParam(Parameter("eval_neural_scale","none",neuralScaleModes,
        "Scale constructed features for final Neural evaluation only (training-fold statistics)"));
    params.addParam(Parameter("fc_rbf_scale","none",neuralScaleModes,
        "Scale mapped features for RBF construction fitness only"));
    QStringList evalTaskModes;
    evalTaskModes << "classification" << "regression";
    params.addParam(Parameter("eval_task","classification",evalTaskModes,
        "Final evaluation task: classification or regression"));
    params.addParam(Parameter("eval_prefix","gefc_eval","Prefix for evaluation TSV files"));
    params.addParam(Parameter("baseline_only",0,0,1,"Evaluate original input features without running GE"));
    QStringList model;
    model<<"rbf"<<"neural"<<"knn";
    params.addParam(Parameter("create_model",model[0],model,"The used model in feature construction"));
}
/**
 * @brief shouldTerminate terminates the application.
 */
void shouldTerminate()
{
    done();
    qApp->exit(0);
    exit(0);
}

/**
 * @brief printOption prints a help screen for a parameter
 * @param param
 */
void printOption(Parameter param)
{
    qDebug().noquote()<<"Parameter name:           "<<param.getName();
    qDebug().noquote()<<"\tParameter default value:"<<param.getValue();
    qDebug().noquote()<<"\tParameter purpose:      "<<param.getHelp();
}

/**
 * @brief error display an error message and terminates the application.
 * @param message
 */
void error(QString message)
{
    printf("Fatal error %s \n",message.toStdString().c_str());
    shouldTerminate();
}

/**
 * @brief printHelp prints a help screen for all parameters and terminates the application.
 */
void    printHelp()
{
    qDebug().noquote()<<"PARAMETERS\n=================================================";
    for(int i=0;i<params.countParameters();i++)
        printOption(params.getParam(i));
    shouldTerminate();
}

/**
 * @brief init initialize the application.
 */
void init()
{
    makeParams();
}

/**
 * @brief checkDataFiles check and train train and test files
 */
void checkDataFiles()
{
    if(params.getParam("train_file").getValue().isEmpty())
        error("Empty training file");
    if(params.getParam("test_file").getValue().isEmpty())
        error("Empty test file");
    QString datadir = params.getParam("data_dir").getValue();
    QString name1=datadir+params.getParam("train_file").getValue();
    QString name2=datadir+params.getParam("test_file").getValue();
    QFile fp1(name1);
    if(!fp1.exists()) error("train file "+name1+" not exists");
    QFile fp2(name2);
    if(!fp2.exists())
    {
         error("test file not exists");
    }
    int dim1=0,dim2=0;
    fp1.open(QIODevice::ReadOnly);
    fp2.open(QIODevice::ReadOnly);
    QTextStream st1(&fp1);
    st1>>dim1;
    QTextStream st2(&fp2);
    st2>>dim2;
    if(dim1!=dim2)
    {
        fp1.close();
        fp2.close();
        error("Dimensions in train and test are not the same");
    }
}


/**
 * @brief testFeatures evaluates the constructed features.
 */
static void summarize(const std::vector<double> &values, double &mean, double &sd)
{
    mean=sd=0.0;
    if (values.empty()) return;
    for (double v:values) mean+=v;
    mean/=values.size();
    if (values.size()<2) return;
    for (double v:values) sd+=(v-mean)*(v-mean);
    sd=std::sqrt(sd/(values.size()-1));
}

void testFeatures(Mapper *evaluationMapper,int evaluationDimension)
{
    const int runs=params.getParam("eval_runs").getValue().toInt();
    const int weights=params.getParam("eval_weights").getValue().toInt();
    const std::string prefix=params.getParam("eval_prefix").getValue().toStdString();
    const std::string runsPath=prefix+"_runs.tsv";
    const std::string summaryPath=prefix+"_summary.tsv";
    const std::string confusionPath=prefix+"_confusion.tsv";
    FILE *fr=fopen(runsPath.c_str(),"w");
    FILE *fs=fopen(summaryPath.c_str(),"w");
    FILE *fc=fopen(confusionPath.c_str(),"w");
    if (!fr || !fs || !fc) {
        fprintf(stderr,"Cannot open evaluation TSV output files (prefix=%s)\n",prefix.c_str());
        if(fr) fclose(fr); if(fs) fclose(fs); if(fc) fclose(fc);
        return;
    }
    const bool regression=params.getParam("eval_task").getValue()=="regression";
    if(regression) {
        fprintf(fr,"classifier\trun\tseed\tmse\trmse\tmae\tr2\n");
    } else fprintf(fr,"classifier\trun\tseed\taccuracy\tclass_error\tmacro_precision\tmacro_recall\tmacro_f1\tweighted_precision\tweighted_recall\tweighted_f1\n");
    fprintf(fs,"classifier\tmetric\tmean\tstddev\tvalid_runs\n");
    fprintf(fc,"classifier\trun\ttrue_class\tpredicted_class\tcount\n");
    const char *names[]={"neural","rbf","knn","rbf_bfgs"};
    const char *classificationMetrics[]={"accuracy","class_error","macro_precision","macro_recall","macro_f1","weighted_precision","weighted_recall","weighted_f1"};
    const char *regressionMetrics[]={"mse","rmse","mae","r2"};
    const char **metrics=regression ? regressionMetrics : classificationMetrics;
    const int metricCount=regression ? 4 : 8;
    for(int modelIndex=0;modelIndex<(params.getParam("eval_rbf_bfgs").getValue().toInt()?4:3);++modelIndex) {
        Model *model=nullptr;
        if(modelIndex==0) {
            Neural *neural=new Neural(evaluationMapper);
            neural->setFeatureScaling(params.getParam("eval_neural_scale").getValue()=="zscore");
            model=neural;
        }
        else if(modelIndex==1 || modelIndex==3) {
            Rbf *rbf=new Rbf(evaluationMapper);
            rbf->setWidthMode(params.getParam("rbf_width").getValue()=="local" ? RbfWidthMode::Local : RbfWidthMode::Global);
            if(modelIndex==3) rbf->enableBfgs(params.getParam("rbf_bfgs_maxiters").getValue().toInt(),params.getParam("rbf_bfgs_tol").getValue().toDouble(),params.getParam("rbf_bfgs_lambda").getValue().toDouble());
            model=rbf;
        } else model=new KNN(evaluationMapper);
        model->setOneHot(class_onehot && modelIndex!=2);
        model->readPatterns(train_file);
        model->setPatternDimension(evaluationDimension);
        const int effectiveWeights=(modelIndex==2) ? std::min(weights,model->getNumPatterns()-1) : weights;
        if(effectiveWeights<1) {
            fprintf(stderr,"Skipping %s: at least two training patterns are required\n",names[modelIndex]);
            delete model;
            continue;
        }
        model->setNumOfWeights(effectiveWeights);
        std::vector<double> values[8];
        const int classifierRuns=(modelIndex==2) ? 1 : runs;
        for(int i=1;i<=classifierRuns;++i) {
            // Reuse the same seeds for all classifiers. KNN is deterministic.
            srand48(i);
            const double trainResult=model->train2();
            if(!std::isfinite(trainResult) || trainResult>=1e100) {
                fprintf(stderr,"Warning: %s run %d returned non-finite train result\n",names[modelIndex],i);
                continue;
            }
            if(regression) {
                RegressionReport rr=model->evaluateRegressionTest(test_file);
                if(!rr.valid) {
                    fprintf(stderr,"Warning: %s run %d regression evaluation failed\n",names[modelIndex],i);
                    continue;
                }
                const double v[]={rr.mse,rr.rmse,rr.mae,rr.r2};
                fprintf(fr,"%s\t%d\t%d",names[modelIndex],i,i);
                for(int m=0;m<4;++m) { values[m].push_back(v[m]); fprintf(fr,"\t%.12g",v[m]); }
                fprintf(fr,"\n");
                continue;
            }
            ClassificationReport r=model->evaluateTest(test_file);
            if(!r.valid) {
                fprintf(stderr,"Warning: %s run %d evaluation failed\n",names[modelIndex],i);
                continue;
            }
            const double v[]={r.accuracy,r.error,r.macro_precision,r.macro_recall,r.macro_f1,
                              r.weighted_precision,r.weighted_recall,r.weighted_f1};
            fprintf(fr,"%s\t%d\t%d",names[modelIndex],i,i);
            for(int m=0;m<8;++m) { values[m].push_back(v[m]); fprintf(fr,"\t%.12g",v[m]); }
            fprintf(fr,"\n");
            for(size_t a=0;a<r.labels.size();++a)
                for(size_t b=0;b<r.labels.size();++b)
                    fprintf(fc,"%s\t%d\t%.17g\t%.17g\t%lld\n",names[modelIndex],i,
                            r.labels[a],r.labels[b],r.confusion[a*r.labels.size()+b]);
        }
        printf("\n%s EVALUATION (%zu valid runs)\n",names[modelIndex],values[0].size());
        for(int m=0;m<metricCount;++m) {
            double mean,sd; summarize(values[m],mean,sd);
            fprintf(fs,"%s\t%s\t%.12g\t%.12g\t%zu\n",names[modelIndex],metrics[m],mean,sd,values[m].size());
            printf("  %s = %.6f +/- %.6f\n",metrics[m],mean,sd);
        }
        delete model;
    }
    fclose(fr); fclose(fs); fclose(fc);
    printf("Evaluation files: %s, %s, %s\n",runsPath.c_str(),summaryPath.c_str(),confusionPath.c_str());
}
/**
 * @brief run executes the Feature Construction process.
 */
void run()
{
    checkDataFiles();
    int model_type=0;
    QString model = params.getParam("create_model").getValue();
    if(model=="rbf")
        model_type=MODEL_RBF;
    else
    if(model=="neural")
        model_type=MODEL_NEURAL;
    else
        model_type=MODEL_KNN;
    fitness_mode = params.getParam("fitness").getValue().toStdString();
    diversity_lambda=params.getParam("diversity_lambda").getValue().toDouble();
    if(params.getParam("eval_task").getValue()=="regression" && (fitness_mode=="fisher" || fitness_mode=="fisher_diversity" || fitness_mode=="macro_f1_diversity")) { fprintf(stderr,"Classification-only fitness\n"); exit(2); }
    printf("FITNESS MODE = %s\n", fitness_mode.c_str());
    random_seed = params.getParam("seed").getValue().toInt();
    num_weights = params.getParam("weights").getValue().toInt();
    srand(random_seed);
    srand48(random_seed);
    pattern_dimension = params.getParam("features").getValue().toInt();

    strcpy(train_file,
           QString(params.getParam("data_dir").getValue()+
           params.getParam("train_file").getValue()).toStdString().c_str());

    strcpy(test_file,
           QString(params.getParam("data_dir").getValue()+
                   params.getParam("test_file").getValue()).toStdString().c_str());

    program = new NNprogram(model_type,pattern_dimension,train_file);
    if (model_type == MODEL_RBF) {
        Rbf *rbfModel = dynamic_cast<Rbf*>(program->getModel());
        if (rbfModel) rbfModel->setFeatureScaling(params.getParam("fc_rbf_scale").getValue()=="zscore");
        if (rbfModel) rbfModel->setWidthMode(
            params.getParam("rbf_width").getValue()=="local" ? RbfWidthMode::Local : RbfWidthMode::Global);
    }
    int pcount = params.getParam("chromosomes").getValue().toInt();
    int length = params.getParam("length").getValue().toInt();
    const auto fc=params.getParam("fc_method").getValue();
    if(fc!="standard") {
        const bool guided=fc=="error_guided";
        const bool refine=params.getParam("fc_refinement").getValue().toInt()!=0;
        const int stages=pattern_dimension+(refine?1:0);
        const int budget=params.getParam("generations").getValue().toInt();
        if(budget<stages || (guided && (params.getParam("eval_task").getValue()!="classification" || fitness_mode!="error" || model_type==MODEL_KNN))) {
            fprintf(stderr,"Invalid staged configuration: error_guided requires classification, error fitness and RBF or neural; generations >= stages\n"); exit(2);
        }
        vector<int> fixed;
        vector<double> weights;
        int globalGeneration=0;
        program->getModel()->setNumOfWeights(num_weights);
        for(int stage=1;stage<=stages;++stage) {
            const bool joint=stage>pattern_dimension;
            const int dim=joint?pattern_dimension:stage;
            program->configureStage(dim,joint?vector<int>{}:fixed,joint?vector<double>{}:weights);
            pop=new Population(pcount,joint?dim*length:length,program);
            pop->setSelectionRate(params.getParam("selection_rate").getValue().toDouble());
            pop->setMutationRate(params.getParam("mutation_rate").getValue().toDouble());
            if(joint) pop->seedGenome(fixed);
            const int count=budget/stages+(stage<=budget%stages?1:0);
            vector<int> best;
            double bestFitness=-1e100;
            for(int i=0;i<count;++i) {
                pop->nextGeneration();
                auto candidate=pop->getBestGenome();
                double f=program->fitness(candidate);
                if(f>bestFitness) {bestFitness=f;best=candidate;}
                printf("FC_STAGE=%d/%d FEATURES=%d\nGENERATION=%d FITNESS=%.8lg\n",stage,stages,dim,++globalGeneration,bestFitness);
                fflush(stdout);
            }
            if(best.empty() || program->fitness(best)<=-1e100) {fprintf(stderr,"No valid staged genome\n"); exit(2);}
            printf("PROGRAMS=\n%s",program->printF(best).c_str());
            if(guided && stage<pattern_dimension) {
                weights=program->nextErrorWeights(params.getParam("fc_error_alpha").getValue().toDouble());
                if(weights.empty()) {fprintf(stderr,"Cannot calculate error weights\n");exit(2);}
            }
            if(joint) fixed=best; else fixed.insert(fixed.end(),best.begin(),best.end());
            delete pop; pop=nullptr;
        }
        testFeatures(program->getMapper(),pattern_dimension);
        return;
    }
    pop=new Population(pcount,pattern_dimension*length,program);
    pop->setSelectionRate(params.getParam("selection_rate").getValue().toDouble());
    pop->setMutationRate(params.getParam("mutation_rate").getValue().toDouble());
    program->getModel()->setPatternDimension(pattern_dimension);
    program->getModel()->setNumOfWeights(num_weights);

    vector<int> genome;
    genome.resize(length*pattern_dimension);
    int generations = params.getParam("generations").getValue().toInt();
    for(int i=1;i<=generations;i++)
    {
        pop->nextGeneration();
        genome=pop->getBestGenome();
        string s=program->printF(genome);

        printf("GENERATION=%d FITNESS=%.8lg\nPROGRAMS=\n%s",
                   i,pop->getBestFitness(),s.c_str());
        program->fitness(genome);
        // Holdout data is evaluated only after evolution.
        if(fabs(pop->getBestFitness())<1e-7) break;
    }

    testFeatures(program->getMapper(),pattern_dimension);
}

/**
 * @brief done terminates the process;
 */
void done()
{
    if(pop!=NULL)
    {
        delete pop;
        pop = NULL;
    }
    if(program!=NULL)
    {
        delete program;
        program = NULL;
    }
}

/**
 * @brief parseCmdLine obtains the parameters from the command line.
 * @param args
 */
void parseCmdLine(QStringList args)
{
    QString lastParam="";
    for(int i=1;i<args.size();i++)
    {
        if(args[i]=="--help") printHelp();
        QStringList lst = args[i].split("=");
        if(lst.size()<=1)
            error(QString("Fatal error %1 not an option").arg(args[i]));
        QString name = lst[0];
        QString value = lst.mid(1).join("=");
        if(name.startsWith("--"))
            name = name.mid(2);
        if (name == "rbf-width") name = "rbf_width";
        if(value=="")
        {
            error(QString("Param %1 is empty.").arg(value));
        }
        bool foundParameter = false;
        //check in mainParams
        if(params.contains(name))
        {
            params.setParam(name,value);
            foundParameter=true;
        }
        if(!foundParameter)
            error(QString("Parameter %1 not found.").arg(name));
    }
}
int main(int argc,char **argv)
{
    QCoreApplication app(argc,argv);
    setlocale(LC_ALL,"C");
    init();
    parseCmdLine(app.arguments());
    class_onehot=params.getParam("class_encoding").getValue()=="onehot";
    if(class_onehot && params.getParam("eval_task").getValue()=="regression") { fprintf(stderr,"Onehot requires classification\n"); return 2; }
    if(params.getParam("baseline_only").getValue().toInt()==1) {
        checkDataFiles();
        const QString base=params.getParam("data_dir").getValue();
        const QString tr=base+params.getParam("train_file").getValue();
        const QString te=base+params.getParam("test_file").getValue();
        const QByteArray trainBytes=tr.toLocal8Bit();
        const QByteArray testBytes=te.toLocal8Bit();
        snprintf(train_file,sizeof(train_file),"%s",trainBytes.constData());
        snprintf(test_file,sizeof(test_file),"%s",testBytes.constData());
        FILE *fp=fopen(train_file,"r");
        int originalDimension=0;
        if(!fp || fscanf(fp,"%d",&originalDimension)!=1 || originalDimension<=0) {
            if(fp) fclose(fp);
            fprintf(stderr,"Cannot read baseline input dimension\n");
            return 2;
        }
        fclose(fp);
        Mapper identity(originalDimension);
        vector<string> expressions;
        for(int j=1;j<=originalDimension;++j) expressions.push_back("x"+std::to_string(j));
        identity.setExpr(expressions);
        printf("BASELINE: original features=%d, no GE\n",originalDimension);
        testFeatures(&identity,originalDimension);
    } else {
        run();
        done();
    }
    return 0;
}
