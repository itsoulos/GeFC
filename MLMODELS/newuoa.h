# ifndef __METHOD__NEWUOA__H
# define __METHOD__NEWUOA__H
# include <MLMODELS/problem.h>

typedef vector<double> Data;
double min_newuoa(Data &x,MinInfo &Info);

class Newuoa 
{
	private:
		int maxiters;
		int iprint;
		Data xpoint;
		double ypoint;
		Problem *problem;
	public:
		Newuoa(Problem *p,int M,int I,Data x,double y);
		Data getx();
		double gety();
		virtual void Solve();
		~Newuoa();
};
# endif
