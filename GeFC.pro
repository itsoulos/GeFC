TEMPLATE = app
CONFIG += console c++17
CONFIG -= app_bundle
QMAKE_CXXFLAGS_RELEASE += -O3 -fopenmp -unroll-loops -omit-frame-pointer -Winline -unsafe-math-optimizations -mtune=native  -pthread
QMAKE_CFLAGS_RELEASE += -O3 -march=native -fopenmp -unroll-loops -omit-frame-pointer -Winline -unsafe-math-optimizations -mtune=native -pthread

QMAKE_CXXFLAGS += -O3  -fopenmp -unroll-loops -omit-frame-pointer -Winline -unsafe-math-optimizations -mtune=native  -pthread
QMAKE_CFLAGS += -O3 -fopenmp -unroll-loops -omit-frame-pointer -Winline -unsafe-math-optimizations -mtune=native  -pthread

QMAKE_LFLAGS += -O3
SOURCES += \
        CORE/collection.cc \
        CORE/dataset.cpp \
        CORE/parameter.cpp \
        CORE/parameterlist.cpp \
        GE/cprogram.cc \
        GE/doublestack.cc \
        GE/fparser.cc \
        GE/fpoptimizer.cc \
        GE/grs.cc \
        GE/grspopulation.cc \
        GE/nnprogram.cc \
        GE/population.cc \
        GE/program.cc \
        GE/rlsprogram.cc \
        GE/rule.cc \
        GE/symbol.cc \
        MLMODELS/Rbf.cc \
        MLMODELS/gensolver.cc \
        MLMODELS/kmeans.cc \
        MLMODELS/knn.cc \
        MLMODELS/levmarq.cc \
        MLMODELS/mapper.cc \
        MLMODELS/matrix_functions.cc \
        MLMODELS/model.cc \
        MLMODELS/neural.cc \
        MLMODELS/newuoa.cc \
        MLMODELS/problem.cc \
        MLMODELS/rbf_model.cc \
        MLMODELS/rbfsolver.cc \
        MLMODELS/tolmin.cc \
        main.cpp

HEADERS += \
    GE/featurefitness.h \
    CORE/collection.h \
    CORE/dataset.h \
    CORE/parameter.h \
    CORE/parameterlist.h \
    GE/cprogram.h \
    GE/doublestack.h \
    GE/fparser.hh \
    GE/fpconfig.hh \
    GE/fptypes.hh \
    GE/grs.h \
    GE/grspopulation.h \
    GE/nnprogram.h \
    GE/population.h \
    GE/program.h \
    GE/rlsprogram.h \
    GE/rule.h \
    GE/symbol.h \
    MLMODELS/Rbf.h \
    MLMODELS/f2c.h \
    MLMODELS/gensolver.h \
    MLMODELS/kmeans.h \
    MLMODELS/knn.h \
    MLMODELS/levmar.h \
    MLMODELS/levmarq.h \
    MLMODELS/mapper.h \
    MLMODELS/matrix_functions.h \
    MLMODELS/model.h \
    MLMODELS/neural.h \
    MLMODELS/newuoa.h \
    MLMODELS/problem.h \
    MLMODELS/rbf_model.h \
    MLMODELS/rbf_bfgs.h \
    MLMODELS/rbfsolver.h
