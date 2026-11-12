/* Memory-bounded RBF training with regularized normal equations.
 * The original common Gaussian width is deliberately retained.
 * No input normalization or sample reweighting is performed.
 */
#include "Rbf.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <new>
#include <stdexcept>
#include <vector>

namespace {
constexpr double kMinWidth = 1e-3;

bool common_width(int in_n, int hid_n, const double *variances, double &width) {
    width = 0.0;
    for (int j=0; j<hid_n; ++j)
        for (int d=0; d<in_n; ++d) {
            const double v = variances[static_cast<size_t>(j)*in_n+d];
            if (!std::isfinite(v) || v < 0.0) return false;
            width += v;
        }
    if (!std::isfinite(width)) return false;
    if (width < 1e-8) width = kMinWidth;
    return true;
}

bool widths_for_mode(int in_n, int hid_n, const double *variances,
                     RbfWidthMode mode, std::vector<double> &widths) {
    if (mode != RbfWidthMode::Global && mode != RbfWidthMode::Local) return false;
    widths.resize(static_cast<size_t>(hid_n));
    if (mode == RbfWidthMode::Global) {
        double width;
        if (!common_width(in_n, hid_n, variances, width)) return false;
        std::fill(widths.begin(), widths.end(), width);
    } else {
        for (int j=0; j<hid_n; ++j) {
            double sum=0.0;
            for (int d=0; d<in_n; ++d) {
                const double v=variances[static_cast<size_t>(j)*in_n+d];
                if (!std::isfinite(v) || v<0.0) return false;
                sum+=v;
            }
            if (!std::isfinite(sum)) return false;
            widths[j]=std::max(sum,kMinWidth);
        }
    }
    return true;
}

bool features(int in_n, int hid_n, const double *centers,
              const double *x, const std::vector<double> &widths, std::vector<double> &phi) {
    for (int j=0; j<hid_n; ++j) {
        double dist2=0.0;
        for (int d=0; d<in_n; ++d) {
            const double a=x[d], b=centers[static_cast<size_t>(j)*in_n+d];
            if (!std::isfinite(a) || !std::isfinite(b)) return false;
            const double delta=a-b;
            if (!std::isfinite(delta)) return false;
            dist2 += delta*delta;
        }
        if (std::isnan(dist2)) return false;
        // Infinite squared distance is a valid underflow case: phi = 0.
        phi[j]=std::exp(-dist2/(2.0*widths[j]));
    }
    return true;
}

// Solve SPD system A*X=B via Cholesky, in place. A is h*h, B is h*out.
bool cholesky_solve(std::vector<double> &a, std::vector<double> &b,
                    int h, int out) {
    for (int i=0; i<h; ++i) {
        for (int j=0; j<=i; ++j) {
            double s=a[static_cast<size_t>(i)*h+j];
            for (int k=0; k<j; ++k)
                s -= a[static_cast<size_t>(i)*h+k]*a[static_cast<size_t>(j)*h+k];
            if (i==j) {
                if (!(s>0.0) || !std::isfinite(s)) return false;
                a[static_cast<size_t>(i)*h+i]=std::sqrt(s);
            } else {
                a[static_cast<size_t>(i)*h+j]=s/a[static_cast<size_t>(j)*h+j];
            }
        }
    }
    for (int i=0; i<h; ++i)
        for (int o=0; o<out; ++o) {
            double s=b[static_cast<size_t>(i)*out+o];
            for (int k=0; k<i; ++k)
                s-=a[static_cast<size_t>(i)*h+k]*b[static_cast<size_t>(k)*out+o];
            b[static_cast<size_t>(i)*out+o]=s/a[static_cast<size_t>(i)*h+i];
        }
    for (int i=h-1; i>=0; --i)
        for (int o=0; o<out; ++o) {
            double s=b[static_cast<size_t>(i)*out+o];
            for (int k=i+1; k<h; ++k)
                s-=a[static_cast<size_t>(k)*h+i]*b[static_cast<size_t>(k)*out+o];
            b[static_cast<size_t>(i)*out+o]=s/a[static_cast<size_t>(i)*h+i];
        }
    for (double v:b) if (!std::isfinite(v)) return false;
    return true;
}
}

int train_rbf(int in_n, int hid_n, int out_n, int samples_n,
              double *centers, double *variances, double *weights,
              double *input, double *output, RbfWidthMode mode) {
    if (in_n<=0 || hid_n<=0 || out_n<=0 || samples_n<=0 ||
        !centers || !variances || !weights || !input || !output) return 1;
    try {
        std::vector<double> widths;
        if (!widths_for_mode(in_n,hid_n,variances,mode,widths)) return 1;
        const size_t h=static_cast<size_t>(hid_n), o=static_cast<size_t>(out_n);
        if (h>std::vector<double>().max_size()/h ||
            h>std::vector<double>().max_size()/o) return 1;
        std::vector<double> gram(h*h,0.0), rhs(h*o,0.0), phi(h);
        for (int s=0; s<samples_n; ++s) {
            if (!features(in_n,hid_n,centers,input+static_cast<size_t>(s)*in_n,widths,phi)) return 1;
            for (int k=0; k<out_n; ++k)
                if (!std::isfinite(output[static_cast<size_t>(s)*out_n+k])) return 1;
            for (int i=0; i<hid_n; ++i) {
                for (int j=0; j<=i; ++j)
                    gram[static_cast<size_t>(i)*h+j] += phi[i]*phi[j];
                for (int k=0; k<out_n; ++k)
                    rhs[static_cast<size_t>(i)*o+k] += phi[i]*output[static_cast<size_t>(s)*out_n+k];
            }
        }
        for (int i=0; i<hid_n; ++i)
            for (int j=0; j<i; ++j)
                gram[static_cast<size_t>(j)*h+i]=gram[static_cast<size_t>(i)*h+j];
        double trace=0.0;
        for (int i=0; i<hid_n; ++i) trace+=gram[static_cast<size_t>(i)*h+i];
        if (!std::isfinite(trace)) return 1;
        for (double v : gram) if (!std::isfinite(v)) return 1;
        for (double v : rhs) if (!std::isfinite(v)) return 1;
        const double scale=std::max(1.0,trace/static_cast<double>(hid_n));
        for (double relative_lambda : {1e-10,1e-8,1e-6,1e-4,1e-2}) {
            std::vector<double> a=gram, b=rhs;
            for (int i=0; i<hid_n; ++i) a[static_cast<size_t>(i)*h+i]+=relative_lambda*scale;
            if (cholesky_solve(a,b,hid_n,out_n)) {
                std::copy(b.begin(),b.end(),weights);
                return 0;
            }
        }
        return 1;
    } catch (const std::bad_alloc &) { return 1; }
      catch (const std::length_error &) { return 1; }
}

int create_rbf(int in_n, int hid_n, int out_n,
               double *centers, double *variances, double *weights,
               double *input, double *output, int &expCount, int &violCount,
               RbfWidthMode mode) {
    if (in_n<=0 || hid_n<=0 || out_n<=0 || !centers || !variances ||
        !weights || !input || !output) return 1;
    try {
        std::vector<double> widths;
        if (!widths_for_mode(in_n,hid_n,variances,mode,widths)) return 1;
        std::vector<double> phi(static_cast<size_t>(hid_n));
        if (!features(in_n,hid_n,centers,input,widths,phi)) return 1;
        for (int j=0; j<hid_n; ++j) {
            ++expCount;
            // Preserve the original diagnostic: squared Euclidean distance > 16.
            if (phi[j]>0.0 && -2.0*widths[j]*std::log(phi[j])>16.0) ++violCount;
            else if (phi[j]==0.0) ++violCount;
        }
        for (int k=0; k<out_n; ++k) {
            double sum=0.0;
            for (int j=0; j<hid_n; ++j)
                sum+=phi[j]*weights[static_cast<size_t>(j)*out_n+k];
            if (!std::isfinite(sum)) return 1;
            output[k]=sum;
        }
        return 0;
    } catch (const std::bad_alloc &) { return 1; }
      catch (const std::length_error &) { return 1; }
}

// Backward-compatible entry points: retain original global-width behavior.
int train_rbf(int in_n, int hid_n, int out_n, int samples_n,
              double *centers, double *variances, double *weights,
              double *input, double *output) {
    return train_rbf(in_n,hid_n,out_n,samples_n,centers,variances,weights,
                     input,output,RbfWidthMode::Global);
}

int create_rbf(int in_n, int hid_n, int out_n,
               double *centers, double *variances, double *weights,
               double *input, double *output, int &expCount, int &violCount) {
    return create_rbf(in_n,hid_n,out_n,centers,variances,weights,
                      input,output,expCount,violCount,RbfWidthMode::Global);
}
