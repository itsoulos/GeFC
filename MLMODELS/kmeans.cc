/* K-Means Clustering Algorithm */

#include "kmeans.h"
#include <vector>
#include <algorithm>
#include <cmath>
#include <limits>
using namespace std;

/* ---------------------------------------------- */
/* K-Means Clusteriing Algorithm                  */
/* Reads data from data_vectors matrix,           */
/* implements kmeans clustering and returns the   */ 
/* results to centers matrix along with the       */ 
/* variances into the variances matrix.           */ 
/* Input Parameters:                              */
/*      data_vectors : pointer to input data      */
/*                     matrix (m rows, n columns) */ 
/*      centers      : pointer to centers matrix  */
/*                     (K rows, n columns)        */
/*      variances    : pointer to the variances   */
/*                     matrix (K rows, n columns) */
/*      m            : number of data vectors     */
/*      n            : dimension of data vector   */
/*      K            : number of centers          */ 
/* ---------------------------------------------- */

// Compatibility entry point. The previous implementation depended on a
// global Output pointer and could dereference invalid cluster indices.
// Use the same bounded, label-independent implementation as Kmeans().
void myKmeans(double *data_vectors, double *centers, double *variances,
              int m, int n, int K)
{
    Kmeans(data_vectors, centers, variances, m, n, K);
}

// Memory-bounded Lloyd K-means. Keeps the existing C interface.
// No normalization and no class-based sample filtering.
void Kmeans(double *data_vectors, double *centers, double *variances,
            int m, int n, int K)
{
    if (!data_vectors || !centers || !variances || m <= 0 || n <= 0 || K <= 0)
        return;

    const size_t dimension = static_cast<size_t>(n);
    const size_t clusters = static_cast<size_t>(K);
    const size_t samples = static_cast<size_t>(m);
    if (clusters > std::vector<double>().max_size() / dimension ||
        samples > std::vector<int>().max_size()) return;

    std::vector<double> sums(clusters * dimension, 0.0);
    std::vector<int> counts(clusters, 0);
    std::vector<int> assignment(samples, -1);

    // Distinct sample indices when K <= m. If K > m, reuse indices safely.
    std::vector<int> order(samples);
    for (int i = 0; i < m; ++i) order[i] = i;
    for (int i = 0; i < std::min(m, K); ++i) {
        int j = i + static_cast<int>(drand48() * (m - i));
        if (j >= m) j = m - 1;
        std::swap(order[i], order[j]);
    }
    for (int c = 0; c < K; ++c) {
        const int sample = order[c % m];
        for (int d = 0; d < n; ++d)
            centers[static_cast<size_t>(c)*n+d] = data_vectors[static_cast<size_t>(sample)*n+d];
    }

    constexpr int max_iterations = 300;
    for (int iteration = 0; iteration < max_iterations; ++iteration) {
        std::fill(sums.begin(), sums.end(), 0.0);
        std::fill(counts.begin(), counts.end(), 0);
        bool changed = false;
        for (int i = 0; i < m; ++i) {
            const double *x = data_vectors + static_cast<size_t>(i)*n;
            int closest = 0;
            double best = std::numeric_limits<double>::infinity();
            for (int c = 0; c < K; ++c) {
                double dist2 = 0.0;
                for (int d = 0; d < n; ++d) {
                    const double delta = x[d] - centers[static_cast<size_t>(c)*n+d];
                    dist2 += delta*delta;
                }
                if (dist2 < best) { best = dist2; closest = c; }
            }
            if (assignment[i] != closest) changed = true;
            assignment[i] = closest;
            ++counts[closest];
            for (int d = 0; d < n; ++d)
                sums[static_cast<size_t>(closest)*n+d] += x[d];
        }
        double max_shift2 = 0.0;
        double center_scale2 = 1.0;
        for (int c = 0; c < K; ++c) {
            if (counts[c] == 0) continue; // Retain previous center.
            for (int d = 0; d < n; ++d) {
                const size_t idx = static_cast<size_t>(c)*n+d;
                const double next = sums[idx]/counts[c];
                const double delta = next - centers[idx];
                max_shift2 = std::max(max_shift2, delta*delta);
                center_scale2 = std::max(center_scale2, next*next);
                centers[idx] = next;
            }
        }
        if (!changed || max_shift2 <= 1e-12*center_scale2) break;
    }

    // Reassign to FINAL centers before computing variances.
    std::fill(variances, variances + clusters*dimension, 0.0);
    std::fill(counts.begin(), counts.end(), 0);
    for (int i = 0; i < m; ++i) {
        const double *x = data_vectors + static_cast<size_t>(i)*n;
        int closest = 0;
        double best = std::numeric_limits<double>::infinity();
        for (int c = 0; c < K; ++c) {
            double dist2 = 0.0;
            for (int d = 0; d < n; ++d) {
                const double delta = x[d]-centers[static_cast<size_t>(c)*n+d];
                dist2 += delta*delta;
            }
            if (dist2 < best) { best = dist2; closest = c; }
        }
        ++counts[closest];
        for (int d = 0; d < n; ++d) {
            const size_t idx = static_cast<size_t>(closest)*n+d;
            const double delta = x[d]-centers[idx];
            variances[idx] += delta*delta;
        }
    }
    for (int c = 0; c < K; ++c)
        if (counts[c] > 0)
            for (int d = 0; d < n; ++d)
                variances[static_cast<size_t>(c)*n+d] /= counts[c];
}
