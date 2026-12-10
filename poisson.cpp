// Последовательная версия; с -fopenmp — OpenMP-версия.
// Задача Дирихле для уравнения Пуассона (problem.h) методом фиктивных областей,
// СЛАУ решается методом сопряжённых градиентов с диагональным предобуславливанием.
//
//   ./poisson M N [delta] [solution.txt]
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif
#include "problem.h"
#include "profile.h"

static double wtime() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

int main(int argc, char **argv) {
    const double program_start = wtime();
    Profile profile;
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s M N [delta] [solution.txt]\n", argv[0]);
        return 1;
    }
    const int M = std::atoi(argv[1]), N = std::atoi(argv[2]);
    const double delta = argc > 3 ? std::atof(argv[3]) : 1e-8;
    const int maxit = iteration_limit((M - 1) * (N - 1));
    if (!maxit) return 1;
    const double h1 = (B1 - A1) / M, h2 = (B2 - A2) / N, hh = h1 * h2;
    const double ih1 = 1 / (h1 * h1), ih2 = 1 / (h2 * h2);
    // сеточные функции хранятся вместе с узлами на Г (там нули), узел (i, j) -> i * S + j
    const int S = N + 1;
    const size_t size = (size_t)(M + 1) * S;
    std::vector<double> diag(size), B(size), w(size), r(size), z(size), p(size), Ap(size);
    profile.add(Profile::setup, program_start);

    const double t0 = wtime();
#pragma omp parallel for
    for (int i = 1; i < M; i++)
        for (int j = 1; j < N; j++)
            node_coefs(M, N, i, j, diag[(size_t)i * S + j], B[(size_t)i * S + j]);

    // w(0) = 0, r(0) = B, p(1) = z(0) = r(0) / D
    double zr = 0;
#pragma omp parallel for reduction(+ : zr)
    for (int i = 1; i < M; i++)
        for (int j = 1; j < N; j++) {
            const size_t c = (size_t)i * S + j;
            r[c] = B[c];
            z[c] = p[c] = r[c] / diag[c];
            zr += z[c] * r[c];
        }
    zr *= hh;
    profile.add(Profile::init, t0);

    // число итераций не превосходит числа неизвестных
    int k = 0;
    while (k < maxit) {
        k++;
        double start = profile.start();
        double App = 0, pp = 0;
#pragma omp parallel for reduction(+ : App, pp)
        for (int i = 1; i < M; i++)
            for (int j = 1; j < N; j++) {
                const size_t c = (size_t)i * S + j;
                Ap[c] = diag[c] * p[c] - (p[c + S] + p[c - S]) * ih1 - (p[c + 1] + p[c - 1]) * ih2;
                App += Ap[c] * p[c];
                pp += p[c] * p[c];
            }
        const double alpha = zr / (App * hh);
        profile.add(Profile::apply, start);

        start = profile.start();
        double zr_new = 0;
#pragma omp parallel for reduction(+ : zr_new)
        for (int i = 1; i < M; i++)
            for (int j = 1; j < N; j++) {
                const size_t c = (size_t)i * S + j;
                w[c] += alpha * p[c];
                r[c] -= alpha * Ap[c];
                z[c] = r[c] / diag[c];
                zr_new += z[c] * r[c];
            }
        zr_new *= hh;
        profile.add(Profile::update, start);
        // ||w(k) - w(k-1)||_E = |alpha| ||p(k)||_E
        if (k == maxit || std::fabs(alpha) * std::sqrt(pp * hh) < delta) break;

        start = profile.start();
        const double beta = zr_new / zr;
        zr = zr_new;
#pragma omp parallel for
        for (int i = 1; i < M; i++)
            for (int j = 1; j < N; j++) {
                const size_t c = (size_t)i * S + j;
                p[c] = z[c] + beta * p[c];
            }
        profile.add(Profile::direction, start);
    }
    const double t = wtime() - t0;

    const double norm_start = profile.start();
    double normE = 0, normC = 0;
    for (int i = 1; i < M; i++)
        for (int j = 1; j < N; j++) {
            const double v = w[(size_t)i * S + j];
            normE += v * v;
            normC = std::max(normC, std::fabs(v));
        }
    normE = std::sqrt(normE * hh);
    profile.add(Profile::norms, norm_start);

    int threads = 1;
    const char *version = "seq";
#ifdef _OPENMP
    threads = omp_get_max_threads();
    version = "omp";
#endif
    std::printf("threads=%d M=%d N=%d iters=%d time=%.4f normE=%.10f normC=%.10f\n",
                threads, M, N, k, t, normE, normC);

    // решение во всех узлах сетки, вместе с границей: "M N", затем u(x_i, y_j) по строкам i
    if (argc > 4) {
        FILE *out = std::fopen(argv[4], "w");
        std::fprintf(out, "%d %d\n", M, N);
        for (int i = 0; i <= M; i++)
            for (int j = 0; j <= N; j++) {
                const bool edge = i == 0 || i == M || j == 0 || j == N;
                std::fprintf(out, "%.10g\n", edge ? phi(A1 + i * h1, A2 + j * h2) : w[(size_t)i * S + j]);
            }
        std::fclose(out);
    }
    if (profile.enabled) {
        const double start = profile.start();
        for (auto *array : {&diag, &B, &w, &r, &z, &p, &Ap}) std::vector<double>().swap(*array);
        profile.add(Profile::cleanup, start);
        profile.print(version, M, N, 1, threads, 0, maxit, wtime() - program_start);
    }
    return 0;
}
