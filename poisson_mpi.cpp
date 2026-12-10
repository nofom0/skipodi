// MPI-версия; с -fopenmp — гибридная MPI+OpenMP-версия.
// Та же задача и тот же метод, что в poisson.cpp; внутренние узлы сетки
// разбиваются на px * py доменов (двумерное разбиение).
//
//   mpirun -np P ./poisson_mpi M N [delta]
#include <mpi.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif
#include "problem.h"
#include "domain.h"
#include "profile.h"

int main(int argc, char **argv) {
    const double program_start = Profile::now();
    Profile profile;
    int provided, P, rank;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    MPI_Comm_size(MPI_COMM_WORLD, &P);
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s M N [delta]\n", argv[0]);
        MPI_Finalize();
        return 1;
    }
    const int M = std::atoi(argv[1]), N = std::atoi(argv[2]);
    const double delta = argc > 3 ? std::atof(argv[3]) : 1e-8;
    const int maxit = iteration_limit((M - 1) * (N - 1));
    if (!maxit) {
        MPI_Finalize();
        return 1;
    }
    const double h1 = (B1 - A1) / M, h2 = (B2 - A2) / N, hh = h1 * h2;
    const double ih1 = 1 / (h1 * h1), ih2 = 1 / (h2 * h2);

    int px = 1, py = 1;
    choose_grid(P, M - 1, N - 1, px, py);
    int dims[2] = {px, py}, periods[2] = {0, 0}, coords[2];
    MPI_Comm cart;
    MPI_Cart_create(MPI_COMM_WORLD, 2, dims, periods, 0, &cart);
    MPI_Comm_rank(cart, &rank);
    MPI_Cart_coords(cart, rank, 2, coords);
    int left, right, down, up;
    MPI_Cart_shift(cart, 0, 1, &left, &right);
    MPI_Cart_shift(cart, 1, 1, &down, &up);

    // домен: внутренние узлы i0..i0+nx-1, j0..j0+ny-1 и слой теневых узлов вокруг,
    // локальный узел (i, j), i = 0..nx+1, j = 0..ny+1 -> i * S + j
    int i0, nx, j0, ny;
    split(M - 1, px, coords[0], i0, nx);
    split(N - 1, py, coords[1], j0, ny);
    i0++;
    j0++;
    const int S = ny + 2;
    const size_t size = (size_t)(nx + 2) * S;
    // все сеточные функции — подряд в одном буфере: по отдельности каждая
    // выделялась бы с начала страницы, и на некоторых размерах доменов
    // одинаковые элементы всех массивов конкурировали бы за одни строки кэша
    std::vector<double> buf(7 * size);
    double *diag = &buf[0], *B = diag + size, *w = B + size, *r = w + size, *z = r + size, *p = z + size,
           *Ap = p + size;

    // столбец домена (j фиксировано): nx узлов с шагом S
    MPI_Datatype column;
    MPI_Type_vector(nx, 1, S, MPI_DOUBLE, &column);
    MPI_Type_commit(&column);

    MPI_Barrier(cart);
    profile.add(Profile::setup, program_start);
    const double t0 = MPI_Wtime();
    double start = profile.start();
#pragma omp parallel for
    for (int i = 1; i <= nx; i++)
        for (int j = 1; j <= ny; j++)
            node_coefs(M, N, i0 + i - 1, j0 + j - 1, diag[(size_t)i * S + j], B[(size_t)i * S + j]);

    // w(0) = 0, r(0) = B, p(1) = z(0) = r(0) / D
    double zr = 0;
#pragma omp parallel for reduction(+ : zr)
    for (int i = 1; i <= nx; i++)
        for (int j = 1; j <= ny; j++) {
            const size_t c = (size_t)i * S + j;
            r[c] = B[c];
            z[c] = p[c] = r[c] / diag[c];
            zr += z[c] * r[c];
        }
    profile.add(Profile::init, start);
    start = profile.start();
    MPI_Allreduce(MPI_IN_PLACE, &zr, 1, MPI_DOUBLE, MPI_SUM, cart);
    profile.add(Profile::collective, start);
    zr *= hh;

    // число итераций не превосходит числа неизвестных
    int k = 0;
    while (k < maxit) {
        k++;
        start = profile.start();
        // теневые узлы p от соседей; на границе Г они остаются нулями
        MPI_Sendrecv(&p[1 * S + 1], ny, MPI_DOUBLE, left, 0, &p[(nx + 1) * S + 1], ny, MPI_DOUBLE, right, 0, cart,
                     MPI_STATUS_IGNORE);
        MPI_Sendrecv(&p[nx * S + 1], ny, MPI_DOUBLE, right, 1, &p[0 * S + 1], ny, MPI_DOUBLE, left, 1, cart,
                     MPI_STATUS_IGNORE);
        MPI_Sendrecv(&p[1 * S + 1], 1, column, down, 2, &p[1 * S + ny + 1], 1, column, up, 2, cart,
                     MPI_STATUS_IGNORE);
        MPI_Sendrecv(&p[1 * S + ny], 1, column, up, 3, &p[1 * S + 0], 1, column, down, 3, cart,
                     MPI_STATUS_IGNORE);
        profile.add(Profile::halo, start);

        start = profile.start();
        double App = 0, pp = 0;
#pragma omp parallel for reduction(+ : App, pp)
        for (int i = 1; i <= nx; i++)
            for (int j = 1; j <= ny; j++) {
                const size_t c = (size_t)i * S + j;
                Ap[c] = diag[c] * p[c] - (p[c + S] + p[c - S]) * ih1 - (p[c + 1] + p[c - 1]) * ih2;
                App += Ap[c] * p[c];
                pp += p[c] * p[c];
            }
        double sums[2] = {App, pp};
        profile.add(Profile::apply, start);
        start = profile.start();
        MPI_Allreduce(MPI_IN_PLACE, sums, 2, MPI_DOUBLE, MPI_SUM, cart);
        profile.add(Profile::collective, start);
        const double alpha = zr / (sums[0] * hh);

        // сумма копится в zr_loc, адрес которой никуда не передаётся: если бы в цикле
        // копилась zr_new, отданная по адресу в MPI_Allreduce, компилятор без OpenMP
        // держал бы её в памяти, а не в регистре (MPI на 35% медленнее гибрида на 1 нити)
        double zr_loc = 0;
        start = profile.start();
#pragma omp parallel for reduction(+ : zr_loc)
        for (int i = 1; i <= nx; i++)
            for (int j = 1; j <= ny; j++) {
                const size_t c = (size_t)i * S + j;
                w[c] += alpha * p[c];
                r[c] -= alpha * Ap[c];
                z[c] = r[c] / diag[c];
                zr_loc += z[c] * r[c];
            }
        double zr_new = zr_loc;
        profile.add(Profile::update, start);
        start = profile.start();
        MPI_Allreduce(MPI_IN_PLACE, &zr_new, 1, MPI_DOUBLE, MPI_SUM, cart);
        profile.add(Profile::collective, start);
        zr_new *= hh;
        // ||w(k) - w(k-1)||_E = |alpha| ||p(k)||_E
        if (k == maxit || std::fabs(alpha) * std::sqrt(sums[1] * hh) < delta) break;

        start = profile.start();
        const double beta = zr_new / zr;
        zr = zr_new;
#pragma omp parallel for
        for (int i = 1; i <= nx; i++)
            for (int j = 1; j <= ny; j++) {
                const size_t c = (size_t)i * S + j;
                p[c] = z[c] + beta * p[c];
            }
        profile.add(Profile::direction, start);
    }
    double t = MPI_Wtime() - t0;
    MPI_Reduce(rank ? &t : MPI_IN_PLACE, &t, 1, MPI_DOUBLE, MPI_MAX, 0, cart);

    start = profile.start();
    double normE = 0, normC = 0;
    for (int i = 1; i <= nx; i++)
        for (int j = 1; j <= ny; j++) {
            const double v = w[(size_t)i * S + j];
            normE += v * v;
            normC = std::max(normC, std::fabs(v));
        }
    profile.add(Profile::norms, start);
    start = profile.start();
    MPI_Reduce(rank ? &normE : MPI_IN_PLACE, &normE, 1, MPI_DOUBLE, MPI_SUM, 0, cart);
    MPI_Reduce(rank ? &normC : MPI_IN_PLACE, &normC, 1, MPI_DOUBLE, MPI_MAX, 0, cart);
    normE = std::sqrt(normE * hh);
    profile.add(Profile::collective, start);

    int threads = 1;
    const char *version = "mpi";
#ifdef _OPENMP
    threads = omp_get_max_threads();
    version = "hyb";
#endif
    start = profile.start();
    MPI_Type_free(&column);
    if (profile.enabled) std::vector<double>().swap(buf);
    profile.add(Profile::cleanup, start);
    Profile maximum = profile;
    if (profile.enabled)
        MPI_Reduce(profile.times, maximum.times, Profile::count, MPI_DOUBLE, MPI_MAX, 0, cart);
    MPI_Comm_free(&cart);
    start = profile.start();
    MPI_Finalize();
    if (rank == 0) {
        std::printf("procs=%d (%dx%d) threads=%d M=%d N=%d iters=%d time=%.4f normE=%.10f normC=%.10f\n",
                    P, px, py, threads, M, N, k, t, normE, normC);
        maximum.print(version, M, N, P, threads, 0, maxit, Profile::now() - program_start,
                      profile.enabled ? Profile::now() - start : 0);
    }
    return 0;
}
