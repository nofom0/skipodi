// MPI+CUDA. Один MPI-процесс обслуживает один GPU.
#include <mpi.h>
#include <cuda_runtime.h>
#include <climits>
#include <cstring>
#include <vector>
#include "domain.h"
#include "problem.h"
#include "profile.h"

constexpr int block_size = 256;
constexpr int max_blocks = 1024;
constexpr int warp_size = 32;

struct Grid {
    int M, N, i0, j0, nx, ny;
    double ih1, ih2;

    __device__ int node(unsigned k) const {
        return (k / ny + 1) * (ny + 2) + k % ny + 1;
    }
};

struct Sums {
    double first, second;
};

static void fail(const char *message) {
    int rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    std::fprintf(stderr, "rank=%d: %s\n", rank, message);
    MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
    std::abort();
}

static void check(cudaError_t status) {
    if (status != cudaSuccess) fail(cudaGetErrorString(status));
}

// Частичные суммы групп нитей записываются в глобальную память.
template <bool maximum = false>
__device__ void write_warp(Sums sum, Sums *output) {
    for (int offset = warp_size / 2; offset > 0; offset /= 2) {
        sum.first += __shfl_down_sync(0xffffffffu, sum.first, offset);
        const double other = __shfl_down_sync(0xffffffffu, sum.second, offset);
        sum.second = maximum ? fmax(sum.second, other) : sum.second + other;
    }
    if (threadIdx.x % warp_size == 0)
        output[(blockIdx.x * blockDim.x + threadIdx.x) / warp_size] = sum;
}

template <bool maximum>
__global__ void sum_warps(const Sums *partial, int count, Sums *total) {
    Sums sum = {0, 0};
    for (int k = threadIdx.x; k < count; k += warp_size) {
        sum.first += partial[k].first;
        sum.second = maximum ? fmax(sum.second, partial[k].second) : sum.second + partial[k].second;
    }
    write_warp<maximum>(sum, total);
}

static void end_kernel(Profile &profile, Profile::Phase phase, double start) {
    check(cudaGetLastError());
    if (profile.enabled) check(cudaDeviceSynchronize());
    profile.add(phase, start);
}

template <bool maximum = false>
static Sums read_sums(Sums *partial, int count, Profile &profile) {
    double start = profile.start();
    sum_warps<maximum><<<1, warp_size>>>(partial, count, partial + count);
    end_kernel(profile, Profile::reduce, start);
    Sums sums;
    start = profile.start();
    check(cudaMemcpy(&sums, partial + count, sizeof(sums), cudaMemcpyDeviceToHost));
    profile.add(Profile::d2h, start);
    return sums;
}

__global__ void initialize(Grid grid, double *diag, double *r, double *p, Sums *partial) {
    Sums sum = {0, 0};
    const unsigned count = static_cast<unsigned>(grid.nx) * grid.ny;
    for (unsigned k = blockIdx.x * blockDim.x + threadIdx.x; k < count; k += gridDim.x * blockDim.x) {
        const int c = grid.node(k);
        node_coefs(grid.M, grid.N, grid.i0 + k / grid.ny, grid.j0 + k % grid.ny, diag[c], r[c]);
        p[c] = r[c] / diag[c];
        sum.first += p[c] * r[c];
    }
    write_warp(sum, partial);
}

__global__ void apply_operator(Grid grid, const double *diag, const double *p, double *Ap, Sums *partial) {
    Sums sum = {0, 0};
    const int stride = grid.ny + 2;
    const unsigned count = static_cast<unsigned>(grid.nx) * grid.ny;
    for (unsigned k = blockIdx.x * blockDim.x + threadIdx.x; k < count; k += gridDim.x * blockDim.x) {
        const int c = grid.node(k);
        Ap[c] = diag[c] * p[c] - (p[c + stride] + p[c - stride]) * grid.ih1
                               - (p[c + 1] + p[c - 1]) * grid.ih2;
        sum.first += Ap[c] * p[c];
        sum.second += p[c] * p[c];
    }
    write_warp(sum, partial);
}

__global__ void update_solution(Grid grid, const double *diag, const double *p, const double *Ap,
                                double alpha, double *w, double *r, double *z, Sums *partial) {
    Sums sum = {0, 0};
    const unsigned count = static_cast<unsigned>(grid.nx) * grid.ny;
    for (unsigned k = blockIdx.x * blockDim.x + threadIdx.x; k < count; k += gridDim.x * blockDim.x) {
        const int c = grid.node(k);
        w[c] += alpha * p[c];
        r[c] -= alpha * Ap[c];
        z[c] = r[c] / diag[c];
        sum.first += z[c] * r[c];
    }
    write_warp(sum, partial);
}

__global__ void update_direction(Grid grid, const double *z, double beta, double *p) {
    const unsigned count = static_cast<unsigned>(grid.nx) * grid.ny;
    for (unsigned k = blockIdx.x * blockDim.x + threadIdx.x; k < count; k += gridDim.x * blockDim.x) {
        const int c = grid.node(k);
        p[c] = z[c] + beta * p[c];
    }
}

__global__ void solution_norms(Grid grid, const double *w, Sums *partial) {
    Sums sum = {0, 0};
    const unsigned count = static_cast<unsigned>(grid.nx) * grid.ny;
    for (unsigned k = blockIdx.x * blockDim.x + threadIdx.x; k < count; k += gridDim.x * blockDim.x) {
        const double value = w[grid.node(k)];
        sum.first += value * value;
        sum.second = fmax(sum.second, fabs(value));
    }
    write_warp<true>(sum, partial);
}

// Порядок граней в буфере: строки x-, x+, столбцы y-, y+.
template <bool unpack>
__global__ void halo_copy(int nx, int ny, double *p, double *edges) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= 2 * (nx + ny)) return;
    const int stride = ny + 2;
    int cell;
    if (k < 2 * ny) {
        const int i = k < ny ? (unpack ? 0 : 1) : (unpack ? nx + 1 : nx);
        cell = i * stride + k % ny + 1;
    } else {
        const int col_offset = k - 2 * ny;
        const int j = col_offset < nx ? (unpack ? 0 : 1) : (unpack ? ny + 1 : ny);
        cell = (col_offset % nx + 1) * stride + j;
    }
    if (unpack) p[cell] = edges[k];
    else edges[k] = p[cell];
}

static void exchange(Grid grid, double *p, const int *neighbor, double *device_edges,
                     double *send_edges, double *recv_edges, MPI_Comm cart, Profile &profile) {
    const int count = 2 * (grid.nx + grid.ny);
    const int blocks = (count + block_size - 1) / block_size;
    const size_t bytes = count * sizeof(double);

    double start = profile.start();
    halo_copy<false><<<blocks, block_size>>>(grid.nx, grid.ny, p, device_edges);
    end_kernel(profile, Profile::pack, start);
    start = profile.start();
    check(cudaMemcpy(send_edges, device_edges, bytes, cudaMemcpyDeviceToHost));
    profile.add(Profile::d2h, start);

    const int lengths[] = {grid.ny, grid.ny, grid.nx, grid.nx};
    const int offsets[] = {0, grid.ny, 2 * grid.ny, 2 * grid.ny + grid.nx};
    start = profile.start();
    for (int dir = 0; dir < 4; ++dir) {
        MPI_Sendrecv(send_edges + offsets[dir], lengths[dir], MPI_DOUBLE, neighbor[dir], dir,
                     recv_edges + offsets[dir ^ 1], lengths[dir], MPI_DOUBLE, neighbor[dir ^ 1], dir,
                     cart, MPI_STATUS_IGNORE);
    }
    profile.add(Profile::halo, start);

    start = profile.start();
    check(cudaMemcpy(device_edges, recv_edges, bytes, cudaMemcpyHostToDevice));
    profile.add(Profile::h2d, start);
    start = profile.start();
    halo_copy<true><<<blocks, block_size>>>(grid.nx, grid.ny, p, device_edges);
    end_kernel(profile, Profile::pack, start);
}

static void select_device(MPI_Comm cart, char (&bus)[32]) {
    MPI_Comm local;
    MPI_Comm_split_type(cart, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &local);
    int local_rank, local_size, visible;
    MPI_Comm_rank(local, &local_rank);
    MPI_Comm_size(local, &local_size);
    check(cudaGetDeviceCount(&visible));
    const int device = visible == 1 ? 0 : local_rank;
    if (device >= visible) fail("not enough visible GPUs for this MPI job");
    check(cudaSetDevice(device));
    check(cudaDeviceGetPCIBusId(bus, sizeof(bus), device));
    std::vector<char> addresses(local_size * sizeof(bus));
    MPI_Allgather(bus, sizeof(bus), MPI_CHAR, addresses.data(), sizeof(bus), MPI_CHAR, local);
    for (int i = 0; i < local_size; ++i)
        if (i != local_rank && std::strcmp(bus, &addresses[i * sizeof(bus)]) == 0)
            fail("two local MPI ranks are using the same GPU");
    MPI_Comm_free(&local);
}

static void all_sum(double *values, int count, MPI_Comm cart, Profile &profile) {
    const double start = profile.start();
    MPI_Allreduce(MPI_IN_PLACE, values, count, MPI_DOUBLE, MPI_SUM, cart);
    profile.add(Profile::collective, start);
}

int main(int argc, char **argv) {
    const double program_start = Profile::now();
    Profile profile;
    MPI_Init(&argc, &argv);
    int rank, processes;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &processes);
    if (argc < 3 || argc > 4) fail("usage: poisson_cuda M N [delta]");
    char *end_m, *end_n, *end_delta = nullptr;
    const long m = std::strtol(argv[1], &end_m, 10), n = std::strtol(argv[2], &end_n, 10);
    const double delta = argc == 4 ? std::strtod(argv[3], &end_delta) : 1e-8;
    if (m < 2 || n < 2 || m > INT_MAX - 2 || n > INT_MAX - 2 || *end_m || *end_n ||
        static_cast<size_t>(m + 1) * (n + 1) > INT_MAX || !(delta > 0) ||
        !std::isfinite(delta) || (end_delta && *end_delta))
        fail("invalid grid dimensions or delta");
    const int M = static_cast<int>(m), N = static_cast<int>(n);
    const int maxit = iteration_limit((M - 1) * (N - 1));
    if (!maxit) fail("invalid iteration limit");
    const double h1 = (B1 - A1) / M, h2 = (B2 - A2) / N, hh = h1 * h2;

    int dims[2] = {0, 0}, coords[2], periods[2] = {0, 0}, neighbor[4];
    choose_grid(processes, M - 1, N - 1, dims[0], dims[1]);
    if (!dims[0]) fail("grid cannot be split among the requested number of MPI processes");
    MPI_Comm cart;
    MPI_Cart_create(MPI_COMM_WORLD, 2, dims, periods, 0, &cart);
    MPI_Cart_coords(cart, rank, 2, coords);
    MPI_Cart_shift(cart, 0, 1, &neighbor[0], &neighbor[1]);
    MPI_Cart_shift(cart, 1, 1, &neighbor[2], &neighbor[3]);
    Grid grid = {M, N, 0, 0, 0, 0, 1 / (h1 * h1), 1 / (h2 * h2)};
    split(M - 1, dims[0], coords[0], grid.i0, grid.nx);
    split(N - 1, dims[1], coords[1], grid.j0, grid.ny);
    ++grid.i0;
    ++grid.j0;

    char bus[32] = {};
    select_device(cart, bus);
    const int local_nodes = grid.nx * grid.ny;
    const int blocks = std::min(max_blocks, (local_nodes - 1) / block_size + 1);
    const int partial_count = blocks * block_size / warp_size;
    const size_t size = static_cast<size_t>(grid.nx + 2) * (grid.ny + 2);
    const size_t bytes = size * sizeof(double);
    const size_t edge_count = processes > 1 ? 2 * (grid.nx + grid.ny) : 0;
    const size_t edge_bytes = edge_count * sizeof(double);
    const size_t partial_bytes = (partial_count + 1) * sizeof(Sums);
    size_t memory_free, memory_total;
    check(cudaMemGetInfo(&memory_free, &memory_total));
    if (6 * bytes + edge_bytes + partial_bytes > memory_free) fail("grid does not fit in GPU memory");
    if (profile.enabled)
        std::printf("device_rank=%d pci=%s gpu_bytes=%llu gpu_total=%llu gpu_free=%llu\n", rank, bus,
                    static_cast<unsigned long long>(6 * bytes + edge_bytes + partial_bytes),
                    static_cast<unsigned long long>(memory_total), static_cast<unsigned long long>(memory_free));
    double *buffer, *device_edges = nullptr, *send_edges = nullptr, *recv_edges = nullptr;
    Sums *partial;
    check(cudaMalloc(&buffer, 6 * bytes));
    check(cudaMalloc(&partial, partial_bytes));
    if (edge_count) {
        check(cudaMalloc(&device_edges, edge_bytes));
        check(cudaMallocHost(&send_edges, edge_bytes));
        check(cudaMallocHost(&recv_edges, edge_bytes));
        std::fill_n(recv_edges, edge_count, 0.0);
    }
    double *diag = buffer, *w = diag + size, *r = w + size, *z = r + size, *p = z + size, *Ap = p + size;
    MPI_Barrier(cart);
    profile.add(Profile::setup, program_start);
    const double t0 = MPI_Wtime();
    double start = profile.start();
    check(cudaMemset(w, 0, bytes));
    check(cudaMemset(p, 0, bytes));
    initialize<<<blocks, block_size>>>(grid, diag, r, p, partial);
    end_kernel(profile, Profile::init, start);
    double zr = read_sums(partial, partial_count, profile).first;
    all_sum(&zr, 1, cart, profile);
    zr *= hh;

    int iters = 0;
    while (iters < maxit && zr != 0) {
        if (edge_count) exchange(grid, p, neighbor, device_edges, send_edges, recv_edges, cart, profile);
        start = profile.start();
        apply_operator<<<blocks, block_size>>>(grid, diag, p, Ap, partial);
        end_kernel(profile, Profile::apply, start);
        const Sums local = read_sums(partial, partial_count, profile);
        double products[2] = {local.first, local.second};
        all_sum(products, 2, cart, profile);
        const double alpha = zr / (products[0] * hh);
        if (!std::isfinite(alpha)) fail("PCG produced a nonfinite step");

        start = profile.start();
        update_solution<<<blocks, block_size>>>(grid, diag, p, Ap, alpha, w, r, z, partial);
        end_kernel(profile, Profile::update, start);
        double zr_new = read_sums(partial, partial_count, profile).first;
        all_sum(&zr_new, 1, cart, profile);
        zr_new *= hh;
        if (++iters == maxit || zr_new == 0 || std::fabs(alpha) * std::sqrt(products[1] * hh) < delta) break;

        start = profile.start();
        update_direction<<<blocks, block_size>>>(grid, z, zr_new / zr, p);
        end_kernel(profile, Profile::direction, start);
        zr = zr_new;
    }
    const double elapsed = MPI_Wtime() - t0;
    double time, normE, normC;
    MPI_Reduce(&elapsed, &time, 1, MPI_DOUBLE, MPI_MAX, 0, cart);
    start = profile.start();
    solution_norms<<<blocks, block_size>>>(grid, w, partial);
    end_kernel(profile, Profile::norms, start);
    Sums norms = read_sums<true>(partial, partial_count, profile);
    start = profile.start();
    MPI_Reduce(&norms.first, &normE, 1, MPI_DOUBLE, MPI_SUM, 0, cart);
    MPI_Reduce(&norms.second, &normC, 1, MPI_DOUBLE, MPI_MAX, 0, cart);
    profile.add(Profile::collective, start);

    start = profile.start();
    check(cudaFree(buffer));
    check(cudaFree(partial));
    if (edge_count) {
        check(cudaFree(device_edges));
        check(cudaFreeHost(send_edges));
        check(cudaFreeHost(recv_edges));
    }
    profile.add(Profile::cleanup, start);
    Profile maximum = profile;
    if (profile.enabled)
        MPI_Reduce(profile.times, maximum.times, Profile::count, MPI_DOUBLE, MPI_MAX, 0, cart);
    MPI_Comm_free(&cart);
    start = profile.start();
    MPI_Finalize();
    if (rank == 0) {
        std::printf("procs=%d (%dx%d) gpus=%d M=%d N=%d iters=%d time=%.4f normE=%.10f normC=%.10f\n",
                    processes, dims[0], dims[1], processes, M, N, iters, time, std::sqrt(normE * hh), normC);
        maximum.print("mpi_cuda", M, N, processes, 1, processes, maxit, Profile::now() - program_start,
                      profile.enabled ? Profile::now() - start : 0);
    }
    return 0;
}
