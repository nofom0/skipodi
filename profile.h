#ifndef POISSON_PROFILE_H
#define POISSON_PROFILE_H

#include <chrono>
#include <cstdio>
#include <cstdlib>

struct Profile {
    enum Phase { setup, init, apply, update, direction, pack, reduce, d2h, h2d, halo, collective, norms, cleanup, count };

    const bool enabled = std::getenv("POISSON_PROFILE") != nullptr;
    double times[count] = {};

    static double now() {
        return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
    }

    double start() const { return enabled ? now() : 0; }

    void add(Phase phase, double begin) {
        if (enabled) times[phase] += now() - begin;
    }

    void print(const char *version, int M, int N, int processes, int threads, int gpus, int limit,
               double total, double finalize = 0) const {
        if (!enabled) return;
        const char *names[] = {"setup", "init", "apply", "update", "direction", "pack", "reduce", "d2h",
                              "h2d", "halo", "collective", "norms", "cleanup"};
        std::printf("profile=%s M=%d N=%d procs=%d threads=%d gpus=%d limit=%d total=%.9f",
                    version, M, N, processes, threads, gpus, limit, total);
        for (int i = 0; i < count; ++i) std::printf(" %s=%.9f", names[i], times[i]);
        std::printf(" mpi_finalize=%.9f\n", finalize);
    }
};

inline int iteration_limit(int unknowns) {
    const char *value = std::getenv("POISSON_MAX_ITERS");
    if (!value) return unknowns;
    char *end;
    const long limit = std::strtol(value, &end, 10);
    if (*end != '\0' || limit < 1 || limit > unknowns) {
        std::fprintf(stderr, "POISSON_MAX_ITERS must be in [1, %d]\n", unknowns);
        return 0;
    }
    return static_cast<int>(limit);
}

#endif
