#!/bin/bash
#BSUB -J cuda-checks
#BSUB -n 2
#BSUB -R "span[hosts=1]"
#BSUB -W 00:05
#BSUB -o cuda-checks.%J.out
#BSUB -e cuda-checks.%J.err

source /polusfs/setenv/setup.SMPI || exit 1
set -e
export LC_ALL=C
unset POISSON_MAX_ITERS POISSON_PROFILE

compare_results() {
    awk -v seq="$1" -v gpu="$2" '
        function value(line, key,   fields, prefix, count, i) {
            prefix = key "="
            count = split(line, fields, " ")
            for (i = 1; i <= count; i++)
                if (index(fields[i], prefix) == 1)
                    return substr(fields[i], length(prefix) + 1)
            return ""
        }
        function close_norm(key,   a, b, error) {
            a = value(seq, key)
            b = value(gpu, key)
            if (a !~ /^[0-9]+\.[0-9]+$/ || b !~ /^[0-9]+\.[0-9]+$/) return 0
            error = a - b
            return -5e-9 <= error && error <= 5e-9
        }
        BEGIN {
            iters = value(seq, "iters")
            if (iters !~ /^[0-9]+$/ || iters != value(gpu, "iters") ||
                !close_norm("normE") || !close_norm("normC")) {
                print "CUDA result differs from the sequential result" > "/dev/stderr"
                exit 1
            }
        }'
}

check_grid() {
    local seq gpu ranks
    seq=$(./poisson_seq "$1" "$2")
    printf '%s\n' "$seq"
    for ranks in 1 2; do
        gpu=$(mpiexec -n "$ranks" --map-by socket:PE=1 --bind-to core ./poisson_cuda "$1" "$2")
        printf '%s\n' "$gpu"
        compare_results "$seq" "$gpu"
    done
}

check_grid 80 80
check_grid 40 60
check_grid 60 40
printf '%s\n' 'MPI+CUDA checks passed'
