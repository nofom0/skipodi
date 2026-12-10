# poisson_seq — последовательная, poisson_omp — OpenMP,
# poisson_mpi — MPI, poisson_hyb — MPI+OpenMP, poisson_cuda — CUDA.
CXX      = g++
MPICXX   = mpicxx
CXXFLAGS = -O3 -std=c++11
OMPFLAGS = -fopenmp
NVCC     = nvcc
ARCH     = sm_60
HOST_COMP = mpicc
CUDAFLAGS = -O3 -std=c++11 --fmad=false

.PHONY: all cpu clean

all: cpu

cpu: poisson_seq poisson_omp poisson_mpi poisson_hyb

poisson_seq: poisson.cpp problem.h profile.h
	$(CXX) $(CXXFLAGS) -o $@ poisson.cpp

poisson_omp: poisson.cpp problem.h profile.h
	$(CXX) $(CXXFLAGS) $(OMPFLAGS) -o $@ poisson.cpp

poisson_mpi: poisson_mpi.cpp problem.h profile.h domain.h
	$(MPICXX) $(CXXFLAGS) -o $@ poisson_mpi.cpp

poisson_hyb: poisson_mpi.cpp problem.h profile.h domain.h
	$(MPICXX) $(CXXFLAGS) $(OMPFLAGS) -o $@ poisson_mpi.cpp

poisson_cuda: poisson_cuda.cu problem.h profile.h domain.h
	$(NVCC) $(CUDAFLAGS) -arch=$(ARCH) -ccbin=$(HOST_COMP) -DOMPI_SKIP_MPICXX -o $@ poisson_cuda.cu -lstdc++ -lm

clean:
	rm -f poisson_seq poisson_omp poisson_mpi poisson_hyb poisson_cuda
