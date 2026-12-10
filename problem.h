// Постановка задачи (вариант 8, область-сапожок):
//   D = (-1,1)^2 \ [0,1]^2,  -Laplace(u) = f в D,  u = phi на границе D.
// Метод фиктивных областей: прямоугольник П = [-1,1]^2, фиктивная область —
// квадрант [0,1]^2, продолжение граничных значений v0 = phi во всём П.
#ifndef PROBLEM_H
#define PROBLEM_H

#include <algorithm>
#include <cmath>

#ifdef __CUDACC__
#define PROBLEM_HOST_DEVICE __host__ __device__
#else
#define PROBLEM_HOST_DEVICE
#endif

constexpr double A1 = -1, B1 = 1, A2 = -1, B2 = 1;

PROBLEM_HOST_DEVICE inline double f(double, double) { return 1; }
PROBLEM_HOST_DEVICE inline double phi(double x, double y) {
#ifdef __CUDA_ARCH__
    return ::sin(x + y);
#else
    return std::sin(x + y);
#endif
}

// Длина пересечения отрезка [a, b] с отрезком [0, 1].
PROBLEM_HOST_DEVICE inline double overlap01(double a, double b) {
    const double l = (b < 1 ? b : 1) - (a > 0 ? a : 0);
    return l > 0 ? l : 0;
}

// Коэффициенты уравнения (12) во внутреннем узле (i, j): диагональ оператора A
// (она же диагональ предобуславливателя D) и правая часть B, в которую
// перенесены значения v0 на границе прямоугольника.
PROBLEM_HOST_DEVICE inline void node_coefs(int M, int N, int i, int j, double &diag, double &b) {
    const double h1 = (B1 - A1) / M, h2 = (B2 - A2) / N;
    const double h = h1 < h2 ? h2 : h1, eps = h * h;
    const double x = A1 + i * h1, y = A2 + j * h2;
    // доля ячейки П_ij в фиктивной области: (h1 h2 - S_ij) / (h1 h2)
    const double fict = overlap01(x - h1 / 2, x + h1 / 2) * overlap01(y - h2 / 2, y + h2 / 2) / (h1 * h2);
    const double Q = fict / (eps * eps);
    diag = 2 / (h1 * h1) + 2 / (h2 * h2) + Q;
    // F_ij = S_ij / (h1 h2) * f(x_i, y_j): при S_ij > 0 узел лежит в замыкании D
    b = (1 - fict) * f(x, y) + Q * phi(x, y);
    if (i == 1) b += phi(A1, y) / (h1 * h1);
    if (i == M - 1) b += phi(B1, y) / (h1 * h1);
    if (j == 1) b += phi(x, A2) / (h2 * h2);
    if (j == N - 1) b += phi(x, B2) / (h2 * h2);
}

#undef PROBLEM_HOST_DEVICE

#endif
