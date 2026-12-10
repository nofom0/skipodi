#ifndef POISSON_DOMAIN_H
#define POISSON_DOMAIN_H

#include <algorithm>

// Делит n узлов на p частей, размеры которых отличаются не более чем на единицу;
// возвращает начало и размер части с номером c.
inline void split(int n, int p, int c, int &start, int &count) {
    count = n / p + (c < n % p);
    start = c * (n / p) + std::min(c, n % p);
}

// Выбирает решётку процессов px * py = P, при которой отношение числа узлов
// по x и по y в самом вытянутом домене ближе всего к единице.
inline void choose_grid(int P, int n1, int n2, int &px, int &py) {
    double best = 1e300;
    for (int a = 1; a <= P; a++) {
        if (P % a) continue;
        const int b = P / a;
        if (a > n1 || b > n2) continue;
        const double xmin = n1 / a, xmax = (n1 + a - 1) / a;
        const double ymin = n2 / b, ymax = (n2 + b - 1) / b;
        const double worst = std::max(xmax / ymin, ymax / xmin);
        if (worst < best) {
            best = worst;
            px = a;
            py = b;
        }
    }
}

#endif
