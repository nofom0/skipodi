"""Эталон на numpy/scipy для проверки C++-кода (вариант 8, область-сапожок).

Строит ту же разностную схему, что и poisson.cpp, решает её прямым методом
и тем же методом сопряжённых градиентов, печатает число итераций и нормы.

    python reference.py M N [delta]      задача варианта: f = 1, phi = sin(x+y)
    python reference.py M N mms          проверка схемы: f = 2 sin(x+y),
                                         точное решение u = sin(x+y)
"""
import sys
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

A1, B1, A2, B2 = -1.0, 1.0, -1.0, 1.0


def scheme(M, N, f, phi):
    h1, h2 = (B1 - A1) / M, (B2 - A2) / N
    eps = max(h1, h2) ** 2
    x = A1 + h1 * np.arange(M + 1)
    y = A2 + h2 * np.arange(N + 1)
    X, Y = np.meshgrid(x, y, indexing="ij")
    # длины пересечения ячейки P_ij с фиктивным квадрантом [0,1]^2 по осям
    lx = np.clip(np.minimum(x + h1 / 2, 1) - np.maximum(x - h1 / 2, 0), 0, None)
    ly = np.clip(np.minimum(y + h2 / 2, 1) - np.maximum(y - h2 / 2, 0), 0, None)
    fict = np.outer(lx, ly) / (h1 * h2)  # (h1 h2 - S_ij) / (h1 h2)
    Q = fict / eps**2
    F = (1 - fict) * f(X, Y)
    v0 = phi(X, Y)
    diag = 2 / h1**2 + 2 / h2**2 + Q
    B = F + Q * v0
    # значения на границе прямоугольника переносятся в правую часть
    B[1, :] += v0[0, :] / h1**2
    B[-2, :] += v0[-1, :] / h1**2
    B[:, 1] += v0[:, 0] / h2**2
    B[:, -2] += v0[:, -1] / h2**2
    B[0, :] = B[-1, :] = B[:, 0] = B[:, -1] = 0
    return X, Y, h1, h2, Q, diag, B


def apply_A(p, diag, h1, h2):
    Ap = np.zeros_like(p)
    Ap[1:-1, 1:-1] = (diag[1:-1, 1:-1] * p[1:-1, 1:-1]
                      - (p[2:, 1:-1] + p[:-2, 1:-1]) / h1**2
                      - (p[1:-1, 2:] + p[1:-1, :-2]) / h2**2)
    return Ap


def pcg(diag, B, h1, h2, delta):
    dot = lambda u, v: h1 * h2 * np.sum(u[1:-1, 1:-1] * v[1:-1, 1:-1])
    maxit = (B.shape[0] - 2) * (B.shape[1] - 2)
    w = np.zeros_like(B)
    r = B.copy()
    z = r / diag
    p = z.copy()
    zr = dot(z, r)
    for k in range(1, maxit + 1):
        Ap = apply_A(p, diag, h1, h2)
        alpha = zr / dot(Ap, p)
        w += alpha * p
        if abs(alpha) * np.sqrt(dot(p, p)) < delta:
            break
        r -= alpha * Ap
        z = r / diag
        zr_new = dot(z, r)
        p = z + (zr_new / zr) * p
        zr = zr_new
    return w, k


def direct(Q, B, h1, h2):
    n1, n2 = B.shape[0] - 2, B.shape[1] - 2
    lap = lambda n, h: sp.diags([-1.0, 2.0, -1.0], [-1, 0, 1], shape=(n, n)) / h**2
    A = (sp.kron(lap(n1, h1), sp.identity(n2)) + sp.kron(sp.identity(n1), lap(n2, h2))
         + sp.diags(Q[1:-1, 1:-1].ravel()))
    w = np.zeros_like(B)
    w[1:-1, 1:-1] = spla.spsolve(A.tocsc(), B[1:-1, 1:-1].ravel()).reshape(n1, n2)
    return w


def main():
    M, N = int(sys.argv[1]), int(sys.argv[2])
    phi = lambda x, y: np.sin(x + y)
    if len(sys.argv) > 3 and sys.argv[3] == "mms":
        X, Y, h1, h2, Q, diag, B = scheme(M, N, lambda x, y: 2 * np.sin(x + y), phi)
        w = direct(Q, B, h1, h2)
        inD = ~((X > 0) & (Y > 0))
        inD[0, :] = inD[-1, :] = inD[:, 0] = inD[:, -1] = False
        err = np.abs(w - phi(X, Y))[inD].max()
        print(f"M={M} N={N}  max|w - u| в D = {err:.3e}")
        return
    delta = float(sys.argv[3]) if len(sys.argv) > 3 else 1e-6
    X, Y, h1, h2, Q, diag, B = scheme(M, N, lambda x, y: np.ones_like(x), phi)
    w, it = pcg(diag, B, h1, h2, delta)
    wd = direct(Q, B, h1, h2)
    normE = np.sqrt(h1 * h2 * np.sum(w**2))
    print(f"M={M} N={N} delta={delta:g}  итераций={it}  ||w||_E={normE:.10f}  "
          f"||w||_C={np.abs(w).max():.10f}  max|w_cg - w_direct|={np.abs(w - wd).max():.3e}")


if __name__ == "__main__":
    main()
