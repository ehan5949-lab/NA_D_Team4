import os
import numpy as np
import matplotlib.pyplot as plt


def thomas(a, b, c, d):
    a, b, c, d = [np.array(v, dtype=float, copy=True) for v in (a, b, c, d)]
    n = len(b)
    for i in range(1, n):
        w = a[i-1] / b[i-1]
        b[i] -= w * c[i-1]
        d[i] -= w * d[i-1]
    x = np.zeros(n)
    x[-1] = d[-1] / b[-1]
    for i in range(n-2, -1, -1):
        x[i] = (d[i] - c[i] * x[i+1]) / b[i]
    return x


def cholesky(A, b):
    n = len(b)
    L = np.zeros_like(A)
    for i in range(n):
        for j in range(i+1):
            s = sum(L[i, k] * L[j, k] for k in range(j))
            if i == j:
                L[i, j] = np.sqrt(A[i, i] - s)
            else:
                L[i, j] = (A[i, j] - s) / L[j, j]

    y = np.zeros(n)
    for i in range(n):
        y[i] = (b[i] - sum(L[i, k] * y[k] for k in range(i))) / L[i, i]
    x = np.zeros(n)
    for i in range(n-1, -1, -1):
        x[i] = (y[i] - sum(L[k, i] * x[k] for k in range(i+1, n))) / L[i, i]
    return x


def make_matrices(x):
    n = len(x)
    h = np.diff(x)
    Q = np.zeros((n, n-2))
    R = np.zeros((n-2, n-2))
    for j in range(n-2):
        Q[j, j] = 1 / h[j]
        Q[j+1, j] = -1 / h[j] - 1 / h[j+1]
        Q[j+2, j] = 1 / h[j+1]
        R[j, j] = (h[j] + h[j+1]) / 3
        if j < n-3:
            R[j, j+1] = h[j+1] / 6
            R[j+1, j] = h[j+1] / 6
    return Q, R


def spline_fit(x, y, lam, Q, R):
    if lam == 0:
        z = y.copy()
    else:
        u = cholesky(R + lam * (Q.T @ Q), Q.T @ y)
        z = y - lam * (Q @ u)
    M = thomas(np.diag(R, -1), np.diag(R), np.diag(R, 1), Q.T @ z)
    return z, np.r_[0, M, 0]


def spline_eval(x, z, M, t):
    k = np.clip(np.searchsorted(x, t) - 1, 0, len(x)-2)
    h = x[k+1] - x[k]
    a = (x[k+1] - t) / h
    b = (t - x[k]) / h
    return a*z[k] + b*z[k+1] + (h*h/6) * ((a**3-a)*M[k] + (b**3-b)*M[k+1])


def f(x):
    return np.sin(2*np.pi*x) + 0.3*np.cos(4*np.pi*x)


if __name__ == '__main__':
    rng = np.random.default_rng(42)
    x = np.linspace(0, 1, 31)
    y = f(x) + 0.15 * rng.normal(size=len(x))
    t = np.linspace(0, 1, 2001)
    Q, R = make_matrices(x)

    curves = {}
    for lam in [0, 1e-6, 1e-5, 1e-4, 1e-3]:
        z, M = spline_fit(x, y, lam, Q, R)
        pred = spline_eval(x, z, M, t)
        sse = np.sum((z-y)**2)
        rmse = np.sqrt(np.mean((pred-f(t))**2))
        curves[lam] = pred
        print(f'lambda={lam:.0e}, SSE={sse:.4f}, RMSE={rmse:.4f}')

    # 비교 그래프
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) if os.path.basename(os.path.dirname(os.path.abspath(__file__))) == 'scripts' else os.path.dirname(os.path.abspath(__file__))
    out = os.path.join(root, 'figures')
    os.makedirs(out, exist_ok=True)

    plt.figure(figsize=(9, 5))
    plt.scatter(x, y, s=25, label='Noisy data')
    plt.plot(t, f(t), 'k--', label='True function')
    plt.plot(t, curves[0], label='Interpolation (lambda=0)')
    plt.plot(t, curves[1e-4], label='Smoothing (lambda=1e-4)')
    plt.xlabel('x')
    plt.ylabel('y')
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out, 'd18_comparison.png'), dpi=180)
    plt.close()

    plt.figure(figsize=(9, 5))
    plt.scatter(x, y, s=20, label='Noisy data')
    plt.plot(t, f(t), 'k--', label='True function')
    for lam in [0, 1e-6, 1e-4, 1e-3]:
        plt.plot(t, curves[lam], label=f'lambda={lam:g}')
    plt.xlabel('x')
    plt.ylabel('y')
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out, 'd18_lambda_effect.png'), dpi=180)
    plt.close()
