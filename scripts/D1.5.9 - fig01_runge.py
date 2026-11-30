# D9: Runge phenomenon (equispaced vs Chebyshev interpolation)
import os
import sys
import importlib.util
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

np.random.seed(42)
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_DIR)
FIG_DIR = os.path.join(BASE_DIR, 'figures')
os.makedirs(FIG_DIR, exist_ok=True)

# D5 파일명이 (D5)interpolation.py이므로 파일 경로로 import
MODULE_PATH = os.path.join(BASE_DIR, 'src', '(D5)interpolation.py')
spec = importlib.util.spec_from_file_location('d5_interpolation', MODULE_PATH)
if spec is None or spec.loader is None:
    raise ImportError(f'Cannot load D5 module: {MODULE_PATH}')
d5 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(d5)


def runge(x):
    return 1.0 / (1.0 + 25.0 * x**2)


def interpolate(x_grid, degree, node_type):
    if node_type == 'equispaced':
        nodes = d5.equispaced_nodes(degree)
        weights = d5.equispaced_weights(degree)
    elif node_type == 'chebyshev':
        nodes = d5.chebyshev_nodes(degree)
        weights = d5.chebyshev_weights(degree)
    else:
        raise ValueError('Unknown node type')
    return d5.bary_eval(nodes, runge(nodes), weights, x_grid)


def main():
    x = np.linspace(-1.0, 1.0, 2001)
    exact = runge(x)

    # 그림 1: 10차, 20차 보간 다항식 비교 (한 파일에 두 패널)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for ax, n in zip(axes, (10, 20)):
        ax.plot(x, exact, 'k-', label='Runge function')
        for node_type, label in (('equispaced', 'Equispaced'), ('chebyshev', 'Chebyshev')):
            y_fit = interpolate(x, n, node_type)
            ax.plot(x, y_fit, label=label)
        ax.set_title(f'Degree n = {n}')
        ax.set_xlabel('x')
        ax.set_ylabel('f(x) / p_n(x)')
        ax.grid(alpha=0.25)
        ax.legend()
    fig.tight_layout()
    path1 = os.path.join(FIG_DIR, 'fig01_runge.png')
    fig.savefig(path1, dpi=200)
    plt.close(fig)
    print('Saved:', path1)

    # 그림 2: n=4,...,40 최대 오차를 semilog 그래프로 비교
    degrees = np.arange(4, 41)
    errors = {}
    for node_type in ('equispaced', 'chebyshev'):
        vals = []
        for n in degrees:
            with np.errstate(divide='ignore', invalid='ignore'):
                fitted = interpolate(x, int(n), node_type)
            err = np.max(np.abs(fitted - exact))
            vals.append(err)
        errors[node_type] = np.array(vals)

    fig, ax = plt.subplots(figsize=(8, 5))
    for node_type, label in (('equispaced', 'Equispaced'), ('chebyshev', 'Chebyshev')):
        ax.semilogy(degrees, errors[node_type], 'o-', markersize=3, label=label)
    ax.set_xlabel('Polynomial degree n')
    ax.set_ylabel('Maximum absolute error (L-infinity)')
    ax.set_title('Runge interpolation error: equispaced vs Chebyshev')
    ax.grid(True, which='both', alpha=0.25)
    ax.legend()
    fig.tight_layout()
    path2 = os.path.join(FIG_DIR, 'fig01_runge_error.png')
    fig.savefig(path2, dpi=200)
    plt.close(fig)
    print('Saved:', path2)

    for n in (10, 20, 40):
        i = n - 4
        print(f'n={n:2d}  equispaced error={errors["equispaced"][i]:.6g}  Chebyshev error={errors["chebyshev"][i]:.6g}')


if __name__ == '__main__':
    main()
