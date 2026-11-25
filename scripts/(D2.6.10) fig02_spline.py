# D10: Cubic spline convergence and Runge function comparison
# src/splines.py를 불러와 $e^x$ 수렴 기울기(2 vs 4)와 룽게 함수 비교를 돌리는 코드

import os
import sys
import numpy as np
import matplotlib.pyplot as plt

# 1. 재현성을 위한 난수 시드 고정 (실행할 때마다 동일한 난수 결과 보장)
np.random.seed(42)

# 2. 실행 위치와 무관하게 프로젝트 루트 및 figures/ 폴더 경로 고정
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_DIR)  # src/ 폴더의 함수를 어디서든 불러올 수 있게 설정
FIG_DIR = os.path.join(BASE_DIR, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

# ------------------------------------------------------------------------------
# D6에서 직접 구현한 스플라인 모듈 불러오기
# ------------------------------------------------------------------------------
from src.splines import cubic_spline_coeffs, evaluate_spline


# 무게중심 보간기 (D10 두 번째 그래프에서 D9 다항식 오차와 비교용)
# (추후 src/interpolation.py가 병합되면 거기서 import해서 쓰셔도 됩니다)
def barycentric_weights_equispaced(n):
    from math import comb
    j = np.arange(n + 1)
    return np.array([((-1) ** k) * comb(n, k) for k in j], dtype=float)


def barycentric_weights_cheb2(n):
    w = np.ones(n + 1, dtype=float)
    w[1::2] = -1.0
    w[0] *= 0.5
    w[-1] *= 0.5
    return w


def barycentric_eval(x_nodes, y_nodes, w, x_eval):
    x_eval = np.asarray(x_eval, dtype=float)
    out = np.empty_like(x_eval)
    for idx, x in enumerate(x_eval):
        diff = x - x_nodes
        zero_mask = np.isclose(diff, 0.0, atol=1e-15)
        if np.any(zero_mask):
            out[idx] = y_nodes[np.argmax(zero_mask)]
        else:
            terms = w / diff
            out[idx] = np.dot(terms, y_nodes) / np.sum(terms)
    return out


def run_d10():
    # ==========================================================================
    # Part 1: g(x) = e^x on [0, 1], h = 1/4, 1/8, ..., 1/256 수렴 차수 비교
    # ==========================================================================
    g = lambda x: np.exp(x)
    gp = lambda x: np.exp(x)

    n_list = np.array([4, 8, 16, 32, 64, 128, 256])
    h_list = 1.0 / n_list
    err_natural = []
    err_clamped = []

    x_grid_g = np.linspace(0.0, 1.0, 2000)  # 최소 1,000개 이상 평가 격자 (Hint 1)
    y_true_g = g(x_grid_g)

    for n in n_list:
        x_nodes = np.linspace(0.0, 1.0, n + 1)
        y_nodes = g(x_nodes)

        # Natural spline
        c_nat = cubic_spline_coeffs(x_nodes, y_nodes, bc_type="natural")
        err_natural.append(np.max(np.abs(y_true_g - evaluate_spline(x_nodes, c_nat, x_grid_g))))

        # Clamped spline
        c_clm = cubic_spline_coeffs(x_nodes, y_nodes, bc_type="clamped", fp_ends=(gp(0.0), gp(1.0)))
        err_clamped.append(np.max(np.abs(y_true_g - evaluate_spline(x_nodes, c_clm, x_grid_g))))

    err_natural = np.array(err_natural)
    err_clamped = np.array(err_clamped)

    # log-log 기울기 측정 (점근 영역 h <= 1/16 구간에서 직선 기울기 산출)
    slope_nat = np.polyfit(np.log(h_list[2:]), np.log(err_natural[2:]), 1)[0]
    slope_clm = np.polyfit(np.log(h_list[2:]), np.log(err_clamped[2:]), 1)[0]

    # ==========================================================================
    # Part 2: Runge 함수 f_R(x) = 1/(1+25x^2) 에서 Clamped 스플라인 vs 다항식 보간
    # ==========================================================================
    f_R = lambda x: 1.0 / (1.0 + 25.0 * x**2)
    fp_R = lambda x: -50.0 * x / (1.0 + 25.0 * x**2) ** 2

    degrees = np.arange(4, 41, 2)
    err_poly_eq = []
    err_poly_cheb = []
    err_spline_R = []

    x_grid_R = np.linspace(-1.0, 1.0, 2000)
    y_true_R = f_R(x_grid_R)

    for n in degrees:
        # 1) 등간격 다항식
        x_eq = np.linspace(-1.0, 1.0, n + 1)
        w_eq = barycentric_weights_equispaced(n)
        err_poly_eq.append(np.max(np.abs(y_true_R - barycentric_eval(x_eq, f_R(x_eq), w_eq, x_grid_R))))

        # 2) 체비쇼프 다항식 (제2종)
        x_ch = np.cos(np.arange(n + 1) * np.pi / n)
        w_ch = barycentric_weights_cheb2(n)
        err_poly_cheb.append(np.max(np.abs(y_true_R - barycentric_eval(x_ch, f_R(x_ch), w_ch, x_grid_R))))

        # 3) 등간격 Clamped 스플라인
        c_sp = cubic_spline_coeffs(x_eq, f_R(x_eq), bc_type="clamped", fp_ends=(fp_R(-1.0), fp_R(1.0)))
        err_spline_R.append(np.max(np.abs(y_true_R - evaluate_spline(x_eq, c_sp, x_grid_R))))

    # ==========================================================================
    # 그래프 생성 및 figures/fig02_spline.png 저장
    # ==========================================================================
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # [왼쪽] D10-(a): g(x) = e^x 수렴 차수 (log-log)
    ax = axes[0]
    ax.loglog(h_list, err_natural, "o-", label=f"Natural spline (measured slope = {slope_nat:.2f}, theory = 2)")
    ax.loglog(h_list, err_clamped, "s-", label=f"Clamped spline (measured slope = {slope_clm:.2f}, theory = 4)")
    ax.loglog(h_list, 0.2 * h_list**2, "--", color="gray", alpha=0.6, label=r"Reference $\mathcal{O}(h^2)$")
    ax.loglog(h_list, 0.05 * h_list**4, ":", color="black", alpha=0.6, label=r"Reference $\mathcal{O}(h^4)$")
    ax.set_xlabel("Grid spacing $h$ (dimensionless)")
    ax.set_ylabel(r"Maximum error $\|g - s\|_\infty$")
    ax.set_title(r"(a) Cubic Spline Convergence on $g(x)=e^x$")
    ax.grid(True, which="both", linestyle="--", alpha=0.4)
    ax.legend(fontsize=8.5)

    # [오른쪽] D10-(b): Runge 함수에서 다항식(D9) vs 등간격 Clamped 스플라인 비교 (semilogy)
    ax = axes[1]
    ax.semilogy(degrees, err_poly_eq, "r^-", label="Equispaced polynomial (diverges)")
    ax.semilogy(degrees, err_poly_cheb, "bo-", label="Chebyshev polynomial")
    ax.semilogy(degrees, err_spline_R, "gs-", label="Equispaced Clamped spline")
    ax.set_xlabel("Number of subintervals / degree $n$")
    ax.set_ylabel(r"Maximum error $\|f_R - p_n\|_\infty$")
    ax.set_title(r"(b) Runge Function $f_R(x)$: Polynomials vs. Clamped Spline")
    ax.grid(True, which="both", linestyle="--", alpha=0.4)
    ax.legend(fontsize=9)

    plt.tight_layout()
    save_path = os.path.join(FIG_DIR, "fig02_spline.png")
    plt.savefig(save_path, dpi=300)
    print(f"[완료] 그래프 저장됨: {save_path}")
    print(f"Natural slope: {slope_nat:.3f}, Clamped slope: {slope_clm:.3f}")
    plt.show()


if __name__ == "__main__":
    run_d10()
