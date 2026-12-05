# (D8) src/nonlinear_ls.py로 효소 데이터(puromycin.csv)의 선형화 vs 비선형 피팅을 돌리는 코드

import os
import sys
import numpy as np
import matplotlib.pyplot as plt

# 1. 재현성을 위한 난수 시드 고정 (실행할 때마다 동일한 난수 결과 보장)
np.random.seed(42)

# 2. 프로젝트 루트 및 figures/ 폴더 경로 고정
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_DIR)  # src/ 폴더의 함수를 어디서든 불러올 수 있게 설정
FIG_DIR = os.path.join(BASE_DIR, "figures")
os.makedirs(FIG_DIR, exist_ok=True)


# D8에서 구현한 함수 가져오기 (src/ 내 실제 파일명에 맞게 수정)

try:
    from src.nonlinear_ls import (
        householder_lstsq,
        gauss_newton,
        mm_model,
        mm_res,
        mm_jac,
    )
except ImportError:
    from src.nonlinear import (
        householder_lstsq,
        gauss_newton,
        mm_model,
        mm_res,
        mm_jac,
    )


def load_puromycin_data():
#   data/puromycin.csv를 자동으로 가져옴 (파일이 없을 때만 기본 데이터 사용)
    csv_path = os.path.join(BASE_DIR, "data", "puromycin.csv")
    if os.path.exists(csv_path):
        try:
            data = np.loadtxt(csv_path, delimiter=",", skiprows=1)
        except ValueError:
            data = np.loadtxt(csv_path, delimiter=",")
        return data[:, 0].astype(float), data[:, 1].astype(float)

    # Fallback: Data set 2 (Puromycin treated enzyme)
    s = np.array([0.02, 0.02, 0.06, 0.06, 0.11, 0.11,
                  0.22, 0.22, 0.56, 0.56, 1.10, 1.10], dtype=float)
    v = np.array([76, 47, 97, 107, 123, 139,
                  159, 152, 191, 201, 207, 200], dtype=float)
    return s, v


def main():
    # 0. 데이터 로드 (data/puromycin.csv)
    s, v = load_puromycin_data()


    
    # 1. Lineweaver-Burk 선형화 피팅: 1/v = 1/Vmax + (Km/Vmax)*(1/s)
    
    X = np.column_stack((np.ones_like(s), 1.0 / s))
    y_inv = 1.0 / v
    beta = householder_lstsq(X, y_inv)  # [1/Vmax, Km/Vmax]

    Vmax_lb = 1.0 / beta[0]
    Km_lb = beta[1] / beta[0]
    p_lb = np.array([Vmax_lb, Km_lb])
    sse_lb = float(np.sum(mm_res(p_lb, s, v) ** 2))  # 반드시 원본 v 기준 SSE 계산

    
    # 2. Gauss-Newton 피팅 (Lineweaver-Burk 추정치에서 시작)
   
    p_gn, hist_gn, conv_gn = gauss_newton(
        mm_res, mm_jac, p_lb, args=(s, v), halving=True
    )
    sse_gn = hist_gn[-1]
    sse_reduction = (1.0 - sse_gn / sse_lb) * 100.0

   
    # 3. 나쁜 시작점 (100, 1): Step Halving 있음 vs 없음 비교
   
    p_bad = np.array([100.0, 1.0])
    p_sh_on, hist_sh_on, conv_sh_on = gauss_newton(
        mm_res, mm_jac, p_bad, args=(s, v), halving=True
    )
    p_sh_off, hist_sh_off, conv_sh_off = gauss_newton(
        mm_res, mm_jac, p_bad, args=(s, v), halving=False, maxit=15
    )

  
    # 4. 터미널 비교 출력
  
    print("=" * 88)
    print("[D13] Puromycin Data: Lineweaver-Burk vs Gauss-Newton (Original-Scale SSE)")
    print("=" * 88)
    print(f"{'Method':<34} | {'Vmax':>10} | {'Km':>10} | {'SSE (in v)':>12} | {'Iter':>4} | {'Status'}")
    print("-" * 88)
    print(f"{'Lineweaver-Burk (Linear)':<34} | {p_lb[0]:10.4f} | {p_lb[1]:10.6f} | {sse_lb:12.2f} | {'-':>4} | Direct")
    print(f"{'Gauss-Newton (from LB)':<34} | {p_gn[0]:10.4f} | {p_gn[1]:10.6f} | {sse_gn:12.2f} | {len(hist_gn)-1:4d} | Converged ({conv_gn})")
    print(f"{'GN (from (100,1), Halving)':<34} | {p_sh_on[0]:10.4f} | {p_sh_on[1]:10.6f} | {hist_sh_on[-1]:12.2f} | {len(hist_sh_on)-1:4d} | Converged ({conv_sh_on})")
    print(f"{'GN (from (100,1), No Halving)':<34} | {'Diverged':>10} | {'Diverged':>10} | {hist_sh_off[-1]:12.2e} | {len(hist_sh_off)-1:4d} | Diverged")
    print("=" * 88)
    print(f"-> SSE 감소율 (Gauss-Newton vs Lineweaver-Burk): {sse_reduction:.2f}%")

  
    # 5. 그래프 생성, 저장 (figures/figD13_puromycin.png)
    
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), dpi=300)

    # 좌측 패널: 데이터와 두 피팅 곡선 비교
    s_grid = np.linspace(0.0, 1.15, 300)
    axes[0].scatter(s, v, color="black", zorder=4, label="Puromycin data (treated)")
    axes[0].plot(
        s_grid, mm_model(p_lb, s_grid), "--", color="tab:orange", lw=2,
        label=f"Lineweaver-Burk (SSE = {sse_lb:.1f})"
    )
    axes[0].plot(
        s_grid, mm_model(p_gn, s_grid), "-", color="tab:blue", lw=2,
        label=f"Gauss-Newton (SSE = {sse_gn:.1f})"
    )
    axes[0].set_title("Michaelis-Menten Fit on Puromycin Data")
    axes[0].set_xlabel("Substrate concentration s (ppm)")
    axes[0].set_ylabel("Reaction rate v (counts/min²)")
    axes[0].legend(frameon=True)
    axes[0].grid(True, linestyle=":", alpha=0.6)

    # 우측 패널: Gauss-Newton SSE 수렴/발산 이력
    axes[1].semilogy(
        range(len(hist_gn)), hist_gn, "o-", color="tab:blue",
        label="Start: LB estimate (with halving)"
    )
    axes[1].semilogy(
        range(len(hist_sh_on)), hist_sh_on, "s-", color="tab:green",
        label="Start: (100, 1) (with halving)"
    )
    hist_off_clipped = np.clip(hist_sh_off, 1e-10, 1e20)
    axes[1].semilogy(
        range(len(hist_off_clipped)), hist_off_clipped, "x--", color="tab:red",
        label="Start: (100, 1) (NO halving, clipped at $10^{20}$)"
    )
    axes[1].set_title("Gauss-Newton SSE Convergence History")
    axes[1].set_xlabel("Iteration")
    axes[1].set_ylabel("Sum of Squared Errors (SSE in v)")
    axes[1].legend(frameon=True, fontsize=8.5)
    axes[1].grid(True, which="both", linestyle=":", alpha=0.6)

    plt.tight_layout()
    out_path = os.path.join(FIG_DIR, "fig013_puromycin.png")
    plt.savefig(out_path, bbox_inches="tight")
    print(f"Saved figure to: {out_path}")


if __name__ == "__main__":
    main()

# 검증 결과 (vs에서 직접 불러옴)
# ========================================================================================
# [D13] Puromycin Data: Lineweaver-Burk vs Gauss-Newton (Original-Scale SSE)
# ========================================================================================
# Method                             |       Vmax |         Km |   SSE (in v) | Iter | Status
# ----------------------------------------------------------------------------------------
# Lineweaver-Burk (Linear)           |   195.8027 |   0.048407 |      1920.64 |    - | Direct
# Gauss-Newton (from LB)             |   212.6837 |   0.064121 |      1195.45 |    9 | Converged (True)
# GN (from (100,1), Halving)         |   212.6837 |   0.064121 |      1195.45 |   14 | Converged (True)
# GN (from (100,1), No Halving)      |   Diverged |   Diverged |     2.35e+14 |   15 | Diverged
# ========================================================================================
# -> SSE 감소율 (Gauss-Newton vs Lineweaver-Burk): 37.76%
# Saved figure to: C:\Users\한은이\Desktop\NA_D_Team4-1\figures\fig04_puromycin.png
