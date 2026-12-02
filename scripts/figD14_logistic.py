# src/nonlinear.py로 미국 인구 데이터(us_census.csv)의 로지스틱 피팅 및 Golden-Section Search 교차검증하는 코드

import os
import sys
import numpy as np
import matplotlib.pyplot as plt

# 1. 재현성을 위한 난수 시드 고정
np.random.seed(42)

# 2. 프로젝트 루트 및 figures/ 폴더 경로 고정
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_DIR)  # src/ 폴더의 함수를 어디서든 불러올 수 있게 설정
FIG_DIR = os.path.join(BASE_DIR, "figures")
os.makedirs(FIG_DIR, exist_ok=True)


# D8에서 구현한 함수 불러오기 (src/ 내 실제 파일명에 맞게 자동 연동)
<<<<<<< HEAD
from src.nonlinear import (
    householder_lstsq,
    gauss_newton,
    logi_model,
    logi_res,
    logi_jac,
)


def golden_section_search(f, a, b, tol=1e-9, maxit=200):
    # 직접 구현 Golden-Section Search으로 구간 [a, b]에서 f(x) 최소화
=======

try:
    from src.nonlinear import (
        householder_lstsq,
        gauss_newton,
        logi_model,
        logi_res,
        logi_jac,
    )
except ImportError:
    from src.nonlinear import (
        householder_lstsq,
        gauss_newton,
        logi_model,
        logi_res,
        logi_jac,
    )


def golden_section_search(f, a, b, tol=1e-9, maxit=200):
#   직접 구현 Golden-Section Search으로 구간 [a, b]에서 f(x) 최소화
>>>>>>> c83e3fd7170541922500c9958d302e631aae02bc
    phi = (np.sqrt(5.0) - 1.0) / 2.0
    c = b - phi * (b - a)
    d = a + phi * (b - a)
    fc, fd = f(c), f(d)

    for _ in range(maxit):
        if abs(b - a) < tol:
            break
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - phi * (b - a)
            fc = f(c)
        else:
            a, c, fc = c, d, fd
            d = a + phi * (b - a)
            fd = f(d)

    return 0.5 * (a + b)


def load_us_census_data():
<<<<<<< HEAD
    # data/us_census.csv를 자동 불러오기 (파일이 없을 때만 기본 데이터)
=======
#   data/us_census.csv를 자동 불러오기 (파일이 없을 때만 기본 데이터)
>>>>>>> c83e3fd7170541922500c9958d302e631aae02bc
    csv_path = os.path.join(BASE_DIR, "data", "us_census.csv")
    if os.path.exists(csv_path):
        try:
            data = np.loadtxt(csv_path, delimiter=",", skiprows=1)
        except ValueError:
            data = np.loadtxt(csv_path, delimiter=",")
<<<<<<< HEAD
        # 1790~2010년(23개) 전체를 학습용으로 사용, 2020년(331.449)은 검증용
        train_mask = data[:, 0] <= 2010
        years = data[train_mask, 0].astype(float)
        pop = data[train_mask, 1].astype(float)
        return years, pop, 2020.0, 331.449
=======
        # 1790~2010년(23개)은 학습용, 마지막 행 2020년은 검증용
        years = data[:-1, 0].astype(float)
        pop = data[:-1, 1].astype(float)
        year_2020 = float(data[-1, 0])
        pop_2020_actual = float(data[-1, 1])
        return years, pop, year_2020, pop_2020_actual
>>>>>>> c83e3fd7170541922500c9958d302e631aae02bc

    # Fallback: Data set 1 (US Census 1790-2020)
    years = np.arange(1790, 2011, 10, dtype=float)
    pop = np.array([
        3.929, 5.308, 7.240, 9.638, 12.866, 17.069, 23.192, 31.443,
        38.558, 50.189, 62.980, 76.212, 92.228, 106.022, 123.203, 132.165,
        151.326, 179.323, 203.302, 226.542, 248.710, 281.422, 308.746
    ], dtype=float)
    return years, pop, 2020.0, 331.449


def main():
    # 0. 데이터 로드 (1790~2010년 학습용, 2020년 검증용)
    years, pop, year_2020, pop_2020_actual = load_us_census_data()

<<<<<<< HEAD
    # 1. Gauss-Newton 비선형 피팅 (초기값: K=400, r=0.02, t0=1980)
=======
    
    # 1. Gauss-Newton 비선형 피팅 (초기값: K=400, r=0.02, t0=1980)
   
>>>>>>> c83e3fd7170541922500c9958d302e631aae02bc
    p0 = np.array([400.0, 0.02, 1980.0])
    p_gn, hist_gn, conv_gn = gauss_newton(
        logi_res, logi_jac, p0, args=(years, pop), halving=True
    )
    K_gn, r_gn, t0_gn = p_gn
    sse_gn = float(hist_gn[-1])
    pred_2020_gn = float(logi_model(p_gn, year_2020))

<<<<<<< HEAD
    # 2. 부분 선형(Partially Linear) + Golden-Section Search 탐색 교차 검증
=======
    
    # 2. 부분 선형(Partially Linear) + Golden-Section Search 탐색 교차 검증
   
>>>>>>> c83e3fd7170541922500c9958d302e631aae02bc
    def fit_given_K(K_val):
        y_trans = np.log(K_val / pop - 1.0)
        A = np.column_stack((years, np.ones_like(years)))
        slope, intercept = householder_lstsq(A, y_trans)
        r_val = -slope
        t0_val = intercept / r_val
        p_cand = np.array([K_val, r_val, t0_val])
        # 반드시 변환 전 원본 스케일의 SSE로 평가
        sse_orig = float(np.sum(logi_res(p_cand, years, pop) ** 2))
        return sse_orig, p_cand

    K_gs = golden_section_search(lambda kv: fit_given_K(kv)[0], 320.0, 800.0)
    sse_gs, p_gs = fit_given_K(K_gs)
    pred_2020_gs = float(logi_model(p_gs, year_2020))

<<<<<<< HEAD
    # 3. D12 비교용 다항식 모델 (스케일링 적용 + LOOCV 최적 차수 m 선택)
=======

    # 3. D12 비교용 다항식 모델 (스케일링 적용 + LOOCV 최적 차수 m 선택)
    
>>>>>>> c83e3fd7170541922500c9958d302e631aae02bc
    tau = (years - 1900.0) / 110.0
    tau_2020 = (year_2020 - 1900.0) / 110.0
    best_m, best_loocv = 1, np.inf
    for m in range(1, 10):
        V = np.vander(tau, m + 1, increasing=True)
        errs = []
        for i in range(len(tau)):
            mask = np.arange(len(tau)) != i
            c_sub = householder_lstsq(V[mask], pop[mask])
            errs.append((pop[i] - V[i] @ c_sub) ** 2)
        if np.mean(errs) < best_loocv:
            best_loocv = np.mean(errs)
            best_m = m

    V_best = np.vander(tau, best_m + 1, increasing=True)
    c_poly = householder_lstsq(V_best, pop)
    sse_poly = float(np.sum((V_best @ c_poly - pop) ** 2))
    pred_2020_poly = float(np.vander([tau_2020], best_m + 1, increasing=True)[0] @ c_poly)

<<<<<<< HEAD
    # 4. 결과 출력
=======
    
    # 4. 결과 출력

>>>>>>> c83e3fd7170541922500c9958d302e631aae02bc
    print("=" * 88)
    print("[D14] US Census (1790-2010): Logistic Growth Fit & Cross-Check (Original-Scale SSE)")
    print("=" * 88)
    print(f"{'Method':<32} | {'K':>8} | {'r':>8} | {'t0':>8} | {'Train SSE':>10} | {'Iter':>4}")
    print("-" * 88)
    print(f"{'Gauss-Newton':<32} | {K_gn:8.2f} | {r_gn:8.5f} | {t0_gn:8.2f} | {sse_gn:10.2f} | {len(hist_gn)-1:4d}")
    print(f"{'Partially Linear + GoldenSec':<32} | {p_gs[0]:8.2f} | {p_gs[1]:8.5f} | {p_gs[2]:8.2f} | {sse_gs:10.2f} | {'1D':>4}")
    print("=" * 88)

    err_gn = abs(pred_2020_gn - pop_2020_actual)
    err_poly = abs(pred_2020_poly - pop_2020_actual)
    print(f"\n--- 2020 Extrapolation Comparison (Reference Actual 2020 = {pop_2020_actual:.3f} million) ---")
    print(f"Logistic (Gauss-Newton)   : Pred = {pred_2020_gn:7.3f} | Abs Error = {err_gn:6.3f} ({err_gn/pop_2020_actual*100:.2f}%)")
    print(f"Logistic (Golden-Section) : Pred = {pred_2020_gs:7.3f} | Abs Error = {abs(pred_2020_gs - pop_2020_actual):6.3f}")
    print(f"Polynomial (LOOCV m={best_m})    : Pred = {pred_2020_poly:7.3f} | Abs Error = {err_poly:6.3f} ({err_poly/pop_2020_actual*100:.2f}%), Train SSE = {sse_poly:.2f}")

<<<<<<< HEAD
    # 5. Figure 생성, 저장 (figures/fig05_logistic.png)
=======
   
    # 5. Figure 생성, 저장 (figures/fig05_logistic.png)

>>>>>>> c83e3fd7170541922500c9958d302e631aae02bc
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=300)

    # (a) 좌측 패널: 로지스틱 성장 곡선 피팅 및 2020년 외삽 검증
    t_grid = np.linspace(1790, 2030, 300)
    axes[0].scatter(years, pop, color="black", s=40, zorder=4, label="Training data (1790–2010)")
    axes[0].scatter(
        [year_2020], [pop_2020_actual], color="tab:red", marker="*", s=160, zorder=5,
        label=f"Held-out 2020 actual ({pop_2020_actual})"
    )
    axes[0].plot(
        t_grid, logi_model(p_gn, t_grid), "-", color="tab:blue", lw=2.2,
        label=f"Logistic GN fit (K={K_gn:.1f}, SSE={sse_gn:.1f})"
    )
    axes[0].plot(
        t_grid, logi_model(p_gs, t_grid), "--", color="tab:green", lw=1.8,
        label=f"Partially linear + GS (K={p_gs[0]:.1f})"
    )
    axes[0].axhline(K_gn, color="gray", linestyle=":", lw=1.3, label=f"Carrying capacity K ≈ {K_gn:.1f}")
    axes[0].set_title("(a) US Population Logistic Fit & 2020 Extrapolation", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Year", fontsize=10)
    axes[0].set_ylabel("Population (millions)", fontsize=10)
    axes[0].legend(frameon=True, fontsize=8.5, loc="upper left")
    axes[0].grid(True, linestyle=":", alpha=0.6)

    # (b) 우측 패널: 한계 수용력 K에 따른 부분 선형화 SSE(K)
    K_vals = np.linspace(350.0, 700.0, 200)
    sse_profile = [fit_given_K(kv)[0] for kv in K_vals]
    axes[1].plot(K_vals, sse_profile, color="tab:purple", lw=2.2, label="Profile SSE(K) via linearisation")
    axes[1].axvline(K_gs, color="tab:green", linestyle="--", lw=1.8, label=f"Golden-section K = {K_gs:.2f}")
    axes[1].axvline(K_gn, color="tab:blue", linestyle=":", lw=2.2, label=f"Gauss-Newton K = {K_gn:.2f}")
    axes[1].set_title("(b) 1D Profile SSE over Carrying Capacity K", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Carrying capacity K (millions)", fontsize=10)
    axes[1].set_ylabel("Original-scale SSE ($\\|r\\|_2^2$)", fontsize=10)
    axes[1].legend(frameon=True, fontsize=8.5, loc="upper right")
    axes[1].grid(True, linestyle=":", alpha=0.6)

    plt.tight_layout()
    out_path = os.path.join(FIG_DIR, "fig05_logistic.png")
    plt.savefig(out_path, bbox_inches="tight")
    print(f"\nSaved report figure to: {out_path}")


if __name__ == "__main__":
<<<<<<< HEAD
    main()
=======
    main()

# ========================================================================================
# [D14] US Census (1790-2010): Logistic Growth Fit & Cross-Check (Original-Scale SSE)
# ========================================================================================
# Method                           |        K |        r |       t0 |  Train SSE | Iter
# ----------------------------------------------------------------------------------------
# Gauss-Newton                     |   483.80 |  0.02083 |  1984.94 |     520.28 |    9
# Partially Linear + GoldenSec     |   398.10 |  0.02521 |  1963.95 |    1310.32 |   1D
# ========================================================================================
#
# --- 2020 Extrapolation Comparison (Reference Actual 2020 = 331.449 million) ---
# Logistic (Gauss-Newton)   : Pred = 326.514 | Abs Error =  4.935 (1.49%)
# Logistic (Golden-Section) : Pred = 320.167 | Abs Error = 11.282
# Polynomial (LOOCV m=3)    : Pred = 339.521 | Abs Error =  8.072 (2.44%), Train SSE = 143.75
#
# Saved report figure to: C:\Users\한은이\Desktop\NA_D_Team4-1\figures\fig05_logistic.png
>>>>>>> c83e3fd7170541922500c9958d302e631aae02bc
