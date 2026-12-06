# D14: Logistic Growth Fit & 2020 Extrapolation on US Census Data
# src/nonlinear.py로 미국 인구 데이터(us_census.csv)의 로지스틱 피팅 및 Golden-Section Search 교차검증하는 코드

import os
import sys
import numpy as np
import matplotlib.pyplot as plt

# ==================================================================
# 1. 환경 설정 및 모듈 부르기
# ==================================================================

np.random.seed(42) #난수 시드 고정(재현성)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) #프로젝트 루트 경로
sys.path.append(BASE_DIR)
FIG_DIR = os.path.join(BASE_DIR, "figures") #그래프 저장 폴더
os.makedirs(FIG_DIR, exist_ok=True)         #폴더 없으면 자동 생성

# D8에서 구현한 함수 불러오기
from src.nonlinear import (
    householder_lstsq,
    gauss_newton,
    logi_model,
    logi_res,
    logi_jac,
)

# ==================================================================
# 2. Golden-Section Search (1차원 황금분할 탐색 최적화기)
# ==================================================================

def golden_section_search(f, a, b, tol=1e-9, maxit=200):
    # 직접 구현 Golden-Section Search으로 구간 [a, b]에서 f(x) 최소화
    phi = (np.sqrt(5.0) - 1.0) / 2.0  #황금비 공액수
    c = b - phi * (b - a)             #왼쪽 내부 탐색점
    d = a + phi * (b - a)             #오른쪽 내부 탐색점
    fc, fd = f(c), f(d)               #두 내부점에서 목적함수 값 계산

    for _ in range(maxit):
        if abs(b - a) < tol:          #구간 길이 < 허용오차   <= 종료
            break
        if fc < fd:                   #왼쪽 값이 더 작 => 오른쪽 구간 [d, b] 버림
            b, d, fd = d, c, fc
            c = b - phi * (b - a)
            fc = f(c)
        else:                         #오른쪽 값이 더 작or같 => 왼쪽 구간 [a, c] 버림
            a, c, fc = c, d, fd
            d = a + phi * (b - a)
            fd = f(d)

    return 0.5 * (a + b)              #최종 수렴 구간의 중점 반환


# ==================================================================
# 3. 데이터 함수
# ==================================================================

def load_us_census_data():
    # data/us_census.csv를 자동 불러오기 
    csv_path = os.path.join(BASE_DIR, "data", "us_census.csv")
    if os.path.exists(csv_path): #csv 파일 존재하면 우선적 로드
        try:
            data = np.loadtxt(csv_path, delimiter=",", skiprows=1)
        except ValueError:
            data = np.loadtxt(csv_path, delimiter=",")
        # 1790~2010년(23개) 전체를 학습용으로 사용, 2020년(331.449)은 검증용
        train_mask = data[:, 0] <= 2010
        years = data[train_mask, 0].astype(float)
        pop = data[train_mask, 1].astype(float)
        return years, pop, 2020.0, 331.449

    # Fallback: Data set 1 (US Census 1790-2020)
    years = np.arange(1790, 2011, 10, dtype=float)
    pop = np.array([
        3.929, 5.308, 7.240, 9.638, 12.866, 17.069, 23.192, 31.443,
        38.558, 50.189, 62.980, 76.212, 92.228, 106.022, 123.203, 132.165,
        151.326, 179.323, 203.302, 226.542, 248.710, 281.422, 308.746
    ], dtype=float)
    return years, pop, 2020.0, 331.449

# ==================================================================
# 메인 - 로지스틱 피팅, 교차검증, 2020 외삽 비교
# ==================================================================

def main():
    years, pop, year_2020, pop_2020_actual = load_us_census_data() #미국 인구 데이터 로드

    # (1) Gauss-Newton 비선형 피팅 (초기값: K=400, r=0.02, t0=1980)
    p0 = np.array([400.0, 0.02, 1980.0])
    p_gn, hist_gn, conv_gn = gauss_newton(
        logi_res, logi_jac, p0, args=(years, pop), halving=True
    )
    K_gn, r_gn, t0_gn = p_gn           #추정된 최종 파라미터 언패킹
    sse_gn = float(hist_gn[-1])        #최종 학습 SSE
    pred_2020_gn = float(logi_model(p_gn, year_2020)) #2020 외삽 인구 예측값

    # (2) 부분 선형(Partially Linear) + Golden-Section Search 탐색 교차 검증
    def fit_given_K(K_val):
        y_trans = np.log(K_val / pop - 1.0)                #K 고정 시 로지스틱 식 선형 변환(ln(K/P - 1) = -r(t - t0))
        A = np.column_stack((years, np.ones_like(years)))  #선형 회귀 설계 행렬
        slope, intercept = householder_lstsq(A, y_trans)   #QR 최소제곱으로 기울기,절편 계산하기
        r_val = -slope                                     #성장률 r 복원
        t0_val = intercept / r_val                         #변곡점 연도 t0 복원
        p_cand = np.array([K_val, r_val, t0_val])
        # 반드시 변환 전 원본 스케일의 SSE로 평가
        sse_orig = float(np.sum(logi_res(p_cand, years, pop) ** 2)) #원본 인구 스케일로 SSE 평가
        return sse_orig, p_cand

    K_gs = golden_section_search(lambda kv: fit_given_K(kv)[0], 320.0, 800.0) #구간 [320, 800]에서 최적 K찾기
    sse_gs, p_gs = fit_given_K(K_gs)   #최적 K에 대응하는 (K, r, t0)와 원본 SSE 추출
    pred_2020_gs = float(logi_model(p_gs, year_2020)) #2020년 인구 외삽 예측값

    # (3) D12 비교용 다항식 모델 (연도 스케일링 + LOOCV 최적 차수 m 선택)
    tau = (years - 1900.0) / 110.0 #[-1, 1]        # 부근 연도 정규화(수치 안정성 위해서)
    tau_2020 = (year_2020 - 1900.0) / 110.0
    best_m, best_loocv = 1, np.inf
    for m in range(1, 10):                         #1~9차 다항식 후보 탐색
        V = np.vander(tau, m + 1, increasing=True) #방데르몽드행렬 생성
        errs = []
        for i in range(len(tau)):                  #Leave-One-Out 교차검증 루프
            mask = np.arange(len(tau)) != i        #i번째 데이터 제외 마스크
            c_sub = householder_lstsq(V[mask], pop[mask])  #나머지 22개 점으로 다항식 피팅
            errs.append((pop[i] - V[i] @ c_sub) ** 2)      #제외된 i번째 점의 예측 제곱오차
        if np.mean(errs) < best_loocv:                     #평균 LOOCV 오차가 더 작으면 최적 차수 갱신
            best_loocv = np.mean(errs)
            best_m = m

    V_best = np.vander(tau, best_m + 1, increasing=True)   #최적 차수 전체 학습 행렬
    c_poly = householder_lstsq(V_best, pop)                #최종 다항식 계수
    sse_poly = float(np.sum((V_best @ c_poly - pop) ** 2)) #다항식 학습 SSE
    pred_2020_poly = float(np.vander([tau_2020], best_m + 1, increasing=True)[0] @ c_poly) #2020 다항식 외삽

    # (4) 결과 출력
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

    # 5. Figure 생성, 저장 (figures/figD14_logistic.png)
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
    K_vals = np.linspace(350.0, 700.0, 200)  #각 K 후보별 원본 SSE 계산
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
    out_path = os.path.join(FIG_DIR, "figD14_logistic.png")
    plt.savefig(out_path, bbox_inches="tight")
    print(f"\nSaved report figure to: {out_path}")


if __name__ == "__main__":
    main()
                                      

# VS 결과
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
# Saved report figure to: C:\Users\한은이\Desktop\NA_D_Team4-1\figures\figD14_logistic.png
