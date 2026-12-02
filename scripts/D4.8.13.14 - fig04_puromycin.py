# src/nonlinear_ls.py로 효소 데이터(puromycin.csv)의 선형화 vs 비선형 피팅을 돌리는 코드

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

# --------------------------------------------------
# D8에서 구현한 함수 가져오는 과정 (src/ D4.8.13.14 - fig04_puromycin.py)
# --------------------------------------------------
from src/(D8)nonlinear.py import (
    householder_lstsq,
    gauss_newton,
    mm_model,
    mm_res,
    mm_jac,
)


def main():
    # Data set 2: Puromycin (treated enzyme)
    s = np.array([0.02, 0.02, 0.06, 0.06, 0.11, 0.11,
                  0.22, 0.22, 0.56, 0.56, 1.10, 1.10], dtype=float)
    v = np.array([76, 47, 97, 107, 123, 139,
                  159, 152, 191, 201, 207, 200], dtype=float)

    # --------------------------------------------------
    # 1. Lineweaver-Burk 선형화 피팅: 1/v = 1/Vmax + (Km/Vmax)*(1/s)
    # --------------------------------------------------
    X = np.column_stack((np.ones_like(s), 1.0 / s))
    y_inv = 1.0 / v
    beta = householder_lstsq(X, y_inv)  # [1/Vmax, Km/Vmax]

    Vmax_lb = 1.0 / beta[0]
    Km_lb = beta[1] / beta[0]
    p_lb = np.array([Vmax_lb, Km_lb])
    sse_lb = np.sum(mm_res(p_lb, s, v) ** 2)  # 반드시 원본 v 기준 SSE 계산

    # --------------------------------------------------
    # 2. Gauss-Newton 피팅 (Lineweaver-Burk 추정치에서 시작)
    # --------------------------------------------------
    p_gn, hist_gn, conv_gn = gauss_newton(
        mm_res, mm_jac, p_lb, args=(s, v), halving=True
    )
    sse_gn = hist_gn[-1]

    # --------------------------------------------------
    # 3. 나쁜 시작점 (100, 1): Step Halving 있음 vs 없음 비교
    # --------------------------------------------------
    p_bad = np.array([100.0, 1.0])
    p_sh_on, hist_sh_on, conv_sh_on = gauss_newton(
        mm_res, mm_jac, p_bad, args=(s, v), halving=True
    )
    p_sh_off, hist_sh_off, conv_sh_off = gauss_newton(
        mm_res, mm_jac, p_bad, args=(s, v), halving=False, maxit=15
    )

    # --------------------------------------------------
    # 4. 터미널 비교 표 출력
    # --------------------------------------------------
    print("=" * 68)
    print("[D13] Puromycin Data: Lineweaver-Burk vs Gauss-Newton")
    print("=" * 68)
    print(f"{'Method':<28} | {'Vmax':>10} | {'Km':>10} | {'SSE (in v)':>12}")
    print("-" * 68)
    print(f"{'Lineweaver-Burk (Linear)':<28} | {p_lb[0]:10.4f} | {p_lb[1]:1
