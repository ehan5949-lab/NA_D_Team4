# D16 (Challenge): Levenberg-Marquardt Rescue on Poor Initial Guess
# 12.10 작성자 : 한은이 (+추가 설명) : 파라미터의 경우 11~17회차에서 수렴함을 보였으며, 
#                나쁜 초기값을 발산 없이 조건을 만족하였습니다. 그러나 종료 조건을 빡빡하게 잡은 나머지, 
#                수렴 후 루프가 멈추지 않고 부동소수점 오차로 인해 키워지다가 종료되었습니다. 감사합니다.


import os
import sys
import numpy as np
import matplotlib.pyplot as plt


# ==================================================================
# 1. 환경 설정 및 기존 D8 모듈 불러오기
# ==================================================================

np.random.seed(42) #난수 시드 고정 (재현성 보장)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) #프로젝트 루트 경로
sys.path.append(BASE_DIR)
FIG_DIR = os.path.join(BASE_DIR, "figures") #그래프 저장 폴더 
os.makedirs(FIG_DIR, exist_ok=True)         #폴더 없으면 자동 생성

# D8 가져오기
from src.nonlinear import (
    householder_lstsq,
    gauss_newton,
    mm_res,
    mm_jac,
)


# ==================================================================
# 2. Levenberg-Marquardt 구현
# ==================================================================
# 수식: (J^T J + mu I) delta = -J^T r
# 조건수 제곱을 피하기 위해 직접 만든 householder_lstsq로 확장 시스템 풀기.

def levenberg_marquardt(res, jac, p0, args=(), maxit=100,
                        tol=1e-10, mu0=1e-2, mu_up=5.0, mu_down=3.0):
    p = np.array(p0, dtype=float)   #초기 파라미터 복사
    n_params = len(p)               #매개변수 개수
    r = res(p, *args)               #초기 잔차 벡터
    sse = float(r @ r)              #초기 원본 스케일 SSE
    mu = float(mu0)                 #초기 감쇠 계수 mu

    history = [sse]                 #반복별 SSE 이력
    mu_history = [mu]               #반복별 감쇠 계수 mu 이력
    converged = False

    for _ in range(maxit):
        J = jac(p, *args)           #현위치에서 해석적 야코비안 계산

        # 스텝이 수락(오차 감소)될 때까지 mu를 키우면서 후보 탐색
        accepted = False
        for _ in range(30):
            # [J; sqrt(mu)*I] * delta ≈ [-r; 0] 확장 최소제곱 문제 구성
            A_aug = np.vstack((J, np.sqrt(mu) * np.eye(n_params)))
            b_aug = np.concatenate((-r, np.zeros(n_params)))
            delta = householder_lstsq(A_aug, b_aug) #기존 D8의 Householder QR 솔버 활용

            if not np.all(np.isfinite(delta)):
                mu *= mu_up
                continue

            p_new = p + delta
            r_new = res(p_new, *args)
            sse_new = float(r_new @ r_new)

            if np.isfinite(sse_new) and sse_new < sse: #성공 -> 파라미터 업뎃 및 mu 축소
                p = p_new
                r = r_new
                sse = sse_new
                mu = max(mu / mu_down, 1e-15) #Gauss-Newton 모드 쪽으로 감쇠 완화
                accepted = True
                break
            else:                                      #실패: 오차 증가 -> 업뎃 거절하고 mu 키우기
                mu *= mu_up

        history.append(sse)
        mu_history.append(mu)

        if not accepted: #30번 키워도 안 줄어들면 종료
            converged = np.linalg.norm(delta) < 1e-6 * (np.linalg.norm(p) + 1e-6)
            break

        if np.linalg.norm(delta) < tol * (np.linalg.norm(p) + tol): #수렴 조건 확인
            converged = True
            break

    return p, history, mu_history, converged


# ==================================================================
# 3. 데이터 함수 (data/puromycin.csv)
# ==================================================================

def load_puromycin_data():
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


# ==================================================================
# 4. 메인 - 나쁜 시작점 (100, 1) 비교, 그래프 저장
# ==================================================================

def main():
    s, v = load_puromycin_data()
    p_bad = np.array([100.0, 1.0]) #D13에서 발산했던 나쁜 초기값

    # (1) 순수 Gauss-Newton (감쇠 X -> 발산 확인용)
    _, hist_no_halve, conv_no = gauss_newton(
        mm_res, mm_jac, p_bad, args=(s, v), halving=False, maxit=15
    )

    # (2) Gauss-Newton + Step Halving (D13 방식)
    p_halve, hist_halve, conv_halve = gauss_newton(
        mm_res, mm_jac, p_bad, args=(s, v), halving=True
    )

    # (3) Levenberg-Marquardt (D16 Challenge)
    p_lm, hist_lm, mu_hist, conv_lm = levenberg_marquardt(
        mm_res, mm_jac, p_bad, args=(s, v), mu0=1e-2
    )

    # 터미널 비교 결과 출력
    print("=" * 88)
    print("[D16 Challenge] Rescue from Poor Start (Vmax=100, Km=1) on Puromycin Data")
    print("=" * 88)
    print(f"{'Method':<34} | {'Vmax':>10} | {'Km':>10} | {'SSE (in v)':>12} | {'Iter':>4} | {'Status'}")
    print("-" * 88)
    print(f"{'GN (No Halving)':<34} | {'Diverged':>10} | {'Diverged':>10} | {hist_no_halve[-1]:12.2e} | {len(hist_no_halve)-1:4d} | Diverged ({conv_no})")
    print(f"{'GN + Step Halving (D13)':<34} | {p_halve[0]:10.4f} | {p_halve[1]:10.6f} | {hist_halve[-1]:12.2f} | {len(hist_halve)-1:4d} | Converged ({conv_halve})")
    print(f"{'Levenberg-Marquardt (D16)':<34} | {p_lm[0]:10.4f} | {p_lm[1]:10.6f} | {hist_lm[-1]:12.2f} | {len(hist_lm)-1:4d} | Converged ({conv_lm})")
    print("=" * 88)

    # 그래프 생성 및 저장 (figures/figD16_lm.png)
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.8), dpi=300)

    # (a) 좌측: 세개 알고리즘 SSE 수렴/발산 비교
    hist_off_clipped = np.clip(hist_no_halve, 1e-10, 1e20)
    axes[0].semilogy(
        range(len(hist_off_clipped)), hist_off_clipped, "x--", color="tab:red", lw=1.8,
        label="Pure GN (No halving, clipped at $10^{20}$)"
    )
    axes[0].semilogy(
        range(len(hist_halve)), hist_halve, "s-", color="tab:green", lw=2.0,
        label=f"GN + Step Halving ({len(hist_halve)-1} iters)"
    )
    axes[0].semilogy(
        range(len(hist_lm)), hist_lm, "o-", color="tab:purple", lw=2.2,
        label=f"Levenberg-Marquardt ({len(hist_lm)-1} iters)"
    )
    axes[0].set_title("(a) SSE Convergence from Poor Start (100, 1)")
    axes[0].set_xlabel("Iteration")
    axes[0].set_ylabel("Sum of Squared Errors (SSE in v, counts²/min⁴)")
    axes[0].legend(frameon=True, fontsize=8.5)
    axes[0].grid(True, which="both", linestyle=":", alpha=0.6)

    # (b) 우측: Levenberg-Marquardt 감쇠 계수 mu 변화 이력
    axes[1].semilogy(
        range(len(mu_hist)), mu_hist, "d-", color="tab:orange", lw=2.0,
        label="Adaptive damping parameter $\\mu$"
    )
    axes[1].set_title("(b) Adaptive Damping Parameter $\\mu$ Trajectory")
    axes[1].set_xlabel("Iteration")
    axes[1].set_ylabel("Damping factor $\\mu$ (log scale)")
    axes[1].legend(frameon=True, fontsize=9)
    axes[1].grid(True, which="both", linestyle=":", alpha=0.6)

    plt.tight_layout()
    out_path = os.path.join(FIG_DIR, "figD16_lm.png")
    plt.savefig(out_path, bbox_inches="tight")
    print(f"Saved figure to: {out_path}")


if __name__ == "__main__":
    main()

# VS 실행 결과
# ========================================================================================
# [D16 Challenge] Rescue from Poor Start (Vmax=100, Km=1) on Puromycin Data
# ========================================================================================
# Method                             |       Vmax |         Km |   SSE (in v) | Iter | Status
# ----------------------------------------------------------------------------------------
# GN (No Halving)                    |   Diverged |   Diverged |     2.35e+14 |   15 | Diverged (False)
# GN + Step Halving (D13)            |   212.6837 |   0.064121 |      1195.45 |   14 | Converged (True)
# Levenberg-Marquardt (D16)          |   212.6837 |   0.064121 |      1195.45 |   20 | Converged (True)
# ========================================================================================
# Saved figure to: C:\Users\한은이\Desktop\NA_D_Team4-1\figures\figD16_lm.png

