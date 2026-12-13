# src/linear_ls.py를 불러와 미국 인구 데이터($m=1 \dots 12$차)의 조건수와 오차를 계산하는 코드

# D11, D12: 미국 인구 데이터의 다항식 피팅 분석
# - D11: 조건수(원래 연도 vs 스케일한 연도), 정규방정식(NE) vs QR 계수 비교
# - D12: 학습 잔차 vs LOOCV로 차수 m 선택, 2020/2030 외삽
# 최소제곱 풀이는 모두 팀의 D7 코드를 그대로 사용한다.
import os
import sys
import numpy as np
import matplotlib.pyplot as plt

np.random.seed(42)  # 팀 공통 규칙 (이 스크립트는 난수를 쓰지 않음)

# 팀 공통 템플릿. 코랩처럼 __file__이 없으면 현재 폴더를 사용
try:
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
except NameError:
    BASE_DIR = os.getcwd()
sys.path.append(BASE_DIR)
FIG_DIR = os.path.join(BASE_DIR, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

# D7 함수 불러오기 (팀 저장소의 실제 파일 이름에 맞게 이 줄만 고치면 됨)
# 코랩에서 D7 코드를 위 셀에서 먼저 실행했다면 이미 정의되어 있으므로 넘어감
try:
    from src.least_squares import (vandermonde, least_squares_normal,
                                   least_squares_householder, loocv)
except ImportError:
    pass


# ---------------------------------------------------------------
# 데이터 (Set D 1.1절). 2020년 값은 학습에서 빼고 외삽 검증에만 사용
# ---------------------------------------------------------------
years = np.arange(1790, 2011, 10, dtype=float)          # 1790~2010, N = 23
pop = np.array([3.929, 5.308, 7.240, 9.638, 12.866, 17.069, 23.192,
                31.443, 38.558, 50.189, 62.980, 76.212, 92.228, 106.022,
                123.203, 132.165, 151.326, 179.323, 203.302, 226.542,
                248.710, 281.422, 308.746])
POP_2020 = 331.449


def scale(t):
    # tau = (t - 1900) / 110 : [1790, 2010] -> [-1, 1]
    return (np.asarray(t, dtype=float) - 1900.0) / 110.0


tau = scale(years)
DEGREES = range(1, 13)  # m = 1, ..., 12


def solve_or_nan(solver, V, y):
    # D7 함수는 피벗이 1e-14보다 작으면 ValueError를 냄 -> 실패로 기록
    try:
        return solver(V, y)
    except ValueError:
        return np.full(V.shape[1], np.nan)


# ===============================================================
# D11: 조건수와 NE vs QR
# ===============================================================
print("=" * 96)
print("D11  cond2(V^T V) [np.linalg.cond: 참조용], NE vs QR")
print("=" * 96)
print(f"{'m':>3} | {'cond(VtV) raw':>14} {'cond(V)^2 raw':>14} | "
      f"{'cond(VtV) sc':>13} | {'relDiff raw':>11} {'relDiff sc':>11} | "
      f"{'res NE raw':>10} {'res QR raw':>10} {'res NE sc':>10} {'res QR sc':>10}")

d11 = []
for m in DEGREES:
    row = {"m": m}
    for name, t in [("raw", years), ("sc", tau)]:
        V = vandermonde(t, m)
        # 조건수: 과제 5절에서 허용된 np.linalg.cond를 참조용으로만 사용
        row[f"condVtV_{name}"] = np.linalg.cond(V.T @ V)
        row[f"condV2_{name}"] = np.linalg.cond(V) ** 2

        c_ne = solve_or_nan(least_squares_normal, V, pop)
        c_qr = solve_or_nan(least_squares_householder, V, pop)

        # 계수의 상대 차이 ||c_NE - c_QR|| / ||c_QR||
        row[f"rel_{name}"] = np.linalg.norm(c_ne - c_qr) / np.linalg.norm(c_qr)
        # 잔차 노름 ||V c - y||
        row[f"resNE_{name}"] = np.linalg.norm(V @ c_ne - pop)
        row[f"resQR_{name}"] = np.linalg.norm(V @ c_qr - pop)
    d11.append(row)
    print(f"{m:>3} | {row['condVtV_raw']:14.2e} {row['condV2_raw']:14.2e} | "
          f"{row['condVtV_sc']:13.2e} | {row['rel_raw']:11.2e} {row['rel_sc']:11.2e} | "
          f"{row['resNE_raw']:10.3e} {row['resQR_raw']:10.3e} "
          f"{row['resNE_sc']:10.3e} {row['resQR_sc']:10.3e}")

print("* double 정밀도의 기계 엡실론은 약 2.2e-16 이므로, cond(V^T V)가 1e16 근처를 넘으면")
print("  정규방정식의 계수는 유효숫자를 모두 잃는다 (relDiff가 1 근처 이상). ")
print("* 조건수 자체도 double로 계산하므로 1e16을 크게 넘는 값은 '매우 크다'는 뜻일 뿐 정확한 값이 아니다.")
print("  (그래서 cond(V^T V) 직접 계산값과 cond(V)^2가 m >= 3에서 서로 다르게 나온다.)")

# D11 그림: 조건수와 상대 차이 (같은 단위끼리만 한 축에)
ms = np.array(list(DEGREES))
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
ax[0].semilogy(ms, [r["condV2_raw"] for r in d11], "o-", label="raw years")
ax[0].semilogy(ms, [r["condV2_sc"] for r in d11], "s-", label="scaled $\\tau$")
ax[0].axhline(1 / np.finfo(float).eps, color="gray", ls="--", lw=1)
ax[0].text(1, 1.5 / np.finfo(float).eps, "1/eps", color="gray")
ax[0].set_xlabel("degree m")
ax[0].set_ylabel("cond$_2(V)^2$ = cond$_2(V^TV)$")
ax[0].set_title("Conditioning")
ax[0].legend()

ax[1].semilogy(ms, [r["rel_raw"] for r in d11], "o-", label="raw years")
ax[1].semilogy(ms, [r["rel_sc"] for r in d11], "s-", label="scaled $\\tau$")
ax[1].axhline(1.0, color="gray", ls="--", lw=1)
ax[1].set_xlabel("degree m")
ax[1].set_ylabel("$\\|c_{NE}-c_{QR}\\| / \\|c_{QR}\\|$")
ax[1].set_title("NE vs QR coefficients")
ax[1].legend()
fig.tight_layout()
fig.savefig(os.path.join(FIG_DIR, "d11_conditioning.png"), dpi=200)
plt.show()


# ===============================================================
# D12: 차수 선택 (스케일한 연도 + QR 사용)
# ===============================================================
print()
print("=" * 78)
print("D12  학습 잔차, LOOCV, 2020/2030 외삽 (scaled tau, Householder QR)")
print("=" * 78)
print(f"{'m':>3} | {'||Vc-y||':>10} {'train RMS':>10} | {'LOOCV(MSE)':>11} {'LOOCV RMS':>10} | "
      f"{'2020 pred':>10} {'|err|':>9} | {'2030 pred':>10}")

d12 = []
N = len(years)
for m in DEGREES:
    V = vandermonde(tau, m)
    c = least_squares_householder(V, pop)
    res = np.linalg.norm(V @ c - pop)
    cv = loocv(tau, pop, m, method="qr")           # D7의 LOOCV (평균제곱오차)
    p2020 = vandermonde(scale([2020]), m)[0] @ c
    p2030 = vandermonde(scale([2030]), m)[0] @ c
    d12.append({"m": m, "c": c, "res": res, "cv": cv, "p2020": p2020, "p2030": p2030})
    print(f"{m:>3} | {res:10.3f} {res / np.sqrt(N):10.3f} | {cv:11.3f} {np.sqrt(cv):10.3f} | "
          f"{p2020:10.3f} {abs(p2020 - POP_2020):9.3f} | {p2030:10.3f}")

best = min(d12, key=lambda r: r["cv"])
print(f"\nLOOCV 최소 차수: m = {best['m']}  "
      f"(2020 예측 {best['p2020']:.3f}, 실제 {POP_2020}, 오차 {abs(best['p2020'] - POP_2020):.3f})")

# D12 그림 1: 학습 RMS vs LOOCV RMS (둘 다 '백만 명' 단위라 한 축에 그림)
fig, ax = plt.subplots(figsize=(5.5, 4))
ax.semilogy(ms, [r["res"] / np.sqrt(N) for r in d12], "o-",
            label="training RMS  $\\|Vc-y\\|/\\sqrt{N}$")
ax.semilogy(ms, [np.sqrt(r["cv"]) for r in d12], "s-", label="LOOCV RMS")
ax.axvline(best["m"], color="gray", ls="--", lw=1)
ax.set_xlabel("degree m")
ax.set_ylabel("error (millions)")
ax.set_title("Training vs LOOCV error")
ax.legend()
fig.tight_layout()
fig.savefig(os.path.join(FIG_DIR, "d12_loocv.png"), dpi=200)
plt.show()

# D12 그림 2: 몇 개 차수의 피팅 곡선을 2030년까지 연장 (과적합 -> 외삽 폭주)
show = sorted({1, best["m"], 8, 11})
tt = np.linspace(1790, 2030, 1000)                  # 1000점 격자
fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(years, pop, "ko", ms=4, label="data 1790-2010")
ax.plot([2020], [POP_2020], "r*", ms=12, label="held-out 2020")
for m in show:
    c = d12[m - 1]["c"]
    ax.plot(tt, vandermonde(scale(tt), m) @ c, lw=1.5, label=f"m = {m}")
ax.axvspan(2010, 2030, color="gray", alpha=0.12)
ax.set_ylim(-50, 450)
ax.set_xlabel("year")
ax.set_ylabel("population (millions)")
ax.set_title("Polynomial fits extrapolated to 2030")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(FIG_DIR, "d12_extrapolation.png"), dpi=200)
plt.show()
