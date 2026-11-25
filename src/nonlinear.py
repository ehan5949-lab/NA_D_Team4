# D8: Gauss-Newton with Step Halving
# 비선형 최소제곱 담당
# 2026.11.25


import numpy as np


# --------------------------------------------------
# 1. Householder QR Least Squares
# --------------------------------------------------

def householder_lstsq(A, b): # min ||Ax - b||_2 풀기 (최소제곱)
    A = np.array(A, dtype=float)#A를 실수형 행렬로 변환 (복사본)
    b = np.array(b, dtype=float)#b를 실수형 벡터로 변환 (복사본)
    m, n = A.shape #A의 크기를 저장
    for k in range(n): #순서대로 열 부터 처리
        x = A[k:, k] #k번째 열에서 아직 처리하지 않은 아랫부분
        nx = np.linalg.norm(x) #벡터 크기 계산
        if nx == 0.0: #만약 벡터가 0이면
            continue #무시함
        v = x.copy() #x의 복사본 생성
        v[0] += (1.0 if x[0] >= 0 else -1.0) * nx #반사 벡터 v = x + sign(x1)||x|| e1 (부호는 소거 방지용)
        beta = 2.0 / (v @ v) #계수 (H = I - beta v v^T)
        A[k:, k:] -= beta * np.outer(v, v @ A[k:, k:]) #A에 반사 적용 -> 상삼각행렬 R로 변환
        b[k:] -= beta * v * (v @ b[k:]) #b에도 A처럼 적용 (Q^T b, Q는 만들지 않음)
    c = np.zeros(n) #해 저장 벡터. 일단 비우기
    for i in range(n - 1, -1, -1): #역순계산 (후진 대입)
        c[i] = (
            b[i] - A[i, i+1:] @ c[i+1:] #연립방정식 R c = (Q^T b) 풀기
        ) / A[i, i]
    return c


# --------------------------------------------------
# 2. Gauss-Newton with Step Halving
# --------------------------------------------------
# halving=True  : SSE가 줄어들 때까지 보폭 t를 절반씩 줄임 (step halving)
# halving=False : 보폭 줄이지 않고 항상 전체 스텝(t=1)을 받아들임 (순수 Gauss-Newton)
# 반환: p(최종 파라미터), history(SSE 이력), converged(정상 수렴 여부)

def gauss_newton(res, jac, p0, args=(), maxit=100,
                 tol=1e-10, max_halve=30, halving=True):
    p = np.array(p0, dtype=float) #배열 저장
    r = res(p, *args) #잔차벡터
    sse = r @ r #잔차 제곱합 (노름의 제곱)
    history = [sse] #sse저장
    converged = False #수렴 여부 (처음에는 False)
    for i in range(maxit):
        # Calculate Jacobian
        J = jac(p, *args)
        # Calculate Gauss-Newton step using QR
        delta = householder_lstsq(J, -r)
        if not np.all(np.isfinite(delta)): #스텝이 nan/inf이면 중단
            break
        # Step Halving
        t = 1.0 #스텝 비율(보폭)
        if halving:
            for j in range(max_halve + 1):
                p_new = p + t * delta
                r_new = res(p_new, *args)
                sse_new = r_new @ r_new
                if np.isfinite(sse_new) and sse_new < sse: #SSE가 유효하고 기존 SSE보다 작으면 종료
                    break
                t = t / 2 #그게 아니면 보폭을 절반으로 줄임 (STEP HALVING)
            else: #max_halve번 줄여도 SSE가 안 줄어든 경우 -> 더 이상 개선 불가
                converged = np.linalg.norm(delta) < 1e-6 * (np.linalg.norm(p) + 1e-6) #스텝이 작으면 최솟값 도달로 봄
                break
        else: #halving 없음: 전체 스텝을 그대로 사용
            p_new = p + delta
            r_new = res(p_new, *args)
            sse_new = r_new @ r_new
        # Update parameters
        p = p_new
        r = r_new
        sse = sse_new
        history.append(sse)
        if not np.isfinite(sse): #SSE가 nan/inf이면 발산 -> 중단
            break
        # Check convergence
        if np.linalg.norm(t * delta) < tol * (np.linalg.norm(p) + tol):
            converged = True
            break
    return p, history, converged


# --------------------------------------------------
# 3. Models: Residual and Analytic Jacobian
# --------------------------------------------------

# Michaelis-Menten Model 모델

def mm_model(p, s):
    return p[0] * s / (p[1] + s)
def mm_res(p, s, v):
    return mm_model(p, s) - v
def mm_jac(p, s, v):
    Vmax, Km = p
    J1 = s / (Km + s)
    J2 = -Vmax * s / (Km + s)**2
    return np.column_stack((J1, J2))
# Logistic Model 모델
def logi_model(p, t):
    K, r, t0 = p
    return K / (1 + np.exp(-r * (t - t0)))
def logi_res(p, t, P):
    return logi_model(p, t) - P
def logi_jac(p, t, P):
    K, r, t0 = p
    M = logi_model(p, t)
    c = M * (K - M) / K
    J1 = M / K
    J2 = (t - t0) * c
    J3 = -r * c
    return np.column_stack((J1, J2, J3))


# --------------------------------------------------
# 4. Jacobian Error
# --------------------------------------------------

def jacobian_error(res, jac, p, args, h=1e-6):
    p = np.array(p, dtype=float) #p를 실수형 배열로 변환
    J = jac(p, *args) #야코비안 계산
    J_num = np.zeros(J.shape)
    for j in range(len(p)): #매개변수에 대한 미분
        e = np.zeros(len(p)) #값이 0인 벡터 생성
        e[j] = h
        J_num[:, j] = (
            res(p + e, *args) - res(p - e, *args)
        ) / (2 * h) #중앙 차분법을 이용한 편미분
    return np.max(np.abs(J - J_num))


# --------------------------------------------------
# 5. 합성 데이터 검증 (참값을 알고 있는 데이터로 확인)
# --------------------------------------------------

if __name__ == "__main__":

    rng = np.random.default_rng(0) #난수 시드 고정 (재현성)

    # (0) 직접 만든 Householder QR vs numpy.linalg.lstsq (참조용 비교)
    A = rng.normal(size=(30, 4))
    b = rng.normal(size=30)
    c_own = householder_lstsq(A, b)
    c_ref = np.linalg.lstsq(A, b, rcond=None)[0] #참조용
    print("=== (0) QR vs numpy.linalg.lstsq (참조용) ===")
    print("최대 차이:", np.max(np.abs(c_own - c_ref)))

    # (1) Michaelis-Menten 합성 데이터
    s = np.array([0.02, 0.02, 0.06, 0.06, 0.11, 0.11,
                  0.22, 0.22, 0.56, 0.56, 1.10, 1.10])
    p_true = np.array([200.0, 0.08]) #참값 (Vmax, Km)
    v_clean = mm_model(p_true, s) #잡음 없는 데이터
    v_noisy = v_clean + 5.0 * rng.normal(size=s.size) #잡음 있는 데이터 (sigma=5)

    print("\n=== (1) Michaelis-Menten, 참값:", p_true, "===")
    print("Jacobian 오차:", jacobian_error(mm_res, mm_jac, [180.0, 0.05], (s, v_clean)))

    p, h, ok = gauss_newton(mm_res, mm_jac, [100.0, 1.0], (s, v_clean))
    print("잡음 없음 :", p, "| 최종 SSE = %.2e" % h[-1], "| 반복", len(h) - 1, "| 수렴", ok)
    print("  참값과의 오차:", np.abs(p - p_true))

    p, h, ok = gauss_newton(mm_res, mm_jac, [100.0, 1.0], (s, v_noisy))
    print("잡음 있음 :", p, "| 최종 SSE = %.3f" % h[-1], "| 반복", len(h) - 1, "| 수렴", ok)
    print("  SSE 이력:", ["%.3g" % x for x in h])

    # (2) 나쁜 시작점 (100, 1): step halving 유무 비교
    print("\n--- 나쁜 시작점 (100, 1): halving 있음 vs 없음 ---")
    pA, hA, okA = gauss_newton(mm_res, mm_jac, [100.0, 1.0], (s, v_noisy), halving=True)
    pB, hB, okB = gauss_newton(mm_res, mm_jac, [100.0, 1.0], (s, v_noisy), halving=False, maxit=30)
    print("halving 있음:", pA, "| 최종 SSE = %.3f" % hA[-1], "| 반복", len(hA) - 1, "| 수렴", okA)
    print("halving 없음:", pB, "| 최종 SSE = %.3g" % hB[-1], "| 반복", len(hB) - 1, "| 수렴", okB)
    print("  halving 없음 SSE 이력(앞 8개):", ["%.3g" % x for x in hB[:8]])

    # (3) Logistic 합성 데이터
    t = np.arange(1790, 2011, 10).astype(float)
    q_true = np.array([480.0, 0.021, 1985.0]) #참값 (K, r, t0)
    P_clean = logi_model(q_true, t)
    P_noisy = P_clean + 1.0 * rng.normal(size=t.size)

    print("\n=== (3) Logistic, 참값:", q_true, "===")
    print("Jacobian 오차:", jacobian_error(logi_res, logi_jac, [400.0, 0.02, 1980.0], (t, P_clean)))

    q, h, ok = gauss_newton(logi_res, logi_jac, [400.0, 0.02, 1980.0], (t, P_clean))
    print("잡음 없음 :", q, "| 최종 SSE = %.2e" % h[-1], "| 반복", len(h) - 1, "| 수렴", ok)
    print("  참값과의 오차:", np.abs(q - q_true))

    q, h, ok = gauss_newton(logi_res, logi_jac, [400.0, 0.02, 1980.0], (t, P_noisy))
    print("잡음 있음 :", q, "| 최종 SSE = %.3f" % h[-1], "| 반복", len(h) - 1, "| 수렴", ok)
    print("  (잡음이 있으면 최소제곱 해가 참값과 조금 다른 것이 정상)")
