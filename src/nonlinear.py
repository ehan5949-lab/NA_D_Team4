# D8: Gauss-Newton with Step Halving
# 비선형 최소제곱 담당

# 요구사항 : 가우스 뉴턴 해석적 야코비안, 보폭 반감 구현, 반복당 잔차제곱합 이력 반환, 참값 아는 합성데이터로 검증


import numpy as np


# --------------------------------------------------
# 1. Householder QR Least Squares 
# (매 반복마다 선형화 된 정규방정식(J^tJ델타=-J^tr) 쓰면 조건수 제곱으로 반올림 오차 폭발) 
# 대신 수치적으로 안정한 하우스홀더로 최소제곱합 계산)
# --------------------------------------------------

                                                                        # 목적) 과결정(식개수>미지수)의 오차 제곱합을 최소화하는 연립방정식 해c 구하기
def householder_lstsq(A, b): # min ||Ax - b||_2 풀기 (최소제곱)  
    A = np.array(A, dtype=float)#A를 실수형 행렬로 변환 (복사본)        # 입력받은 리스트or정수배열을 64비트 부동소수점 새 배열로 복사.
    b = np.array(b, dtype=float)#b를 실수형 벡터로 변환 (복사본)        # 함수 안에서 A랑 b의 원소를 직접 덮어쓰며 변형하므로 원본 데이터 훼손되지 않도록 복사본.
    m, n = A.shape #A의 크기를 저장                                     # A 행(m:데이터)개수, 열(n:파라미터)개수를 언패킹해서 저장
    for k in range(n): #순서대로 열 부터 처리                           # 상삼각행렬R 만들기(0번째 열부터 n-1열까지 순서대로 아래쪽 원소들을 0으로 지우기)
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
# 이동 방향 델타 계산 후 발산 방지를 위해 스텝 반감법 적용& SSE 이력 기록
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
# D13,14 모델의 예측값, 잔차r, 해석적 야코비안 행렬(J) 정의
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
# 손으로 미분해 짠 해석적 야코비안 J가 중앙 차부 수치 미분과 일치하는지 (10^-10 이하) 검증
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
# 참값을 아는 데이터와 나쁜 초기값 조건에서 수렴성과 발산 억제 효과 입증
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

# ==============================================================================
# [D8 실행 결과 및 교차검증 정리]
# 검증자 : 김예지
# ==============================================================================
# 1. 실행 결과 (난수 시드 0, 합성 데이터 기준)
#
#    [검증 1] Householder QR vs NumPy lstsq
#    - 최대 절댓값 차이 : 2.22e-16
#
#    [검증 2] Michaelis-Menten 모델
#    - 참값 (Vmax, Km) : (200.0, 0.08)
#    - Jacobian 최대 오차 : 1.49e-07
#    - 잡음 없는 데이터 추정값 : (200.0, 0.08)
#    - 최종 SSE : 0.0
#    - 반복 횟수 : 7회
#    - 수렴 여부 : True
#
#    [검증 3] Step Halving 적용 여부 비교
#    - 초기값 : (100.0, 1.0)
#    - Halving 적용 : 최종 SSE = 183.756, 8회 반복, 수렴 성공
#    - Halving 미적용 : 최종 SSE = 6.68e+76, 30회 반복, 수렴 실패
#
#    [검증 4] Logistic 모델
#    - 참값 (K, r, t0) : (480.0, 0.021, 1985.0)
#    - Jacobian 최대 오차 : 8.53e-06
#    - 잡음 없는 데이터 추정값 : (480.0, 0.021, 1985.0)
#    - 최종 SSE : 2.43e-26
#    - 반복 횟수 : 5회
#    - 수렴 여부 : True
#
#
# 2. 결과 확인
#
#    - 직접 구현한 Householder QR과 NumPy의 lstsq 결과를 비교했을 때
#      최대 차이가 2.22e-16으로 나타나 최소제곱 계산이 정확함을 확인함.
#
#    - Michaelis-Menten 모델에서 참값 (200.0, 0.08)로 생성한
#      잡음 없는 데이터를 사용한 결과, 7회 반복 후 참값을 복원함.
#      최종 SSE가 0으로 계산되어 정상적으로 수렴함을 확인함.
#
#    - Logistic 모델에서도 참값 (480.0, 0.021, 1985.0)로
#      생성한 데이터를 사용했을 때, 5회 반복 후 참값을 복원함.
#      최종 SSE는 2.43e-26으로 매우 작게 나타남.
#
#    - 해석적 Jacobian과 중앙 차분법으로 계산한 수치 Jacobian을
#      비교한 결과, 두 모델 모두 작은 차이를 보여
#      편미분 공식이 올바르게 구현되었음을 확인함.
#
#    - Step Halving을 적용하면 SSE가 감소하면서 정상적으로 수렴하지만,
#      적용하지 않으면 해당 초기값에서 발산하는 결과가 나타남.
#      이를 통해 Step Halving이 수렴 안정성을 개선함을 확인함.
#
#
# 3. 구현 및 검증 포인트
#
#    - Householder QR (householder_lstsq):
#      반사 행렬을 이용하여 상삼각행렬 R을 만든 뒤,
#      후진 대입으로 최소제곱 해를 계산함.
#      NumPy의 lstsq는 직접 계산에 사용하지 않고 비교 기준으로만 사용함.
#
#    - Gauss-Newton (gauss_newton):
#      Jacobian을 이용하여 매 반복마다 최소제곱 문제를 풀고,
#      매개변수를 갱신하여 잔차 제곱합(SSE)을 최소화함.
#
#    - Step Halving:
#      새로운 매개변수에서 SSE가 감소하지 않으면
#      스텝 크기를 절반씩 줄여 개선되는 지점을 탐색함.
#
#    - Jacobian 검증 (jacobian_error):
#      해석적으로 계산한 Jacobian을 중앙 차분법의
#      수치미분 결과와 비교하여 정확도를 확인함.
#
#    - 합성 데이터 검증:
#      참값을 알고 있는 Michaelis-Menten과 Logistic 모델로
#      데이터를 생성한 뒤, 추정 결과가 참값에 수렴하는지 확인함.
#      잡음이 있는 데이터에서는 참값과 차이가 발생할 수 있으며,
#      SSE 감소와 정상 수렴 여부를 함께 확인함.
#
#
# 4. 추가 확인 사항
#
#    - np.linalg.norm()은 과제의 허용 라이브러리 규칙에 맞게
#      직접 노름을 계산하는 방식으로 교체하는 것이 안전함.
#
#    - QR 계산에서 행렬의 열이 선형종속인 경우에 대한
#      예외 처리를 추가하면 코드의 안정성을 높일 수 있음.
#
# ==============================================================================
