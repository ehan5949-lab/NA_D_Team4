
# D8: Gauss-Newton with Step Halving
# 비선형 최소제곱 담당
# 2026.11.23


import numpy as np


# --------------------------------------------------
# 1. Householder QR Least Squares
# --------------------------------------------------

def householder_lstsq(A, b): # Ax=b 풀기
    A = np.array(A, dtype=float)#A를 실수형 행렬로 변환
    b = np.array(b, dtype=float)#b를 실수형 벡터로 변환
    m, n = A.shape #A의 크기를 저장
    for k in range(n): #순서대로 열 부터 처리
        x = A[k:, k] #열에서 선택하지 않은 부분의
        nx = np.linalg.norm(x) #벡터 크기 계산
        if nx == 0.0: #만약 벡터가 0이면
            continue #무시함
        v = x.copy()
        v[0] += (1.0 if x[0] >= 0 else -1.0) * nx #복사 + 붙여넣기로 복사본 생성
        beta = 2.0 / (v @ v) #계수
        A[k:, k:] -= beta * np.outer(v, v @ A[k:, k:]) #A를 상삼각행렬 변환
        b[k:] -= beta * v * (v @ b[k:]) #b에도 A처럼 적용
    c = np.zeros(n) #해 저장 벡터 . 일단 비우기
    for i in range(n - 1, -1, -1): #역순계산
        c[i] = (
            b[i] - A[i, i+1:] @ c[i+1:] #연립장정식 풀기
        ) / A[i, i] 
    return c
# --------------------------------------------------
# 2. Gauss-Newton with Step Halving
# --------------------------------------------------
def gauss_newton(res, jac, p0, args=(), maxit=100, 
                 tol=1e-10, max_halve=30):
    p = np.array(p0, dtype=float) #배열 저장
    r = res(p, *args) #잔차벡터
    sse = r @ r #벡터크기
    history = [sse] #sse저장
    for i in range(maxit):
        # Calculate Jacobian
        J = jac(p, *args)
        # Calculate Gauss-Newton step using QR
        delta = householder_lstsq(J, -r)
      # Step Halving
        t = 1.0 #민감도 설정
        for j in range(max_halve + 1):

            p_new = p + t * delta
            r_new = res(p_new, *args)
            sse_new = r_new @ r_new
            if np.isfinite(sse_new) and sse_new < sse: #SSE가 유효하고 기존 SSE보다 적으면 종료
                break
            t = t / 2 #그게 아니면 민감도를 줄임 (가우스 뉴턴의 핵심) STEP HAVING
        else:
            break
        # Update parameters
        p = p_new
        r = r_new
        sse = sse_new
        history.append(sse)
        # Check convergence
        if np.linalg.norm(t * delta) < tol * (np.linalg.norm(p) + tol):
            break
    return p, history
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
    J = jac(p, *args) #야코비안 계산
    J_num = np.zeros(J.shape)
    for j in range(len(p)): #매개변수에 대한 미분
        e = np.zeros(len(p)) #값이 0인 벡터 생성
        e[j] = h
        J_num[:, j] = (
            res(p + e, *args) - res(p - e, *args)
        ) / (2 * h) #중앙 차분법을 이용한 편미분
    return np.max(np.abs(J - J_num))


#LaTex D4 아직 수정중 미완

\documentclass[a4paper, 10pt]{article}
\usepackage{amsmath}

\begin{document}

\section{Gauss-Newton Method: Linearized Least Squares Step}

% 1. 비선형 목적 함수 정의
% 잔차 벡터 r(p)의 제곱 합을 최소화하는 파라미터 변화량 d를 찾습니다.
\begin{equation}
\min_{\mathbf{d}} S(\mathbf{p} + \mathbf{d}) = \min_{\mathbf{d}} \frac{1}{2} \|\mathbf{r}(\mathbf{p} + \mathbf{d})\|^2
\end{equation}

% 2. 1차 테일러 급수 선형화
% 파라미터 p에 작은 변화량 d를 더했을 때의 잔차를 야코비 행렬 J(p)를 이용해 선형화합니다.
\begin{equation}
\mathbf{r}(\mathbf{p} + \mathbf{d}) \approx \mathbf{r

