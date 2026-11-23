
# D8: Gauss-Newton with Step Halving
# 비선형 최소제곱 담당
# 2026.11.23


import numpy as np


# --------------------------------------------------
# 1. Householder QR Least Squares
# --------------------------------------------------

def householder_lstsq(A, b):
    A = np.array(A, dtype=float)
    b = np.array(b, dtype=float)
    m, n = A.shape
    for k in range(n):
        x = A[k:, k]
        nx = np.linalg.norm(x)
        if nx == 0.0:
            continue
        v = x.copy()
        v[0] += (1.0 if x[0] >= 0 else -1.0) * nx
        beta = 2.0 / (v @ v)
        A[k:, k:] -= beta * np.outer(v, v @ A[k:, k:])
        b[k:] -= beta * v * (v @ b[k:])
    # Back substitution
    c = np.zeros(n)
    for i in range(n - 1, -1, -1):
        c[i] = (
            b[i] - A[i, i+1:] @ c[i+1:]
        ) / A[i, i]
    return c
# --------------------------------------------------
# 2. Gauss-Newton with Step Halving
# --------------------------------------------------
def gauss_newton(res, jac, p0, args=(), maxit=100,
                 tol=1e-10, max_halve=30):
    p = np.array(p0, dtype=float)
    r = res(p, *args) #잔차벡터
    sse = r @ r #벡터크기
    history = [sse] #sse저
    for i in range(maxit):
        # Calculate Jacobian
        J = jac(p, *args)
        # Calculate Gauss-Newton step using QR
        delta = householder_lstsq(J, -r)
      # Step Halving
        t = 1.0
        for j in range(max_halve + 1):

            p_new = p + t * delta
            r_new = res(p_new, *args)
            sse_new = r_new @ r_new
            if np.isfinite(sse_new) and sse_new < sse:
                break
            t = t / 2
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

# Michaelis-Menten Model

def mm_model(p, s):
    return p[0] * s / (p[1] + s)
def mm_res(p, s, v):
    return mm_model(p, s) - v
def mm_jac(p, s, v):
    Vmax, Km = p
    J1 = s / (Km + s)
    J2 = -Vmax * s / (Km + s)**2
    return np.column_stack((J1, J2))
# Logistic Model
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
    J = jac(p, *args)
    J_num = np.zeros(J.shape)
    for j in range(len(p)):
        e = np.zeros(len(p))
        e[j] = h
        J_num[:, j] = (
            res(p + e, *args) - res(p - e, *args)
        ) / (2 * h)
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

