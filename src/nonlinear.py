# D8: Gauss-Newton with step halving (D8 비선형 최소제곱 담당)
#2-261118 테스트
#3-20261122 오류수정

#1QR최소제


import numpy as np

def householder_lstsq(A, b):
    A = np.array(A, dtype=float)
    b = np.array(b, dtype=float)
    m, n = A.shape
    for k in range(n):
        x = A[k:, k]
        nx = np.linalg.norm(x) # ∥x∥= 루투 각 원소의 제곱의 합
        if nx == 0.0: # 열부분이 0이면 계산 종료
            continue
        v = x.copy()
        v[0] += (1.0 if x[0] >= 0 else -1.0) * nx     
        beta = 2.0 / (v @ v)
        A[k:, k:] -= beta * np.outer(v, v @ A[k:, k:]) 
        b[k:] -= beta * v * (v @ b[k:])                
    c = np.zeros(n)
    for i in range(n - 1, -1, -1):                    
        c[i] = (b[i] - A[i, i + 1:] @ c[i + 1:]) / A[i, i]
    return c
 

#2가우스뉴턴
def gauss_newton(res, jac, p0, args=(), maxit=100, tol=1e-10):

    p = np.array(p0, dtype=float)

    r = res(p, *args)
    sse = r @ r

    history = [sse]

    for i in range(maxit):

        J = jac(p, *args)

        # Gauss-Newton step
        delta = np.linalg.lstsq(J, -r, rcond=None)[0]

        # Step halving
        t = 1.0

        while t > 1e-8:

            p_new = p + t * delta
            r_new = res(p_new, *args)
            sse_new = r_new @ r_new

            if sse_new < sse:
                break

            t = t / 2

        # Stop if there is no improvement
        if t <= 1e-8:
            break

        # Update parameters
        p = p_new
        r = r_new
        sse = sse_new

        history.append(sse)

        # Convergence condition
        if np.linalg.norm(t * delta) < tol:
            break

    return p, history


#3야코비안
# Michaelis-Menten model
def mm_model(p, s):
    return p[0] * s / (p[1] + s)


def mm_res(p, s, v):
    return mm_model(p, s) - v


def mm_jac(p, s, v):
    Vmax, Km = p

    J1 = s / (Km + s)
    J2 = -Vmax * s / (Km + s)**2

    return np.column_stack((J1, J2))


# Logistic model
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

#4에러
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




 
 
