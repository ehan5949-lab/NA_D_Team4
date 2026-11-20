# D8: Gauss-Newton with step halving (D8 비선형 최소제곱 담당)
#2-261118 테스트
#3...

# 1. Householder QR least squares: min_c ||A c - b||_2  (own code)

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
    c = np.zeros(n)
    for i in range(n - 1, -1, -1):                    
        c[i] = (b[i] - A[i, i + 1:] @ c[i + 1:]) / A[i, i]
    return c
 
 

# 2. Gauss-Newton with step halving

def gauss_newton(res, jac, p0, args=(), maxit=100, tol=1e-10,
                 halving=True, max_halve=30):
    """
    Returns (p, history, info).
    history : list of sums of squares, history[0] = SSE(p0).
    info    : dict(converged, iters, steps) ; steps = accepted step lengths t per iteration.
    """
    p = np.array(p0, dtype=float)
    with np.errstate(all="ignore"):
        r = res(p, *args)
        sse = float(r @ r)
        hist = [sse]
        steps = []
        converged = False
        for _ in range(maxit):
            J = jac(p, *args)
            # column scaling (K ~ 100s, r ~ 0.01s): solve for scaled unknowns, then undo
            d = np.linalg.norm(J, axis=0)
            d[d == 0] = 1.0
            delta = householder_lstsq(J / d, -r) / d     # min ||r + J delta||
            if not np.all(np.isfinite(delta)):
                break
 
            t = 1.0
            accepted = False
            for _ in range(max_halve + 1):
                p_new = p + t * delta
                r_new = res(p_new, *args)
                sse_new = float(r_new @ r_new)
                if not halving:                          # plain GN: always take the full step
                    accepted = True
                    break
                if np.isfinite(sse_new) and sse_new < sse:
                    accepted = True
                    break
                t /= 2.0
 
            if not accepted:                             # no decrease found: at a minimum (or stuck)
                converged = np.linalg.norm(delta) < 1e-6 * (np.linalg.norm(p) + 1e-6)
                break
 
            small = np.linalg.norm(t * delta) < tol * (np.linalg.norm(p) + tol)
            p, r, sse = p_new, r_new, sse_new
            hist.append(sse)
            steps.append(t)
            if not np.isfinite(sse):
                break
            if small:
                converged = True
                break
    return p, hist, dict(converged=converged, iters=len(hist) - 1, steps=steps)

  #완성코드본아닙니다. 내용이 많아서 일단 중간까지 작성하고 이어서 올릴게요 가우스뉴턴하고 qr분해 먼저 올립니다.
