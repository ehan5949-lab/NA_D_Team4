# D8: Gauss-Newton with step halving (D8 비선형 최소제곱 담당)
#2-261118 테스트
#3-20261122 오류수정

# 1. Householder QR least squares: min_c ||A c - b||_2  (own code)


import numpy as np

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

  #완성코드본아닙니다. 내용이 많아서 일단 중간까지 작성하고 이어서 올릴게요 가우스뉴턴하고 qr분해 먼저 올립니다. + 이어서 올린건 아래에

#---------------------------------------------------------------
# 3. Models: residual and analytic Jacobian
# ---------------------------------------------------------------
def mm_model(p, s):
    return p[0] * s / (p[1] + s)
 
def mm_res(p, s, v):
    return mm_model(p, s) - v
 
def mm_jac(p, s, v):
    Vmax, Km = p
    return np.column_stack([s / (Km + s), -Vmax * s / (Km + s) ** 2])
 
def logi_model(p, t):
    K, r, t0 = p
    return K / (1.0 + np.exp(-r * (t - t0)))
 
def logi_res(p, t, P):
    return logi_model(p, t) - P
 
def logi_jac(p, t, P):
    K, r, t0 = p
    M = logi_model(p, t)
    c = M * (K - M) / K
    return np.column_stack([M / K, (t - t0) * c, -r * c])
 
 
def jacobian_error(res, jac, p, args, h=1e-6):
    """max |J_analytic - J_central_difference| (sanity check of the formulas)."""
    p = np.array(p, dtype=float)
    Jn = np.zeros((len(res(p, *args)), len(p)))
    for j in range(len(p)):
        e = np.zeros_like(p)
        e[j] = h * max(1.0, abs(p[j]))
        Jn[:, j] = (res(p + e, *args) - res(p - e, *args)) / (2 * e[j])
    return np.max(np.abs(Jn - jac(p, *args)))
 
 
# ---------------------------------------------------------------
# 4. Verification on synthetic data (known parameters)
# ---------------------------------------------------------------
def verify():
    rng = np.random.default_rng(0)                       # fixed seed
 
    print("=== (0) Householder QR vs numpy.linalg.lstsq (REFERENCE ONLY) ===")
    A = rng.normal(size=(30, 4)); b = rng.normal(size=30)
    c_own = householder_lstsq(A, b)
    c_ref = np.linalg.lstsq(A, b, rcond=None)[0]
    print("max |own - lstsq| =", np.max(np.abs(c_own - c_ref)))
 
    # ---- Michaelis-Menten ----
    s = np.array([0.02, 0.02, 0.06, 0.06, 0.11, 0.11,
                  0.22, 0.22, 0.56, 0.56, 1.10, 1.10])
    p_true = np.array([200.0, 0.08])
    print("\n=== (1) Michaelis-Menten, true p =", p_true, "===")
    print("Jacobian check (max abs diff):",
          jacobian_error(mm_res, mm_jac, [180.0, 0.05], (s, mm_model(p_true, s))))
 
    v0 = mm_model(p_true, s)                             # noise-free
    p, h, info = gauss_newton(mm_res, mm_jac, [100.0, 1.0], (s, v0))
    print("noise-free, start (100,1):", p, "| SSE_final = %.2e" % h[-1], "| iters", info["iters"])
    print("  -> error in p:", np.abs(p - p_true))
 
    sigma = 5.0
    v1 = v0 + sigma * rng.normal(size=s.size)            # noisy
    p, h, info = gauss_newton(mm_res, mm_jac, [100.0, 1.0], (s, v1))
    print("noisy (sigma=5):", p, "| SSE = %.2f" % h[-1], "| iters", info["iters"])
    ref = None
    try:  # labelled reference check against scipy (optional)
        from scipy.optimize import curve_fit
        ref, _ = curve_fit(lambda x, a, k: a * x / (k + x), s, v1, p0=[100, 1])
        print("  [reference] scipy curve_fit:", ref, "| max diff:", np.max(np.abs(p - ref)))
    except Exception:
        print("  [reference] scipy not available - skipped")
 
    print("\nSSE history (noisy, with halving):")
    print("  ", ["%.3g" % x for x in h])
 
    print("\n--- poor start (100,1): with vs without step halving ---")
    _, hA, iA = gauss_newton(mm_res, mm_jac, [100.0, 1.0], (s, v1), halving=True)
    _, hB, iB = gauss_newton(mm_res, mm_jac, [100.0, 1.0], (s, v1), halving=False, maxit=30)
    print("with halving   : final SSE = %.3f, iters = %d, converged = %s"
          % (hA[-1], iA["iters"], iA["converged"]))
    print("                 step lengths t:", iA["steps"])
    print("without halving: final SSE = %.3g, iters = %d, converged = %s"
          % (hB[-1], iB["iters"], iB["converged"]))
    print("                 SSE history:", ["%.3g" % x for x in hB[:8]])
 
    # ---- Logistic ----
    t = np.arange(1790, 2011, 10).astype(float)
    q_true = np.array([480.0, 0.021, 1985.0])
    print("\n=== (2) Logistic, true p =", q_true, "===")
    print("Jacobian check (max abs diff):",
          jacobian_error(logi_res, logi_jac, [400.0, 0.02, 1980.0], (t, logi_model(q_true, t))))
    P1 = logi_model(q_true, t) + 1.0 * rng.normal(size=t.size)
    q, h, info = gauss_newton(logi_res, logi_jac, [400.0, 0.02, 1980.0], (t, P1))
    print("noisy (sigma=1):", q, "| SSE = %.2f" % h[-1], "| iters", info["iters"],
          "| converged", info["converged"])
    print("  [note] with noise the estimate differs slightly from the true value; "
          "the noise-free case below must recover it exactly.")
    q0, h0, i0 = gauss_newton(logi_res, logi_jac, [400.0, 0.02, 1980.0],
                              (t, logi_model(q_true, t)))
    print("noise-free:", q0, "| SSE = %.2e" % h0[-1], "| error:", np.abs(q0 - q_true))
 
 
if __name__ == "__main__":
    verify()
 
