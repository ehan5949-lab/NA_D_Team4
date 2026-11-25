# D7: Normal equations, Householder QR, LOOCV (D7 선형 최소제곱 담당)
import numpy as np


# 1. Vandermonde 행렬 생성
def vandermonde(t, degree):
    t = np.asarray(t, dtype=float)

    return np.column_stack([
        t**k for k in range(degree + 1)
    ])


# 2. 후진 대입
def back_substitution(U, b):
    U = np.asarray(U, dtype=float)
    b = np.asarray(b, dtype=float)

    n = len(b)
    x = np.zeros(n)

    for i in range(n - 1, -1, -1):
        if abs(U[i, i]) < 1e-14:
            raise ValueError("Singular system")

        x[i] = (
            b[i] - np.dot(U[i, i+1:], x[i+1:])
        ) / U[i, i]

    return x


# 3. 가우스 소거법 (부분 피벗팅)
def gaussian_elimination(A, b):
    A = np.array(A, dtype=float, copy=True)
    b = np.array(b, dtype=float, copy=True)

    n = len(b)

    for k in range(n):

        pivot = k + np.argmax(np.abs(A[k:, k]))

        if abs(A[pivot, k]) < 1e-14:
            raise ValueError("Singular system")

        A[[k, pivot]] = A[[pivot, k]]
        b[[k, pivot]] = b[[pivot, k]]

        for i in range(k + 1, n):
            factor = A[i, k] / A[k, k]

            A[i, k:] -= factor * A[k, k:]
            b[i] -= factor * b[k]

    return back_substitution(A, b)


# 4. 정규방정식으로 최소제곱 해 계산
def least_squares_normal(V, y):

    A = V.T @ V
    b = V.T @ y

    return gaussian_elimination(A, b)


# 5. Householder QR로 최소제곱 해 계산
def least_squares_householder(V, y):

    R = np.array(V, dtype=float, copy=True)
    z = np.array(y, dtype=float, copy=True)

    n, p = R.shape

    if n < p:
        raise ValueError("Not enough data points")

    for k in range(p):

        x = R[k:, k].copy()
        norm_x = np.sqrt(np.dot(x, x))

        if norm_x < 1e-14:
            raise ValueError("Linearly dependent columns")

        sign = 1.0 if x[0] >= 0 else -1.0

        v = x.copy()
        v[0] += sign * norm_x

        beta = 2.0 / np.dot(v, v)

        R[k:, k:] -= beta * np.outer(
            v, v @ R[k:, k:]
        )

        z[k:] -= beta * v * np.dot(v, z[k:])

        R[k+1:, k] = 0.0

    return back_substitution(R[:p, :], z[:p])


# 6. LOOCV 오차 계산
def loocv(t, y, degree, method="qr"):

    t = np.asarray(t, dtype=float)
    y = np.asarray(y, dtype=float)

    N = len(t)

    if N != len(y) or N < degree + 2:
        raise ValueError("Not enough observations")

    if method == "qr":
        solver = least_squares_householder
    elif method == "normal":
        solver = least_squares_normal
    else:
        raise ValueError("Unknown method")

    errors_squared = []

    for i in range(N):

        keep = np.arange(N) != i

        V_train = vandermonde(t[keep], degree)

        c = solver(V_train, y[keep])

        V_test = vandermonde([t[i]], degree)

        predicted = np.dot(V_test[0], c)

        error = (y[i] - predicted)**2

        errors_squared.append(error)

    return float(np.mean(errors_squared))


# 7. 알고리즘 검증
if __name__ == "__main__":

    # 테스트 데이터
    t = np.array([-2, -1, 0, 1, 2], dtype=float)

    y = (
        1 + 0.5*t - 0.25*t**2
        + np.array([0.10, -0.05, 0.02, 0.01, -0.08])
    )

    degree = 2

    V = vandermonde(t, degree)

    # 직접 구현한 정규방정식
    c_normal = least_squares_normal(V, y)

    # 직접 구현한 Householder QR
    c_qr = least_squares_householder(V, y)

    # NumPy 검증용
    c_numpy = np.linalg.lstsq(
        V, y, rcond=None
    )[0]

    print("Normal Equations:", c_normal)
    print("Householder QR:", c_qr)
    print("NumPy lstsq:", c_numpy)

    print(
        "Normal Error:",
        np.max(np.abs(c_normal - c_numpy))
    )
    
    print(
        "QR Error:",
        np.max(np.abs(c_qr - c_numpy))
    )

    print("\nLOOCV Results")

    for m in [1, 2, 3]:
        error = loocv(t, y, m, method="qr")

        print(f"Degree {m}: {error:.8f}")
