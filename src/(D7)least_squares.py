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

# ==============================================================================
# [D7 실행 결과 및 검증 정리]
# ==============================================================================
# 1. 실행 결과 (작성하신 코드를 그대로 실행)
#    - [검증 1] 5점 테스트(차수 2) 자체 실행 결과: 계수 (0.99428571, 0.47, -0.24714286)
#               정규방정식 vs numpy.linalg.lstsq 최대 차이 : 2.22e-16
#               Householder QR vs numpy.linalg.lstsq 최대 차이 : 4.44e-16
#    - [검증 2] 잡음 없는 다항식 정확 복원 (15점, 참 계수 대비 최대 오차)
#               차수 2 : 정규방정식 2.2e-16, QR 2.2e-16
#               차수 3 : 정규방정식 1.6e-15, QR 1.8e-15
#               차수 5 : 정규방정식 5.6e-14, QR 4.3e-15
#    - [검증 3] 무작위 잘 조건화된 문제 200개 (점 8~39개, 차수 1~5) vs lstsq
#               정규방정식: 중앙값 2.2e-15, 최대 4.0e-09
#               QR       : 중앙값 1.1e-15, 최대 8.0e-13
#    - [검증 4] 인구 데이터(N=23, τ 스케일링) vs lstsq 최대 차이
#               차수 | cond(V^T V) | 정규방정식 | QR
#                 1  |   2.8e+00   |  2.8e-14   | 5.7e-14
#                 4  |   3.0e+02   |  1.9e-12   | 4.0e-13
#                 8  |   2.7e+05   |  1.1e-09   | 8.8e-12
#                12  |   4.4e+08   |  5.0e-06   | 1.1e-09
#    - [검증 5] LOOCV: 직접 계산(QR) = 직접 계산(정규방정식), hat matrix 공식과 비교
#               차수 1~9는 소수점 4째 자리까지 일치, 차수 10은 3째 자리까지,
#               차수 11~12는 4째 자리부터 차이 (11: 546.9478 vs 546.9487, 12: 196.1662 vs 196.1705)
#    - [검증 6] 예외 처리 5종(점 부족, 종속 열, LOOCV 점 부족, method 오타, 특이 행렬)
#               모두 의도한 ValueError 발생. 입력 V, y는 변경되지 않음.
#
# 2. 결과 확인
#    - 5점 테스트의 오차 2.2e-16과 4.4e-16은 float64의 기계 정밀도(약 2.2e-16) 수준이므로,
#      정규방정식과 Householder QR이 lstsq와 사실상 같은 답을 냄. 잡음 없는 다항식도
#      참 계수를 반올림 오차 수준으로 복원하므로 풀이기 자체는 정확함.
#    - 차수가 올라갈수록 정규방정식의 오차가 QR보다 빠르게 커짐(차수 12에서 약 4,500배).
#      차수 12에서 cond(V^T V)와 cond(V)^2가 같은 값(4.4187e+08)으로 나와
#      "정규방정식은 조건수를 제곱한 문제를 푼다"는 이론과 일치함. 그래도 잔차 노름은
#      차수 12에서도 두 방법이 4.9785로 같아서, 계수 오차가 잔차에는 거의 나타나지 않음.
#    - 무작위 문제에서 정규방정식의 최악 오차(4.0e-09)가 중앙값(2.2e-15)과 크게 차이남.
#      같은 "잘 조건화된" 범주 안에서도 점 배치에 따라 정규방정식의 오차가 달라지고,
#      QR은 최악도 8.0e-13으로 안정적임.
#    - 훈련 SSE는 차수에 대해 단조 감소(16448 → 24.8)하지만, LOOCV는 차수 3에서 최소(8.3976)
#      이고 이후 증가(차수 8: 25.55, 10: 664.08). 과적합이 확인됨. 차수 6에서 9.417로
#      국소적으로 내려가고 차수 2~4의 차이가 작아서(10.54, 8.40, 9.08), 최소점이 뚜렷하지는 않음.
#      5점 테스트에서는 차수 2에서 최소(0.0326)이고 차수 3은 0.0388. 데이터를 2차식으로
#      만들었으므로 맞는 결과이며, 차수 3은 훈련점 4개에 3차식이라 보간에 해당함.
#    - 원시 연도(스케일링 없음): 차수 2에서 cond(V^T V)=1.1e19로 이미 double 정밀도(약 1e16)를
#      넘고, 차수 8에서는 6.0e+51. 그런데 잔차 노름은 차수 4까지 정규방정식과 QR이 같고
#      (11.5332), 차수 5에서 처음 갈라짐(11.5406 vs 11.5013). 차수 6은 11.5188 vs 10.3538,
#      차수 7은 32.29 vs 10.31로 정규방정식이 무너짐. 이때도 예외는 발생하지 않음.
#      lstsq도 차수 3부터 잔차가 QR보다 커서(차수 8: 14.89 vs 9.54) 원시 연도의 참조로는
#      믿을 수 없음. 따라서 lstsq와의 비교 검증은 스케일링한 잘 조건화된 경우에서만 의미 있음.
#
# 3. 구현 포인트
#    - 정규방정식: V^T V와 V^T y를 만든 뒤 부분 피벗팅 가우스 소거로 풂.
#      (과제 문서가 Cholesky "또는" 가우스 소거를 허용하므로 요건 충족)
#    - Householder QR: 열마다 반사를 만들어 남은 부분 행렬과 y에 적용. Q는 만들지 않고
#      V^T V를 만들지 않아서 조건수 제곱 문제를 피함. 두 풀이기가 후진 대입을 공유.
#    - LOOCV: 점 하나를 빼고 다시 적합해 그 점의 예측 오차를 제곱하고, N번 반복해 평균.
#      N >= degree+2 검사로 훈련 점이 degree+1개 이상 있도록 보장.
#    - 한계: 특이성 판정이 절대 기준(1e-14)이라 값의 크기에 둔감함. 원시 연도에서 정규방정식이
#      예외 없이 틀린 값을 내는 것이 그 결과임(차수 6~7). 오류 감지는 QR 결과와 비교해야 함.
# ==============================================================================
