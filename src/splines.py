# D6: Cubic splines with Thomas solver (D6 스플라인 담당)
import numpy as np

# 목표 : 주어진 점 사이들을 매끈하게 잇는 구간별 3차 다항식(Cubic Spline) 만들기
# cubic_spline_coeffs (매끈하게 잇기 위한 연립방정식 삼중대각행렬 세우기
# > 연립방정식(thomas_solve)을 On 정도의 빠른 속도로 풀어 각 점에서 곡률(M_j) 구하기
# > evlaute_spline 구한 3차 다항식 계수 완성하고 원하는 x 값 대입해 함수값 계산

# 1. 토마스 알고리즘으로 삼중대각선 연립방정식 계산 
# 2. Natural & Clamped 구현
# 3. 임의의 점에서 평가함수
# 4. 검증 - 3차 다항식에 대해 clamped 오차가 반올림 수준으로 정확히 일치하는지 


# 1. 토마스 알고리즘
def thomas_solve(a, b, c, d):
    """
    - a: 하대각선 (길이 m, a[0]은 미사용)
    - b: 주대각선 (길이 m)
    - c: 상대각선 (길이 m, c[m-1]은 미사용)
    - d: 우변 벡터 (길이 m)
    """
    m = len(d)
    c_prime = np.zeros(m, dtype=float)
    d_prime = np.zeros(m, dtype=float)
    x = np.zeros(m, dtype=float)

    # 1) 전진 소거 (Forward sweep)
    c_prime[0] = c[0] / b[0]
    d_prime[0] = d[0] / b[0]

    for i in range(1, m):
        denom = b[i] - a[i] * c_prime[i - 1]
        if i < m - 1:
            c_prime[i] = c[i] / denom
        d_prime[i] = (d[i] - a[i] * d_prime[i - 1]) / denom

    # 2) 후진 대입 (Back substitution)
    x[-1] = d_prime[-1]
    for i in range(m - 2, -1, -1):
        x[i] = d_prime[i] - c_prime[i] * x[i + 1]

    return x

# 2. 큐빅 스플라인으로 데이터 점을 받아 각 구간 3차 다항식 계수 구하기
def cubic_spline_coeffs(x, y, bc_type="natural", fp_ends=None):
    """
    노드 (x, y)에 대해 각 소구간 [x_j, x_{j+1}]의 3차 다항식 계수 (a, b, c, d)를 계산.
    S_j(t) = a_j + b_j*(t - x_j) + c_j*(t - x_j)^2 + d_j*(t - x_j)^3
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    n = len(x) - 1  # 소구간 개수 (노드 개수는 n+1개)
    h = np.diff(x)  # 소구간 길이 h_j = x_{j+1} - x_j

    lower = np.zeros(n + 1, dtype=float)
    diag = np.zeros(n + 1, dtype=float)
    upper = np.zeros(n + 1, dtype=float)
    rhs = np.zeros(n + 1, dtype=float)

    # 내부 노드 연립방정식 (j = 1, ..., n-1), 인접 구간 간의 연속성 조건
    for j in range(1, n):
        lower[j] = h[j - 1]
        diag[j] = 2.0 * (h[j - 1] + h[j])
        upper[j] = h[j]
        rhs[j] = 6.0 * ((y[j + 1] - y[j]) / h[j] - (y[j] - y[j - 1]) / h[j - 1])

    # 경계 조건 설정 (j = 0 및 j = n), nat = 양 끝점 곡률 0, clam = 1차 미분값 조건 입력
    if bc_type == "natural":
        diag[0] = 1.0
        rhs[0] = 0.0
        diag[n] = 1.0
        rhs[n] = 0.0
    elif bc_type == "clamped":
        if fp_ends is None:
            raise ValueError("Clamped 스플라인은 양 끝점 미분값 (fp_0, fp_n)이 필요.")
        fp_0, fp_n = fp_ends

        diag[0] = 2.0 * h[0]
        upper[0] = h[0]
        rhs[0] = 6.0 * ((y[1] - y[0]) / h[0] - fp_0)

        lower[n] = h[n - 1]
        diag[n] = 2.0 * h[n - 1]
        rhs[n] = 6.0 * (fp_n - (y[n] - y[n - 1]) / h[n - 1])
    else:
        raise ValueError("bc_type은 'natural' 또는 'clamped'만 가능합니다.")

    # 토마스 알고리즘으로 모든 노드의 2차 미분값 M = [M_0, ..., M_n] 도출
    M = thomas_solve(lower, diag, upper, rhs)

    # 각 소구간의 다항식 계수 a_j, b_j, c_j, d_j 반환
    a = y[:-1].copy()
    c = M[:-1] / 2.0
    b = (y[1:] - y[:-1]) / h - (h / 6.0) * (2.0 * M[:-1] + M[1:])
    d = (M[1:] - M[:-1]) / (6.0 * h)

    return a, b, c, d

# 3. 임의의 점에서 평가함수
def evaluate_spline(x_nodes, coeffs, x_eval):
    """
    계산된 스플라인 계수를 이용해 임의의 평가점 x_eval에서 S(x_eval)을 계산.
    """
    a, b, c, d = coeffs
    x_nodes = np.asarray(x_nodes, dtype=float)
    x_eval = np.asarray(x_eval, dtype=float)
    is_scalar = (x_eval.ndim == 0)
    x_eval = np.atleast_1d(x_eval)

    # 각 평가점이 속하는 소구간 인덱스 j 탐색
    idx = np.searchsorted(x_nodes, x_eval, side="right") - 1
    idx = np.clip(idx, 0, len(a) - 1)

    dx = x_eval - x_nodes[idx]
    # Horner 방법으로 부동소수점 반올림 오차 최소화
    y_eval = a[idx] + dx * (b[idx] + dx * (c[idx] + dx * d[idx])) #출력

    return y_eval[0] if is_scalar else y_eval


# ==============================================================================
# 4. D6 교차 검증: 3차 다항식 복원 테스트 & SciPy 교차 검증
# ==============================================================================
if __name__ == "__main__":
    from scipy.interpolate import CubicSpline

    # 1. 임의의 테스트용 3차 다항식 : f(x) = 3x^3 - 2x^2 + 5x - 1
    f_cubic = lambda x: 3.0 * x**3 - 2.0 * x**2 + 5.0 * x - 1.0
    fp_cubic = lambda x: 9.0 * x**2 - 4.0 * x + 5.0

    x_nodes = np.linspace(-1.0, 2.0, 7)  # 7개 노드로 계수 만들고 (6개 구간)
    y_nodes = f_cubic(x_nodes)

    # 격자(1,000개)에서 평가 (Hint 1 체크 완룡)
    x_grid = np.linspace(-1.0, 2.0, 1000)
    y_true = f_cubic(x_grid)

    # [검증 1] Clamped 스플라인 (실제 양 끝 기울기 제공 -> 3차 다항식을 기계 정밀도로 복원해야 함)
    coeffs_clamped = cubic_spline_coeffs(
        x_nodes, y_nodes, bc_type="clamped", fp_ends=(fp_cubic(-1.0), fp_cubic(2.0))
    )
    y_clamped = evaluate_spline(x_nodes, coeffs_clamped, x_grid)
    err_clamped = np.max(np.abs(y_true - y_clamped))

    # [검증 2,3] Natural 스플라인 (끝점 곡률 0 강제 -> SciPy reference와 일치 여부 확인)
    coeffs_natural = cubic_spline_coeffs(x_nodes, y_nodes, bc_type="natural")
    y_natural = evaluate_spline(x_nodes, coeffs_natural, x_grid)

    cs_scipy_nat = CubicSpline(x_nodes, y_nodes, bc_type="natural")
    cs_scipy_clm = CubicSpline(
        x_nodes, y_nodes, bc_type=((1, fp_cubic(-1.0)), (1, fp_cubic(2.0)))
    )

    print(f"[검증 1] 3차 다항식 Clamped 복원 L_inf 오차 : {err_clamped:.2e}")
    print(f"[검증 2] Clamped vs SciPy reference 차이 : {np.max(np.abs(y_clamped - cs_scipy_clm(x_grid))):.2e}")
    print(f"[검증 3] Natural vs SciPy reference 차이 : {np.max(np.abs(y_natural - cs_scipy_nat(x_grid))):.2e}")

# ==============================================================================
# [D6 실행 결과 및 검증 정리] - 검증자 : 한은이
# ==============================================================================
# 1. 실행 결과 ([-1, 2], 6개 구간, 1,000개 평가 격자 기준 최대 오차)
#    - [검증 1] 3차 다항식 Clamped 복원 L_inf 오차 : 7.11e-15
#    - [검증 2] Clamped vs SciPy reference 차이 : 3.55e-15
#    - [검증 3] Natural vs SciPy reference 차이 : 3.55e-15
#
# 2. 결과 확인
#    - 테스트 함수 f(x) = 3x^3 - 2x^2 + 5x - 1 에 양 끝점 미분값(f'(-1)=18, f'(2)=33)을
#      넣어 Clamped 스플라인으로 보간한 결과, 최대 오차가 7.11e-15로 계산됨(=수학적으로는 오차가 완전히0, 컴터 하드웨어의 반올림 오차만 남았다는 말).
#      컴퓨터는 실수를 64비트 부동소수점(float64)으로 저장하고, 표현할 수 있는 최소 정밀도 반올림 오차 한계가2.22*(~10^-16) 수준이므로 
#      원래 3차 다항식을 정상적으로 복원한 것을 확인함.
#    - SciPy의 CubicSpline과 같은 조건(Clamped, Natural)으로 비교했을 때도 둘 다
#      3.55e-15 차이만 나므로, 구현한 행렬과 thomas_solve 이 제대로 작동함.
#
# 3. 구현 포인트 
#    - 토마스 알고리즘(thomas_solve): 삼중대각선 행렬에서 0인 성분 연산을 건너뛰고
#      전진 소거·후진 대입만 수행해 O(n) 이계도함수 M을 구함.
#    - 경계 조건(Clamped vs Natural): Clamped는 양 끝 기울기를 직접 고정해 경계 오차를
#      줄이고 3차 다항식을 정확히 복원할 수 있고, Natural은 끝점 이계도함수(M_0=M_n=0)를
#      0으로 두어 미분값 없이 전체 구간의 C^2 연속성을 맞춤.
#    - 방식(evaluate_spline): searchsorted로 소속 구간을 찾은 뒤, 거듭제곱 대신
#      Horner 방법으로 계산해 부동소수점 반올림 오차 누적을 줄임.
# ==============================================================================


# ==============================================================================
# [D6 실행 결과 및 교차검증 정리]
# 검증자 : 장서인
# ==============================================================================
# 1. 실행 결과 (난수 시드 42, 평가 격자 1000점 기준)
#
#    [검증 1] 3차 다항식 보간 복원 (구간 [-1.0, 2.0], 노드 7개)
#    - clamped L_inf 오차 : 7.11e-15 (정확히 복원)
#    - natural L_inf 오차 : 3.93e-01 (끝점 f'' != 0 이므로 정확하지 않은 것이 정상)
#
#    [검증 2] 노드 통과, 연속성 및 끝점 조건 확인
#    - natural : 노드 통과 0.0e+00 / C0 2.2e-16 / C1 3.6e-15 / C2 1.8e-15 / 끝점 M 0.0e+00, 0.0e+00
#    - clamped : 노드 통과 0.0e+00 / C0 2.2e-16 / C1 3.6e-15 / C2 8.9e-16 / 끝점 기울기 오차 0.0e+00, 0.0e+00
#
#    [검증 3] Thomas solver vs np.linalg.solve (동일 선형계 기준)
#    - 최대 차이 : 2.2e-16 (부동소수점 반올림 오차 수준)
#
#    [검증 4] 직접 구현한 Spline vs SciPy CubicSpline
#    - natural vs SciPy : 3.6e-15 (기계 정밀도 수준)
#    - clamped vs SciPy : 3.6e-15 (기계 정밀도 수준)
#
#    [검증 5] 잘못된 입력 예외 처리 확인
#    - 정렬 안 됨([0, 2, 1]), 중복 노드([0, 1, 1, 2]), 길이 다름([0, 1, 2] vs [0, 1])
#      모두 ValueError로 차단 확인
#
#
# 2. 종합 결론 및 결과 확인
#
#    - 요구사항 충족 여부:
#      (1) Thomas solver로 natural과 clamped cubic spline 구현,
#      (2) 임의의 점에서 스플라인 평가,
#      (3) 3차 다항식에서 clamped가 정확히 복원된다는 검증까지 모두 충족함.
#
#    -  입력 유효성 검사 추가(line 51~54 부근):
#        정렬되지 않은 노드면 구간 길이 h가 음수가 되어 구간이 겹치고,
#        중복 노드가 있으면 h=0으로 나눗셈 시 nan이 발생하며 RuntimeWarning과 함께 nan이 전파되므로 다음의 검증 절차를 추가하는 것을 제안합니다.
#        --------------------------------------------------------------------
#        h = np.diff(x)
#        if n < 1 or len(y) != len(x):
#            raise ValueError("노드는 2개 이상이고 x, y 길이가 같아야 한다.")
#        if np.any(h <= 0):
#            raise ValueError("노드는 서로 다르고 오름차순이어야 한다.")
#        --------------------------------------------------------------------
#      * 경계조건 설명 명확화(line 178~180):
#        natural과 clamped 모두 C^2 연속성을 가지며, 차이는 끝점 조건(방정식)에 있음.
#        clamped는 양 끝 기울기를 f'로 고정해 전체 O(h^4) 정확도와 3차 다항식 정확 복원을 달성하고,
#        natural은 끝점 M_0=M_n=0을 강제하므로 끝점 f'' != 0인 함수에서는 끝점 부근 오차가 O(h^2)로 커지게 됨.
#
#
# 3. 구현 및 검증 포인트
#
#    - Thomas 알고리즘(thomas_solve)과 시스템 구성/계수 계산 분리:
#      삼중대각 행렬 조립, 풀이, 계수 계산을 나누어 모듈화했고, np.linalg.solve와의 직접 비교 검증이 가능하도록 구성.
#
#    - 구간 탐색 및 평가(evaluate_spline / __call__):
#      구간별 다항식을 통해 임의의 평가점에서도 스플라인 값을 계산할 수 있도록 구현.
#
#
# 4. 추가 확인 사항 (기타 수정 및 검증 코드)
#
#    - 오타 및 표기 수정:
#      (L6) On -> O(n) / (L7) evlaute_spline -> evaluate_spline /
#      (L135) 완룡 -> 완료 / (L170) 2.22*(~10^-16) -> 2.22×10⁻¹⁶
#
#    - Horner 방식 설명 정정(L116, 181-182):
#      '반올림 오차 최소화'보다는 '곱셈 횟수를 줄여 계산 비용을 줄이고 비교적 안정적으로 계산(일반적으로 반올림 오차도 작은 편)'
#      으로 서술하는 것이 수치해석적으로 더 정확.
#
# ==============================================================================
