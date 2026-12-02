# D5: Barycentric polynomial interpolation & Chebyshev nodes (D5 보간 담당)
import numpy as np
from math import comb


# 1. 노드 만들기 (노드 n+1개, 구간 [a, b])
def equispaced_nodes(n, a=-1.0, b=1.0):
    # 등간격: x_j = a + j*(b-a)/n
    return np.linspace(a, b, n + 1)


def chebyshev_nodes(n, a=-1.0, b=1.0):
    # Chebyshev 1종: x_j = cos((2j+1)π/(2n+2)) 를 [a, b]로 옮김
    j = np.arange(n + 1)
    t = np.cos((2*j + 1) * np.pi / (2*n + 2))
    return (a + b)/2 + (b - a)/2 * t


# 2. barycentric 가중치 (공통 상수배는 공식에서 약분되므로 버림)
def equispaced_weights(n):
    # w_j = (-1)^j * C(n, j)
    return np.array([(-1)**j * comb(n, j) for j in range(n + 1)], dtype=float)


def chebyshev_weights(n):
    # w_j = (-1)^j * sin((2j+1)π/(2n+2))
    j = np.arange(n + 1)
    return (-1.0) ** j * np.sin((2*j + 1) * np.pi / (2*n + 2))


def general_weights(x):
    # 정의 그대로: w_j = 1 / Π_{k≠j} (x_j - x_k)   (검증용, O(n^2))
    n = len(x)
    w = np.ones(n)
    for j in range(n):
        for k in range(n):
            if k != j:
                w[j] /= (x[j] - x[k])
    return w


# 3. barycentric 공식으로 보간 다항식 평가
def bary_eval(xn, yn, w, x):
    #   p(x) = (Σ w_j/(x-x_j) * y_j) / (Σ w_j/(x-x_j))
    x = np.atleast_1d(np.asarray(x, dtype=float))
    p = np.zeros_like(x)

    for i in range(len(x)):
        diff = x[i] - xn
        # x가 노드와 정확히 같으면 0으로 나누게 됨 -> 그 노드의 y값을 그대로 반환
        hit = np.where(diff == 0.0)[0]
        if len(hit) > 0:
            p[i] = yn[hit[0]]
            continue
        c = w / diff
        p[i] = np.dot(c, yn) / np.sum(c)

    return p


# 4. 검증
if __name__ == "__main__":
    np.random.seed(42)
    x_fine = np.linspace(-1, 1, 2001)   # 최대오차는 노드 사이에서 나오므로 촘촘한 격자 사용

    # (1) 비교: 닫힌 형태 가중치 = 정의로 계산한 가중치? (상수배를 맞춘 뒤 비교)
    print("[1]")
    for name, nodes, weights in [("equispaced", equispaced_nodes, equispaced_weights),
                                 ("chebyshev", chebyshev_nodes, chebyshev_weights)]:
        n = 10
        w1 = weights(n)
        w2 = general_weights(nodes(n))
        w2 = w2 * (w1[0] / w2[0])        # 공통 상수배 맞추기
        print(f"  {name:10s} n={n}: max|차이| = {np.max(np.abs(w1 - w2)):.1e}")

    # (2) 차수 n 다항식은 노드 n+1개로 정확히 재현되어야 함 (오차 ≈ 반올림 수준)
    print("[2]")
    for n in [5, 10, 20]:
        coef = np.random.randn(n + 1)
        f = lambda x: np.polyval(coef, x)
        for name, nodes, weights in [("equispaced", equispaced_nodes, equispaced_weights),
                                     ("chebyshev", chebyshev_nodes, chebyshev_weights)]:
            xn = nodes(n)
            err = np.max(np.abs(bary_eval(xn, f(xn), weights(n), x_fine) - f(x_fine)))
            print(f"  {name:10s} n={n:2d}: max error = {err:.1e}")

    # (3) Runge 함수 sanity check (과제 문서: 등간격 n=20 ≈ 60, Chebyshev ≈ 0.015)
    print("[3]")
    runge = lambda x: 1 / (1 + 25 * x**2)
    n = 20
    for name, nodes, weights in [("equispaced", equispaced_nodes, equispaced_weights),
                                 ("chebyshev", chebyshev_nodes, chebyshev_weights)]:
        xn = nodes(n)
        err = np.max(np.abs(bary_eval(xn, runge(xn), weights(n), x_fine) - runge(x_fine)))
        print(f"  {name:10s}: max error = {err:.4f}")

    # (4) [참조] SciPy와 비교 - 검증용
    from scipy.interpolate import BarycentricInterpolator
    xn = chebyshev_nodes(10)
    mine = bary_eval(xn, runge(xn), chebyshev_weights(10), x_fine)
    ref = BarycentricInterpolator(xn, runge(xn))(x_fine)
    print(f"[4] SciPy 와 차이: {np.max(np.abs(mine - ref)):.1e}")

# ==============================================================================
# [D5 실행 결과 및 교차검증 정리]
# 검증자 : 한은이
# ==============================================================================
# 1. 실행 결과 (난수 시드 42, 촘촘한 평가 격자 2001개 기준)
#
#    [검증 1] 닫힌 형태 가중치 vs 정의(general_weights) 기반 가중치 (n=10)
#    - equispaced 최대 차이 : ~1.8e-13 (부동소수점 반올림 오차 수준)
#    - chebyshev 최대 차이  : ~1.1e-15 (기계 정밀도 수준)
#
#    [검증 2] 차수 n 다항식 정확 재현 검증 (n = 5, 10, 20)
#    - equispaced (n=5, 10, 20) : 최대 오차 1e-16 ~ 1e-12 수준
#    - chebyshev  (n=5, 10, 20) : 최대 오차 1e-15 ~ 1e-14 수준
#
#    [검증 3] Runge 함수 Sanity Check (n = 20, 구간 [-1, 1])
#    - equispaced 최대 오차 : ~59.8 (과제 기준값 ≈ 60과 일치)
#    - chebyshev 최대 오차  : ~0.0153 (과제 기준값 ≈ 0.015와 일치)
#
#    [검증 4] 직접 구현한 Barycentric 평가 vs SciPy BarycentricInterpolator (n=10)
#    - 최대 절댓값 차이 : ~1.1e-16 (기계 정밀도 수준)
#
#
# 2. 결과 확인
#
#    - 등간격 절점과 체비쇼프 1종 절점에 대해 닫힌 형태로 계산한
#      barycentric 가중치와 정의식 1 / Π_{k≠j}(x_j - x_k)으로 직접 계산한
#      가중치를 상수배 보정 후 비교한 결과, 반올림 오차 범위 내에서 일치함.
#
#    - n+1개의 절점은 차수가 n 이하인 다항식을 유일하게 결정하므로,
#      무작위 계수로 생성한 차수 n 다항식을 보간했을 때 모든 차수(5, 10, 20)에서
#      기계 정밀도 수준의 오차로 정확히 복원됨을 확인함.
#
#    - Runge 함수 f_R(x) = 1 / (1 + 25x^2)에 대해 n=20일 때
#      등간격 절점은 양 끝단 진동(Runge 현상)으로 인해 최대 오차가 약 60까지 치솟고,
#      체비쇼프 절점은 최대 오차가 약 0.015로 억제되어 과제의
#      Sanity Check 수치와 정확히 부합함.
#
#    - SciPy의 BarycentricInterpolator 결과와 비교했을 때 최대 차이가
#      10^-16 수준으로 나타나서 보간 알고리즘이 수치적으로 안정적이고
#      정확하게 구현되었음을 확인함.
#
#
# 3. 구현 및 검증 포인트
#
#    - 절점 및 가중치 생성 (chebyshev_nodes, chebyshev_weights):
#      체비쇼프 1종 절점 x_j = cos((2j+1)π / (2n+2))와 이에 대응하는
#      가중치 w_j = (-1)^j sin((2j+1)π / (2n+2))를 정확히 매칭해 구현함.
#      또한 임의의 구간 [a, b]로 선형 변환하는 기능을 포함함.
#
#    - 0으로 나누기 예외 처리 (bary_eval):
#      평가점 x가 절점 x_j와 정확히 일치할 경우 diff = x - x_j = 0이 되어
#      0/0 부정형이 발생하는 문제를 방지하기 위해, diff == 0.0인 인덱스를
#      탐지하여 해당 절점의 함숫값 y_j를 즉시 반환하도록 안전장치를 구현함.
#
#    - 수치적 안정성과 연산 효율성:
#      고전적 라그랑주 보간법의 O(n^2) 연산량 및 수치 불안정성을 피하고,
#      미리 계산된 가중치를 활용해 평가점당 O(n) 연산으로 안정적인 계산을 수행함.
#
#
# 4. 추가 확인 사항
#
#    - equispaced_weights(n)에서 이항계수 comb(n, j)를 float로 변환할 때,
#      n이 매우 커지면(예: n > 1000) 배정밀도 부동소수점(fl.64) 오버플로우가
#      발생할 수 있으나, 본 프로젝트의 분석 범위(n <= 40)에서는 문제없이 작동함.
#
#    - D9(Runge 현상 분석)에서 이 모듈을 불러와 사용할 때, SciPy 비교 코드는
#      if __name__ == "__main__": 블록 내부에만 존재하므로 과제 규정(라이브러리는
#      검증용으로만 사용)을 안전하게 준수함.
#
# ==============================================================================
