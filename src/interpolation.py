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
1. 실행 결과 (난수 시드 42, 평가 격자 2001점 기준)

[검증 1] 닫힌 형태 가중치 vs 정의(O(n^2)) 가중치 비교 (n = 10, 공통 상수배 보정)
- equispaced max |차이| : 1.7e-13 (이항계수 C(10,5)=252 스케일링에 따른 반올림 오차 수준)
- chebyshev  max |차이| : 2.6e-15 (기계 정밀도 수준으로 일치)

[검증 2] 차수 n 임의 다항식 보간 복원 (n+1개 노드로 차수 n 다항식 정확 재현)
- n =  5 : equispaced 8.9e-16 / chebyshev 1.3e-15
- n = 10 : equispaced 5.3e-15 / chebyshev 2.7e-15
- n = 20 : equispaced 3.7e-12 / chebyshev 5.3e-15
  (equispaced n=20은 큰 이항계수 가중치로 인한 부동소수점 반올림 오차 누적이 정상)

[검증 3] Runge 함수 보간 오차 (f(x) = 1 / (1 + 25x^2), n = 20)
- equispaced max error : 59.8223 (구간 끝점 진동 발산, 과제 기준 ~60 일치)
- chebyshev  max error : 0.0153  (끝점 밀집 배치로 오차 억제, 과제 기준 ~0.015 일치)

[검증 4] SciPy 표준 라이브러리(BarycentricInterpolator) 교차 검증 (chebyshev, n = 10)
- 최대 차이 : 6.7e-16 (부동소수점 반올림 오차 수준)
==============================================================================

# ==============================================================================
