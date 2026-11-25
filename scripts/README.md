# 📌 [필독] scripts/ 폴더 코드 작성 공통 규칙

이 곳은 Part2 (D5~8) 의 실행 결과(그래프, 표)를 바로 띄울 수 있는 코드를 올리는 곳 입니다. (코드 복붙 후 엔터 누르면 바로 **그래프/이미지**가 뜰 수 있게 적어주세요)

(코드를 복붙하고 ENTER를 누르면 바로 **그래프/이미지** 가 실행되는 코드를 올려주세요


모든 `scripts/*.py` 파일 맨 위에는 **재현성(시드 고정)과 저장 경로 에러 방지**를 위해 아래 템플릿 코드를 반드시 복사·붙여넣기 한 뒤 코드를 작성해 주세요.

```python
import os
import sys
import numpy as np

# 1. 재현성을 위한 난수 시드 고정 (실행할 때마다 동일한 난수 결과 보장)
np.random.seed(42)

# 2. 실행 위치와 무관하게 프로젝트 루트 및 figures/ 폴더 경로 고정
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_DIR)  # src/ 폴더의 함수를 어디서든 불러올 수 있게 설정
FIG_DIR = os.path.join(BASE_DIR, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

---

## ✅ 스크립트별 정상 실행 기준 (Expected Outputs)

각 스크립트를 실행(`python scripts/파일명.py`)했을 때 아래 결과물이 에러 없이 생성·출력되면 정상입니다.

---

## ✅ 정상 실행 기준 (실행 시 아래 결과물이 나오면 정상입니다)

| 파일명 | 정상 실행 결과물 |
| :--- | :--- |
| verify_part2.py       | 터미널에 D5~D8 검증 오차(approx 10^{-15}) 출력        |
| fig01_runge.py        | `figures/fig01_runge.png` 저장 (그림 2개)            |
| fig02_spline.py       | `figures/fig02_spline.png` 저장 (그림 2개)           |
| tab01_conditioning.py | 터미널에 보고서 표(Table 1)용 숫자 출력 (그림 x)       |
| fig03_model_order.py  | `figures/fig03_model_order.png` 저장 + 예측값 표 출력 |
| fig04_puromycin.py    | `figures/fig04_puromycin.png` 저장 + 비교 표 출력     |
| fig05_logistic.py     | `figures/fig05_logistic.png` 저장 + 2020 예측값 출력  |

> 💡 **그래프 저장 시 주의사항:** 위 템플릿의 `FIG_DIR`를 활용해 반드시 `plt.savefig(os.path.join(FIG_DIR, "파일명.png"), dpi=300, bbox_inches="tight")` 형태로 저장해 주세요.
