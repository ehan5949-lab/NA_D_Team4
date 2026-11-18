# 📌 [필독] scripts/ 폴더 코드 작성 공통 규칙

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
