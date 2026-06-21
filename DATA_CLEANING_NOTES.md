# 지훈 프로젝트 — 데이터 정제·시각화 조건 정리

대화에서 합의·요청된 내용을 다음 세션에서도 동일하게 적용하기 위한 메모입니다.

---

## 프로젝트 공통 (`.cursorrules`)

- **대상**: 인디 게임 개발자용 Steam 데이터 가이드
- **처리**: **Pandas**
- **핵심 피처**: 현지화 밀도, 상업적 가치 지표, 시장 노출 지수
- **가중치**: SteamDB 통계 근거

---

## 가격·매출 단위 (중요)

- CSV의 **`Estimated_Revenue`**는 `reviews × (가격 문자열에서 뽑은 숫자) × 40`이라, 스토어에 **₹ 등 로컬 통화 숫자**가 들어가면 **그대로는 USD가 아님**.
- **USD로 분석·그래프할 때**는 **`price_USD`(할인가 우선, p99>200이면 /100 등 기존 추론) × `overall_review_count` × 40**으로 계산하는 방식을 사용 (`07` / `10` / `09` 정합).

---

## Step 3 — 변수 범위 정제 (USD)

| 항목 | 규칙 |
|------|------|
| 가격 | **$100 초과 행 제거** (인디 범주 밖 특수 소프트웨어로 간주) |
| 언어 수 | **30 초과 → 30 캡** (`about_description` → `supported_languages_count`, `steam_final_analysis.py`와 동일) |
| 산출 PNG | `10_변수범위_정제_USD기준.png` |
| 산출 CSV | **`df_step3_cleaned.csv`** |
| 시각화 | 1행 2열 **`sns.boxplot`(가격 USD만)**. 좌 **정제 전** Y=0~원본 max×1.02, 우 **정제 후** Y=**0~110** 고정 |
| 우측 상단 문구 | `가격 상한: $100 / 언어 상한: 30` (matplotlib에서는 `\$` 등 이스케이프) |
| 스타일 | 한글 폰트, 박스 **royalblue**, 이상치 **crimson** |
| 파생 갱신 | `language_count` 캡 후 **`Localization_Density`**, **`Interaction_Loc_Genre`** 재계산해 CSV에 반영 |

**스크립트**: `10_variable_range_step3_usd.py`

---

## 10 — 변수 범위 정제 (초기 요청, 막대 그래프)

- 캡: **언어 30**, **가격 $100 초과 제거**
- 시각화: 1행 2열 **`language_count` 빈도 막대**, **royalblue**
- 저장: `10_변수범위_정제_결과.png`
- 제목 수정: 상단 **`변수 범위 정제`**, 오른쪽 패널 **`정체 후`** (사용자 지정 표기; 의도는 보통「정제 후」)

**스크립트**: `10_feature_capping_language_price.py`

---

## 11 — 최종 무결성 점검

- **유료**: `price ≥ 0.99` (USD, 기존 가격 파싱·환산)
- **정제 전**: `Estimated_Revenue == 0` **또는** `overall_review_count == 0` (결측은 0과 동일 취급) 포함 **2×2** 건수 히트맵
- **정제 후**: 해당 행 제거, **행·열 라벨 및 `vmax` 동일**
- **스타일**: **coolwarm 아님** — royalblue 계열 sequential, 한글
- **상단**: `비정상 데이터 제거 결과 (n=… → …)`
- 저장: **`11_최종_무결성_점검_비교.png`**

**스크립트**: `11_integrity_heatmap_compare.py`

---

## 12 — 최종 상관 히트맵

- 변수: **`log1p`** — 가격, 지원 언어 수, 현지화 밀도, 추정 매출 (축 라벨 한글)
- **정제**: `0.99 ≤ price ≤ 100` USD, `Estimated_Revenue > 0`, `overall_review_count > 0`, 언어 **30 캡**, 밀도는 **캡된 언어 × 장르가중치**
- **디자인**: **`08_상관계수_정제전_Raw.png`와 동일** — `coolwarm`, `annot=True`, **`fmt='.2f'`**, Pearson r 컬러바, 한글 폰트·크기
- 제목: **`상관계수 분석 (최종 정제 후)`**
- 저장: **`12_상관계수_정제후_최종.png`**

**스크립트**: `12_correlation_heatmap_final.py`

---

## 09 — 대작(매출 상위 5%) 정제 비교

- **매출 USD**: `reviews × price_USD × 40` (원본 `Estimated_Revenue` 컬럼만 쓰지 않음)
- **우측 정제**: **매출(USD) 상위 5%** 행 제거 (`ceil(n×0.05)` 등 기존 파레토 스크립트와 동일)
- **시각화 (최종)**: **`07` 스타일** — 1행 2열 **`log1p(가격)` × `log1p(매출 USD)`** 산점도, royalblue, 좌 전체·우 정제 후 축 줌
- 저장: **`09_대작게임_정제_비교_데이터일치.png`**

**스크립트**: `09_revenue_boxplot_clean_compare_match.py` (파일명은 boxplot이나 현재는 산점도 로직)

---

## 디자인 반복 규칙

- **메인 색**: **royalblue**
- **강조 / 상위·이상치**: **crimson** (박스 flier, 파레토 상위 5% 등)
- **배경**: `#FFFFFF`, 연한 그리드
- **한글 폰트**: Malgun Gothic → NanumGothic → … (`08` 등과 동일 우선순위)

---

## 산출물 ↔ 스크립트 요약

| 산출물 | 스크립트 |
|--------|----------|
| `10_변수범위_정제_결과.png` | `10_feature_capping_language_price.py` |
| `10_변수범위_정제_USD기준.png`, `df_step3_cleaned.csv` | `10_variable_range_step3_usd.py` |
| `11_최종_무결성_점검_비교.png` | `11_integrity_heatmap_compare.py` |
| `12_상관계수_정제후_최종.png` | `12_correlation_heatmap_final.py` |
| `09_대작게임_정제_비교_데이터일치.png` | `09_revenue_boxplot_clean_compare_match.py` |

---

*마지막 갱신: 대화 기준 정리본을 저장함.*
