# MarketScope 🎮

> 인디 게임 개발자를 위한 Steam 매출 예측 및 흑자 전환 시점 시뮬레이션 도구

Steam 게임 데이터(33,000+ 타이틀)를 기반으로 출시 전/후 두 가지 예측 트랙을 제공합니다.  
가격·장르·카테고리 등 출시 전 정보만으로도 예상 리뷰 수와 매출을 추정하고,  
출시 후 실제 리뷰 데이터가 쌓이면 정밀 예측과 흑자 전환 시점 계산까지 가능합니다.

---

## 스크린샷

<!-- TODO: 스크린샷 추가 -->
| 트랙 1 — 출시 전 예측 | 트랙 2 — 출시 후 정밀 예측 |
|----------------------|--------------------------|
| ![track1](docs/screenshot_track1.png) | ![track2](docs/screenshot_track2.png) |

---

## 투 트랙 구조

| | 트랙 1 | 트랙 2 |
|-|--------|--------|
| **사용 시점** | 출시 전 | 출시 후 |
| **입력 피처** | 50개 (가격, 장르, 카테고리, 지역화 등) | 55개 (트랙 1 + 실제 리뷰 데이터 5개) |
| **모델** | XGBoost (v5) | XGBoost (v2) |
| **R²** | ≈ 0.58 | ≈ 0.79 |
| **주요 기능** | 예상 리뷰 수 · Steam 등급 · 매출 추정 | 정밀 예측 · 흑자 전환 시점 계산 · 트랙 1 비교 |

### 트랙 2 추가 피처 (출시 후 입력)

| 피처 | 설명 |
|------|------|
| `log_exposure_days` | 출시 후 경과일 (log1p 변환) |
| `overall_review_pct` | 전체 긍정 리뷰 비율 (%) |
| `log_recent_count` | 최근 리뷰 수 (log1p 변환) |
| `recent_review_pct` | 최근 긍정 리뷰 비율 (%) |
| `has_recent_reviews` | 최근 리뷰 존재 여부 (0/1) |

---

## ⚠️ 가격 단위 주의사항

학습 데이터(`steam-games.csv`)의 가격 컬럼은 **인도 루피(₹ INR)** 기준으로 수집되었습니다.  
대시보드에서는 통화 선택 옵션을 제공하며, USD / KRW 선택 시 아래 환율로 자동 변환됩니다.

| 통화 | 변환율 |
|------|--------|
| USD → INR | 1 USD = 83 INR |
| KRW → INR | 1 KRW ≈ 0.0615 INR (= 83/1350) |

> 매출 추정값도 INR 기준입니다. KRW 환산 시 INR 값 ÷ 0.0615 참고.

---

## 빠른 시작

```bash
# 1. 의존성 설치
pip install -r requirements.txt

# 2. 대시보드 실행
streamlit run app.py
```

브라우저에서 `http://localhost:8501` 접속

> **사전 조건**: 아래 모델 파일이 프로젝트 루트에 있어야 합니다.
> - `marketscope_track1_v5_model.pkl`
> - `marketscope_track2_v2_model.pkl`
> - `marketscope_track1_v5_features.json`
> - `marketscope_track2_v2_features.json`

---

## 모델 학습 재현

```bash
# 전처리 (steam-games.csv → steam_final_analysis_paid_only.csv)
python steam_final_analysis.py

# 트랙 1 모델 학습 (XGBoost + Optuna)
python track1_model_v5.py

# 트랙 2 모델 학습 (XGBoost + Optuna)
python track2_model_v2.py
```

> 원본 데이터(`steam-games.csv`)는 용량 문제로 저장소에 포함되지 않습니다.

---

## 기술 스택

| 분류 | 라이브러리 |
|------|-----------|
| 대시보드 | Streamlit |
| 머신러닝 | XGBoost, scikit-learn |
| 하이퍼파라미터 튜닝 | Optuna |
| 데이터 처리 | pandas, numpy |
| 모델 직렬화 | joblib |

---

## 프로젝트 구조

```
MarketScope/
├── app.py                              # Streamlit 대시보드 메인
├── requirements.txt
│
├── marketscope_track1_v5_model.pkl     # 트랙 1 최종 모델
├── marketscope_track1_v5_features.json # 트랙 1 피처 순서
├── marketscope_track1_v5_params.json   # 트랙 1 하이퍼파라미터
│
├── marketscope_track2_v2_model.pkl     # 트랙 2 최종 모델
├── marketscope_track2_v2_features.json # 트랙 2 피처 순서
├── marketscope_track2_v2_params.json   # 트랙 2 하이퍼파라미터
│
├── track1_model_v5.py                  # 트랙 1 학습 스크립트
├── track2_model_v2.py                  # 트랙 2 학습 스크립트
├── steam_final_analysis.py             # 전처리 파이프라인
├── market_exposure.py                  # Market_Exposure_Days 계산
│
└── plot_*.py / [0-9][0-9]_*.py        # EDA 및 시각화 스크립트
```

---

## 피처 엔지니어링 주요 사항

- **Genre_Dependency_Weight**: 장르 문자열에 정규식 패턴 매칭 → 최고점 채택 (5/3/1, 미매칭 시 2)
  - 5점: Adventure, RPG / 3점: Strategy, Simulation / 1점: Action, Racing, Sports
- **Localization_Density**: `GDW × Supported_Languages_Count`
- **Interaction_Loc_Genre**: `Localization_Density × GDW` (= GDW² × SLC)
- **매출 공식**: `review_count × Effective_Price × 40` (Boxleiter number = 40)

---

## 라이선스

MIT
