# MarketScope 프로젝트 진행 로그

**프로젝트**: Steam 게임 데이터 기반 인디 게임 출시 전 시장 예측 도구  
**목표**: 인디 게임 개발자가 출시 전 투자 비용의 흑자 전환 최적 전략을 시뮬레이션  
**데이터**: `steam_final_analysis_paid_only.csv` (33,631행 × 31컬럼, 유료 게임만)  
**최종 업데이트**: 2026-06-09

---

## 투 트랙 구조

| 트랙 | 용도 | 피처 조건 | 타깃 | 최종 R² |
|------|------|----------|------|---------|
| **트랙 1** | 출시 전 예측 | 개발자가 출시 전에 결정 가능한 변수만 (리뷰 없음) | log1p(overall_review_count) | **0.5805** |
| **트랙 2** | 출시 후 전략 수정 | 트랙 1 + 출시 후 리뷰 관측값 | log1p(overall_review_count) | **0.7885** |

---

## R² 변화 히스토리

### 트랙 1

| 버전 | 피처 수 | Hold-out R² | 주요 변경 |
|------|--------|------------|---------|
| v0 (베이스라인) | 7 | 0.18 | 현지화/장르/언어 기본 7개 |
| v2 | 36 | 0.5505 | 가격·연령·장르OHE·카테고리OHE·출시년월 추가 |
| v3 | 48 | 0.5860 | Optuna 50t + awards + Market_Exposure_Days (역인과 포함) |
| v4 (G경로) | 41 | 0.4616 | 역인과 카테고리 5개 블랙리스트 → 정직한 수치 |
| **v5 (최종)** | **50** | **0.5805** | 신규 피처 9개 추가 (+0.1189) |

### 트랙 2

| 버전 | 피처 수 | Hold-out R² | 5-Fold CV R² | 주요 변경 |
|------|--------|------------|-------------|---------|
| v1 | 46 | 0.7495 | 0.7556 ± 0.0048 | 트랙1 v4 + 출시 후 5개 피처, Optuna 50t |
| **v2 (최종)** | **55** | **0.7885** | **0.7934 ± 0.0037** | 트랙1 v5 기반 교체 + Optuna 100t |
| v3 (실험) | 57 | 0.7865 | 0.7923 ± 0.0041 | 2-Stage Stacking 시도 → 개선 없음 |

---

## 트랙 1 최종 확정 모델 (v5)

### 모델 정보

| 항목 | 값 |
|------|-----|
| 모델 파일 | `marketscope_track1_v5_model.pkl` |
| 피처 파일 | `marketscope_track1_v5_features.json` |
| 파라미터 파일 | `marketscope_track1_v5_params.json` |
| 메타데이터 | `marketscope_track1_meta.json` |
| **Hold-out R²** | **0.5805** |
| 3-Fold CV R² | 0.5716 |
| 피처 수 | 50개 |
| 샘플 수 | 33,588 |
| 타깃 | log1p(overall_review_count) |
| 알고리즘 | XGBoost + Optuna 50 trials |

### 피처 목록 (50개)

**기본 수치 피처 (11개)**

| 피처명 | 설명 |
|--------|------|
| `log_price` | Effective_Price 로그 변환 (상위 1% 캡핑) |
| `age_rating` | 연령 등급 |
| `release_year` | 출시 연도 |
| `release_month` | 출시 월 |
| `Genre_Dependency_Weight` | 장르 의존도 가중치 |
| `Supported_Languages_Count` | 지원 언어 수 |
| `Localization_Density` | 현지화 밀도 |
| `Interaction_Loc_Genre` | 현지화 × 장르 인터랙션 |
| `win_support` | Windows 지원 여부 |
| `mac_support` | Mac 지원 여부 |
| `linux_support` | Linux 지원 여부 |

**v5 신규 피처 (9개)**

| 피처명 | 설명 | 중요도 | 순위 |
|--------|------|--------|------|
| `log_dlc_count` | DLC 수 로그 변환 (상위 1% 캡핑) | **6.96%** | 2위 |
| `has_dlc` | DLC 보유 여부 (0/1) | **6.65%** | 4위 |
| `has_content_warning` | 성인 콘텐츠 경고 존재 여부 | **6.05%** | 5위 |
| `category_count` | 카테고리 수 (스토어 완성도 프록시) | 1.71% | 13위 |
| `log_pub_game_count` | 퍼블리셔 카탈로그 규모 로그 변환 | 1.14% | 19위 |
| `log_dev_game_count` | 개발사 카탈로그 규모 로그 변환 | 0.94% | 26위 |
| `desc_length_norm` | 게임 설명 글자 수 정규화 (상위 1% 캡핑) | 0.68% | 40위 |
| `genre_count` | 장르 수 | 0.65% | 42위 |
| `title_length_norm` | 게임 타이틀 길이 정규화 | 0.63% | 44위 |

**장르 원핫인코딩 (상위 ~12개, 1% 임계값, `genre_` 접두사)**  
Action, Adventure, Casual, Early Access, Indie, Massively Multiplayer, RPG, Racing, Simulation, Sports, Strategy 등

**카테고리 원핫인코딩 (상위 ~18개, 1% 임계값, `cat_` 접두사, 블랙리스트 5개 제외)**  
Single-player, Steam Trading Cards, Steam Cloud, Multi-player, Full controller support, Co-op, Online Co-op 등

**블랙리스트 (역인과 제거)**
- `cat_Profile Features Limited` — 중요도 33%, 출시 후 Steam 자동 배정
- `cat_Remote Play on Tablet` — 중요도 15%, 자동 배정 의심
- `cat_Remote Play on Phone`
- `cat_Remote Play on TV`
- `cat_Steam is learning about this game` — 명백한 출시 후 상태

### 피처 중요도 상위 10 (v5)

| 순위 | 피처 | 중요도 |
|------|------|--------|
| 1 | `cat_Steam Trading Cards` | 17.32% |
| 2 | `log_dlc_count` | 6.96% |
| 3 | `age_rating` | 6.67% |
| 4 | `has_dlc` | 6.65% |
| 5 | `has_content_warning` | 6.05% |
| 6 | `log_price` | 4.12% |
| 7 | `cat_Single-player` | 3.88% |
| 8 | `Supported_Languages_Count` | 2.10% |
| 9 | `release_year` | 1.82% |
| 10 | `cat_Steam Cloud` | 1.74% |

---

## 트랙 2 최종 확정 모델 (v2)

### 모델 정보

| 항목 | 값 |
|------|-----|
| 모델 파일 | `marketscope_track2_v2_model.pkl` |
| 피처 파일 | `marketscope_track2_v2_features.json` |
| 파라미터 파일 | `marketscope_track2_v2_params.json` |
| 메타데이터 | `marketscope_track2_meta.json` |
| **Hold-out R²** | **0.7885** |
| **5-Fold CV R²** | **0.7934 ± 0.0037** |
| Fold별 R² | 0.788 / 0.794 / 0.790 / 0.797 / 0.798 |
| Optuna 최적 CV(3-Fold) | 0.7899 (100 trials) |
| 피처 수 | 55개 |
| MAE (리뷰 수 원단위) | 765개 |
| 알고리즘 | XGBoost + Optuna 100 trials |

### 피처 목록 (55개)

**트랙 1 v5 피처 50개 (전체 동일)** + 출시 후 관측 변수 5개:

| 피처명 | 생성 방법 | 결측 처리 | 중요도 | 순위 |
|--------|----------|----------|--------|------|
| `has_recent_reviews` | recent_review_count 존재 여부 (0/1) | — | **48.01%** | **1위** |
| `log_recent_count` | recent_review_count 로그 변환 | null → 0 채움 | **15.74%** | **2위** |
| `log_exposure_days` | Market_Exposure_Days 로그 변환 (상위 1% 캡핑) | 결측 없음 | 0.76% | 13위 |
| `overall_review_pct` | overall_review_% 그대로 | 결측 없음 | 0.62% | 15위 |
| `recent_review_pct` | recent_review_% | null → overall_review_% 대체 | 0.50% | 20위 |

### Optuna 최적 하이퍼파라미터 (v2)

```json
{
  "n_estimators": 2859,
  "learning_rate": 0.009468,
  "max_depth": 9,
  "subsample": 0.725074,
  "colsample_bytree": 0.721806,
  "colsample_bylevel": 0.527091,
  "min_child_weight": 17,
  "reg_alpha": 0.00037,
  "reg_lambda": 0.00002,
  "gamma": 0.408277,
  "max_delta_step": 2,
  "random_state": 42
}
```

---

## 개발 이력 상세

### 트랙 1 버전별 변경 내역

**v0 → v2 (+0.37)**: 피처 7개 → 36개. 가격·연령·OHE 추가만으로 최대 성과.  
**v2 → v3 (+0.04)**: Optuna + 피처 확대. 단, `Profile Features Limited`(33%) 역인과 포함 — 수치 신뢰 불가.  
**v3 → v4 (-0.12)**: 역인과 5개 블랙리스트 제거 → 정직한 R² 0.46으로 하락 (수치는 신뢰 가능).  
**v4 → v5 (+0.12)**: DLC·성인경고·개발사규모 등 신규 9개 피처 → R² 0.58 회복 + 역인과 없음.

### 트랙 2 버전별 변경 내역

**v1**: 트랙1 v4 기반 + 출시 후 5개. `has_recent_reviews`(49%) + `log_recent_count`(21%)가 모델 설명력의 70% 담당.  
**v2**: 트랙1 v5로 베이스 교체 + Optuna 100 trials → R² 0.75 → 0.79 (+0.039). 현 데이터 기준 실질적 상한.  
**v3 (실험)**: 2-Stage Stacking 시도. OOF 피처 2개 추가해도 v2 대비 개선 없음 (-0.002) → v2 최종 확정.

### 트랙 2 v3 Stacking 실패 원인

- `oof_s1` (중요도 33.2%, 2위): v2가 이미 알고 있는 정보를 재포장 — 새 정보 없음
- `oof_s2` (중요도 0.52%, 10위): `overall_review_pct`가 원본 피처에 이미 존재하여 중복
- Stage 3 매출 공식 R² = -1.77: 리뷰 수 × 긍정 비율 × 가격 곱셈 구조에서 오차가 기하급수적 증폭

---

## 핵심 인사이트

1. **역인과 함정**: Steam 자동 배정 카테고리(`Profile Features Limited` 등)가 R²를 0.59 → 0.46으로 인위적으로 부풀림. 제거 후 정직한 모델 확보.

2. **트랙 1 예측 상한**: 순수 출시 전 변수만으로는 **R² ≈ 0.58이 실질적 상한**. 리뷰 수는 게임 품질·마케팅·입소문 등 사전 예측 불가 요인에 크게 좌우됨.

3. **출시 후 모멘텀이 핵심**: `has_recent_reviews`(48%) + `log_recent_count`(16%) — 최근 리뷰가 달리는 게임은 Steam 알고리즘 선순환에 진입했음을 반영.

4. **DLC 전략 유효**: `log_dlc_count`(7%) + `has_dlc`(7%) — 출시 전 DLC 로드맵 공개가 리뷰 수와 강한 양의 상관.

5. **콘텐츠 경고·연령 등급**: `has_content_warning`(6%) + `age_rating`(6.7%) — 특정 타깃 세그먼트 접근성이 리뷰 수에 유의미한 영향.

6. **스태킹 한계**: 단일 타깃(리뷰 수)에 동일 구조의 OOF를 추가하는 방식은 중복 정보 문제로 효과 없음. 이질적인 모델(랜덤포레스트, LightGBM 등) 앙상블 또는 완전히 다른 타깃의 OOF일 때 유효.

---

## 장르별 모델 R² (트랙 1 v4 기반)

| 순위 | 장르 | R² | 샘플 수 |
|-----|------|-----|--------|
| 1 | Racing | 0.5449 | 1,362 |
| 2 | Adventure | 0.5148 | 14,692 |
| 3 | Action | 0.4829 | 14,534 |
| 4 | Strategy | 0.4819 | 7,209 |
| 5 | Massively Multiplayer | 0.4796 | 501 |
| 6 | RPG | 0.4524 | 6,380 |
| 7 | Sports | 0.4386 | 1,779 |
| 8 | Simulation | 0.4303 | 8,045 |
| 9 | Indie | 0.3841 | 24,278 |
| 10 | Casual | 0.3594 | 12,651 |
| 11 | Early Access | 0.2096 | 2,852 |

---

## 저장 파일 목록

| 파일 | 설명 |
|------|------|
| `marketscope_track1_v5_model.pkl` | 트랙 1 최종 모델 |
| `marketscope_track1_v5_features.json` | 트랙 1 피처 50개 목록 |
| `marketscope_track1_v5_params.json` | 트랙 1 Optuna 최적 파라미터 |
| `marketscope_track1_meta.json` | 트랙 1 메타데이터 (R², n_features 등) |
| `marketscope_track2_v2_model.pkl` | 트랙 2 최종 모델 |
| `marketscope_track2_v2_features.json` | 트랙 2 피처 55개 목록 |
| `marketscope_track2_v2_params.json` | 트랙 2 Optuna 최적 파라미터 |
| `marketscope_track2_meta.json` | 트랙 2 메타데이터 |
| `marketscope_track2_v3_stage1_model.pkl` | v3 Stage1 모델 (실험용) |
| `marketscope_track2_v3_stage2_model.pkl` | v3 Stage2 모델 (실험용) |
| `marketscope_track2_v3_meta_model.pkl` | v3 Meta 모델 (실험용) |

---

## 내일 할 작업

### 1. PPT용 그래프

- [ ] R² 변화 히스토리 막대 그래프 (트랙 1 / 트랙 2 각각)
- [ ] 트랙 1 v5 피처 중요도 상위 15 수평 막대 그래프
- [ ] 트랙 2 v2 피처 중요도 상위 15 (출시 후 피처 색상 구분)
- [ ] 실제 vs 예측 리뷰 수 산점도 (log 스케일)
- [ ] 장르별 R² 비교 막대 그래프
- [ ] 역인과 제거 전후 중요도 비교 (before/after)

### 2. Streamlit 대시보드 구현

- [ ] **트랙 1 탭** — 출시 전 예측기
  - 입력: 가격, 장르, 카테고리, DLC 여부, 연령 등급, 개발사명 등
  - 출력: 예상 리뷰 수, Steam 등급, 예상 매출 범위
- [ ] **트랙 2 탭** — 출시 후 전략 수정기
  - 입력: 트랙 1 입력값 + 최근 리뷰 수/긍정 비율/노출 일수
  - 출력: 업데이트된 예측, 흑자 전환 예상 시점
- [ ] **Steam 등급 변환 로직** (긍정 비율 → Overwhelmingly Positive 등)
- [ ] **개발 비용 입력 → 흑자 전환 시점 계산** (예상 리뷰 수 × 전환율 × 가격)
