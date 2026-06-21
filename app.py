"""
MarketScope — Steam 인디 게임 매출 예측 대시보드
트랙 1 (출시 전) / 트랙 2 (출시 후) 2탭 구조
"""
import streamlit as st
import numpy as np
import pandas as pd
import joblib, json

# ── 페이지 설정 ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="MarketScope",
    page_icon="🎮",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ═══════════════════════════════════════════════════════════════════════════
#  상수: 학습 데이터 기반 캡핑 값 (track1_model_v5.py / track2_model_v2.py 동일)
# ═══════════════════════════════════════════════════════════════════════════
DESC_CAP   = 334    # about_description 길이 99th percentile
TITLE_CAP  = 52     # title 길이 99th percentile
DLC_CAP    = 11     # dlc_available 99th percentile
PRICE_CAP  = 2470   # Effective_Price 99th percentile
BOXLEITER  = 40     # 리뷰 1개당 추정 구매자 수 (Boxleiter method)

# ── 환율 상수 (학습 데이터 기준 통화: INR) ──────────────────────────────────
USD_TO_INR = 83.0       # 1 USD = 83 INR
KRW_TO_INR = 83 / 1350  # 1 KRW = (1/1350) USD × 83 INR ≈ 0.0615 INR

# ── 피처 컬럼 이름 (features.json에 있는 OHE 컬럼) ──────────────────────────
GENRE_COLS = [
    "genre_Action", "genre_Adventure", "genre_Casual", "genre_Early Access",
    "genre_Indie", "genre_Massively Multiplayer", "genre_RPG", "genre_Racing",
    "genre_Simulation", "genre_Sports", "genre_Strategy",
]
CAT_COLS = [
    "cat_Captions available", "cat_Cross-Platform Multiplayer", "cat_Family Sharing",
    "cat_Includes level editor", "cat_Online Co-op", "cat_Online PvP",
    "cat_Remote Play Together", "cat_Shared/Split Screen Co-op",
    "cat_Shared/Split Screen PvP", "cat_Single-player", "cat_Stats",
    "cat_Steam Achievements", "cat_Steam Cloud", "cat_Steam Leaderboards",
    "cat_Steam Trading Cards", "cat_Steam Workshop", "cat_Tracked Controller Support",
    "cat_VR Only", "cat_VR Supported",
]

# ── UI 표시용 한국어 레이블 매핑 ─────────────────────────────────────────────
GENRE_KO = {
    "Action": "액션", "Adventure": "어드벤처", "Casual": "캐주얼",
    "Early Access": "얼리 액세스", "Indie": "인디",
    "Massively Multiplayer": "대규모 멀티플레이어", "RPG": "RPG",
    "Racing": "레이싱", "Simulation": "시뮬레이션",
    "Sports": "스포츠", "Strategy": "전략",
}
CAT_KO = {
    "Captions available":         "자막 지원",
    "Cross-Platform Multiplayer": "크로스 플랫폼 멀티플레이",
    "Family Sharing":             "가족 공유",
    "Includes level editor":      "레벨 에디터 포함",
    "Online Co-op":               "온라인 협동",
    "Online PvP":                 "온라인 PvP",
    "Remote Play Together":       "리모트 플레이 투게더",
    "Shared/Split Screen Co-op":  "화면 분할 협동",
    "Shared/Split Screen PvP":    "화면 분할 PvP",
    "Single-player":              "싱글플레이어",
    "Stats":                      "통계",
    "Steam Achievements":         "Steam 도전과제",
    "Steam Cloud":                "Steam 클라우드",
    "Steam Leaderboards":         "Steam 리더보드",
    "Steam Trading Cards":        "Steam 트레이딩 카드",
    "Steam Workshop":             "Steam 워크숍",
    "Tracked Controller Support": "트래킹 컨트롤러 지원",
    "VR Only":                    "VR 전용",
    "VR Supported":               "VR 지원",
}

# ── 선택지 문자열: "한국어 (English)" 형태 ──────────────────────────────────
GENRE_OPTIONS = {k: f"{v} ({k})" for k, v in GENRE_KO.items()}   # key=EN, val=표시
CAT_OPTIONS   = {k: f"{v} ({k})" for k, v in CAT_KO.items()}

GENRE_DISPLAY_TO_KEY = {v: k for k, v in GENRE_OPTIONS.items()}
CAT_DISPLAY_TO_KEY   = {v: k for k, v in CAT_OPTIONS.items()}

# ── Genre_Dependency_Weight 자동 계산 테이블 ─────────────────────────────────
# 원본: steam_final_analysis.py::genre_dependency_weight()
# 로직: 장르 문자열에 정규식 패턴 매칭 → 최고점 채택, 미매칭 시 기본값 2
# OHE 장르 11개를 매핑한 결과 (선택된 장르들의 최댓값을 GDW로 사용):
#   5점: Adventure, RPG                (GENRE_PATTERNS_5: \bAdventure\b, \bRPG\b)
#   3점: Strategy, Simulation          (GENRE_PATTERNS_3: \bStrategy\b, \bSimulation\b)
#   1점: Action, Racing, Sports        (GENRE_PATTERNS_1: \bAction\b, \bRacing\b, \bSports\b)
#   2점: Indie, Casual, Early Access, Massively Multiplayer  (미매칭 기본값)
_GENRE_WEIGHT_MAP = {
    "Adventure":           5,
    "RPG":                 5,
    "Strategy":            3,
    "Simulation":          3,
    "Action":              1,
    "Racing":              1,
    "Sports":              1,
    # 나머지 장르는 dict에 없으면 기본값 2
}

def compute_genre_dep_weight(genres: list) -> int:
    """선택된 장르 리스트로 Genre_Dependency_Weight를 자동 결정한다.

    학습 코드(steam_final_analysis.py::genre_dependency_weight) 재현:
    - 패턴에 매칭된 장르들의 점수만 수집하고 최댓값 반환
    - 하나도 매칭되지 않으면(Indie+Action처럼 Action이 1점이어도
      Indie가 미매칭이라 2를 섞으면 안 됨) → 기본값 2 반환
    - 핵심: 미매칭 장르에는 2를 부여하지 않고 무시한다
    """
    if not genres:
        return 2
    matched = [_GENRE_WEIGHT_MAP[g] for g in genres if g in _GENRE_WEIGHT_MAP]
    return max(matched) if matched else 2


# ═══════════════════════════════════════════════════════════════════════════
#  모델 & 피처 로드 (캐시: 앱 재시작 시에만 다시 로드)
# ═══════════════════════════════════════════════════════════════════════════
@st.cache_resource
def load_models():
    t1_model = joblib.load("marketscope_track1_v5_model.pkl")
    t2_model = joblib.load("marketscope_track2_v2_model.pkl")
    with open("marketscope_track1_v5_features.json", encoding="utf-8") as f:
        t1_feats = json.load(f)
    with open("marketscope_track2_v2_features.json", encoding="utf-8") as f:
        t2_feats = json.load(f)
    return t1_model, t2_model, t1_feats, t2_feats

t1_model, t2_model, T1_FEATURES, T2_FEATURES = load_models()


# ═══════════════════════════════════════════════════════════════════════════
#  유틸: Steam 등급 산정
# ═══════════════════════════════════════════════════════════════════════════
def get_steam_rating(pct: float, count: int) -> tuple:
    """긍정 비율(%)과 리뷰 수로 Steam 공식 등급 반환 (label, color_emoji)."""
    if count >= 500 and pct >= 95:
        return "압도적으로 긍정적", "🟢"
    elif count >= 50 and pct >= 80:
        return "매우 긍정적", "🟢"
    elif pct >= 70:
        return "긍정적", "🟢"
    elif pct >= 65:
        return "대체로 긍정적", "🟡"
    elif pct >= 40:
        return "복합적", "🟡"
    elif pct >= 20:
        return "대체로 부정적", "🔴"
    else:
        return "압도적으로 부정적", "🔴"


# ═══════════════════════════════════════════════════════════════════════════
#  유틸: 피처 벡터 생성 함수 (features.json 순서 정확히 보장)
# ═══════════════════════════════════════════════════════════════════════════
def _build_base_row(inp: dict) -> dict:
    """공통 수치형 피처 딕셔너리를 생성한다.

    학습 전처리와 동일한 변환:
    - log_price:         log1p(min(price, PRICE_CAP))
    - Localization_Density:   Supported_Languages_Count × Genre_Dependency_Weight
    - Interaction_Loc_Genre:  Localization_Density × Genre_Dependency_Weight (= SLC × GDW²)
    - desc_length_norm:  min(desc_len, DESC_CAP) / DESC_CAP
    - title_length_norm: min(title_len, TITLE_CAP) / TITLE_CAP
    - log_dlc_count:     log1p(min(dlc, DLC_CAP))
    - log_dev/pub_game:  log1p(game_count)
    """
    gdw = float(inp["genre_dep_weight"])
    slc = float(inp["lang_count"])
    return {
        "log_price":                 np.log1p(min(float(inp["price"]), PRICE_CAP)),
        "age_rating":                float(inp["age_rating"]),
        "release_year":              float(inp["release_year"]),
        "release_month":             float(inp["release_month"]),
        "Genre_Dependency_Weight":   gdw,
        "Supported_Languages_Count": slc,
        "Localization_Density":      slc * gdw,           # SLC × GDW
        "Interaction_Loc_Genre":     slc * gdw * gdw,     # SLC × GDW²
        "win_support":               float(int(inp["win"])),
        "mac_support":               float(int(inp["mac"])),
        "linux_support":             float(int(inp["linux"])),
        "desc_length_norm":          min(float(inp["desc_len"]), DESC_CAP) / DESC_CAP,
        "genre_count":               float(len(inp["genres"])),
        "category_count":            float(len(inp["cats"])),
        "log_dev_game_count":        np.log1p(float(inp["dev_games"])),
        "log_pub_game_count":        np.log1p(float(inp["pub_games"])),
        "title_length_norm":         min(float(inp["title_len"]), TITLE_CAP) / TITLE_CAP,
        "has_dlc":                   float(int(inp["dlc"] > 0)),
        "log_dlc_count":             np.log1p(min(float(inp["dlc"]), DLC_CAP)),
        "has_content_warning":       float(int(inp["content_warning"])),
    }


def _add_ohe(row: dict, inp: dict) -> dict:
    """장르/카테고리 원핫인코딩 피처를 row 딕셔너리에 추가한다."""
    for col in GENRE_COLS:
        row[col] = float(int(col.replace("genre_", "") in inp["genres"]))
    for col in CAT_COLS:
        row[col] = float(int(col.replace("cat_", "") in inp["cats"]))
    return row


def build_track1_vector(inp: dict) -> np.ndarray:
    """Track 1 입력 딕셔너리 → (1, 50) numpy 배열.

    T1_FEATURES(features.json) 순서와 정확히 일치하도록 배열을 구성한다.
    피처 순서 불일치는 예측 오류의 주요 원인이므로 반드시 이 함수를 사용할 것.
    """
    row = _build_base_row(inp)
    row = _add_ohe(row, inp)
    vec = [row[col] for col in T1_FEATURES]   # features.json 순서 보장
    return np.array(vec, dtype=np.float32).reshape(1, -1)


def build_track2_vector(inp: dict) -> np.ndarray:
    """Track 2 입력 딕셔너리 → (1, 55) numpy 배열.

    T2_FEATURES[20:25] 위치에 출시 후 5개 피처가 삽입된다:
      log_exposure_days, overall_review_pct, log_recent_count,
      recent_review_pct, has_recent_reviews
    OHE 피처는 T2_FEATURES[25:55]에 위치.
    """
    row = _build_base_row(inp)

    # 출시 후 5개 피처: 최근 리뷰가 없으면 0/overall 값으로 대체
    r_cnt = float(inp["recent_count"]) if inp["has_recent"] else 0.0
    r_pct = float(inp["recent_pct"])   if inp["has_recent"] else float(inp["overall_pct"])
    row.update({
        "log_exposure_days": np.log1p(float(inp["exposure_days"])),
        "overall_review_pct": float(inp["overall_pct"]),
        "log_recent_count":   np.log1p(r_cnt),
        "recent_review_pct":  r_pct,
        "has_recent_reviews": float(int(inp["has_recent"])),
    })

    row = _add_ohe(row, inp)
    vec = [row[col] for col in T2_FEATURES]   # features.json 순서 보장
    return np.array(vec, dtype=np.float32).reshape(1, -1)


# ═══════════════════════════════════════════════════════════════════════════
#  유틸: 흑자 전환 시점 계산
# ═══════════════════════════════════════════════════════════════════════════
def calc_breakeven(
    pred_reviews: float,
    price: float,
    recent_count: float,
    exposure_days: float,
    dev_cost: float,
) -> tuple:
    """흑자 전환까지 남은 일수를 추정한다.

    가정:
    1. 일별 리뷰 증가율은 지수적으로 감소 (반감기 h = 365일 가정)
       future_reviews(T) = r0 × (h / ln2) × (1 − exp(−T × ln2 / h))
       여기서 r0 = recent_count / 30  (최근 30일 평균 일별 리뷰 수)
    2. 현재까지 누적된 리뷰 수는 예측 총량 × 지수 분율로 추정:
       frac_done = 1 − exp(−exposure_days / h)
       est_current_reviews = pred_reviews × frac_done
    3. 이분법(60 iter)으로 목표 매출 도달 시점 T를 수치적으로 풀이

    반환: (days_to_breakeven, current_revenue, total_revenue)
    """
    h = 365.0  # 감쇄 반감기 (일)

    frac_done          = 1.0 - np.exp(-exposure_days / h)
    est_current_reviews = pred_reviews * frac_done
    current_revenue    = est_current_reviews * price * BOXLEITER
    total_revenue      = pred_reviews * price * BOXLEITER

    if dev_cost <= current_revenue:
        return 0.0, current_revenue, total_revenue

    gap        = dev_cost - current_revenue
    daily_rate = max(recent_count / 30.0, 0.001)   # 0 나누기 방지

    # 이분법: gap = daily_rate × (h/ln2) × (1 − exp(−T × ln2/h)) × price × BOXLEITER
    lo, hi = 0.0, 365.0 * 50
    for _ in range(60):
        mid        = (lo + hi) / 2
        acc_rev    = daily_rate * (h / np.log(2)) * (1 - np.exp(-mid * np.log(2) / h)) \
                     * price * BOXLEITER
        if acc_rev < gap:
            lo = mid
        else:
            hi = mid

    days = (lo + hi) / 2
    if days > 365 * 30:
        days = float("inf")

    return days, current_revenue, total_revenue


# ═══════════════════════════════════════════════════════════════════════════
#  입력 검증
# ═══════════════════════════════════════════════════════════════════════════
def validate_inputs(inp: dict) -> list:
    """기본 sanity check. 오류 메시지 리스트 반환 (비어있으면 정상)."""
    errs = []
    if inp["price"] < 0:
        errs.append("가격은 0 이상이어야 합니다.")
    if not (2000 <= inp["release_year"] <= 2030):
        errs.append(f"출시 연도 {inp['release_year']}이(가) 유효 범위(2000~2030)를 벗어납니다.")
    if inp["lang_count"] < 1:
        errs.append("지원 언어 수는 1 이상이어야 합니다.")
    if not inp["genres"]:
        errs.append("장르를 1개 이상 선택하세요.")
    if not (inp["win"] or inp["mac"] or inp["linux"]):
        errs.append("플랫폼을 1개 이상 선택하세요.")
    return errs


# ═══════════════════════════════════════════════════════════════════════════
#  사이드바 — 공통 입력 폼 (트랙 1·2 공유)
# ═══════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.title("🎮 MarketScope")
    st.caption("Steam 인디 게임 매출 예측 도구")
    st.divider()

    # ── 기본 정보 ────────────────────────────────────────────────────────
    with st.expander("📦 기본 정보", expanded=True):
        currency = st.radio(
            "가격 입력 통화",
            options=["INR (루피)", "USD (달러)", "KRW (원)"],
            horizontal=True,
            help="학습 데이터는 인도 루피(INR) 기준입니다. 다른 통화 선택 시 자동 변환됩니다.",
        )

        if currency == "INR (루피)":
            price_input = st.number_input(
                "가격 (₹ INR)", min_value=0.0, value=1000.0, step=10.0,
                help="학습 데이터는 인도 루피(INR) 기준입니다. 다른 통화 선택 시 자동 변환됩니다.",
            )
            price = price_input
        elif currency == "USD (달러)":
            price_input = st.number_input(
                "가격 ($ USD)", min_value=0.0, value=12.0, step=0.5,
                help="학습 데이터는 인도 루피(INR) 기준입니다. 다른 통화 선택 시 자동 변환됩니다.",
            )
            price = price_input * USD_TO_INR
        else:  # KRW
            price_input = st.number_input(
                "가격 (₩ KRW)", min_value=0.0, value=13500.0, step=1000.0,
                help="학습 데이터는 인도 루피(INR) 기준입니다. 다른 통화 선택 시 자동 변환됩니다.",
            )
            price = price_input * KRW_TO_INR

        st.caption(f"≈ ₹{price:,.1f}로 변환되어 예측에 사용됩니다")

        age_rating = st.selectbox(
            "연령 등급",
            options=[0, 18], index=0,
            format_func=lambda x: "전체 이용가 (0)" if x == 0 else "성인용 (18+)",
        )
        c1, c2 = st.columns(2)
        release_year  = c1.number_input("출시 연도", min_value=2000, max_value=2030,
                                        value=2025, step=1)
        release_month = c2.selectbox("출시 월", options=list(range(1, 13)),
                                     format_func=lambda m: f"{m}월", index=3)

    # ── 장르 / 카테고리 ──────────────────────────────────────────────────
    with st.expander("🎯 장르 / 카테고리", expanded=True):
        sel_genre_disp = st.multiselect(
            "장르 (복수 선택 가능)",
            options=list(GENRE_OPTIONS.values()),
            default=["인디 (Indie)"],
        )
        selected_genres = [GENRE_DISPLAY_TO_KEY[d] for d in sel_genre_disp]

        sel_cat_disp = st.multiselect(
            "카테고리 (복수 선택 가능)",
            options=list(CAT_OPTIONS.values()),
            default=["싱글플레이어 (Single-player)", "Steam 도전과제 (Steam Achievements)"],
        )
        selected_cats = [CAT_DISPLAY_TO_KEY[d] for d in sel_cat_disp]

    # ── 지역화 / 플랫폼 ──────────────────────────────────────────────────
    with st.expander("🌍 지역화 / 플랫폼"):
        lang_count = st.number_input("지원 언어 수", min_value=1, max_value=100,
                                     value=5, step=1)
        # GDW는 선택된 장르에서 자동 계산 (사용자 직접 입력 불가)
        # 장르 선택 widget보다 뒤에서 계산되어야 하므로 selected_genres 사용
        _gdw_preview = compute_genre_dep_weight(selected_genres)
        _gdw_label   = {5: "5 (스토리 중심)", 3: "3 (전략/시뮬레이션)", 2: "2 (기본값)", 1: "1 (액션/레이싱/스포츠)"}
        st.info(
            f"**장르 의존도 가중치 (Genre_Dependency_Weight): {_gdw_label.get(_gdw_preview, str(_gdw_preview))}**\n\n"
            "선택한 장르에서 자동 계산됩니다 (직접 수정 불가).\n"
            "Adventure·RPG=5 / Strategy·Simulation=3 / Action·Racing·Sports=1 / 나머지=2 → 최댓값 적용",
            icon="ℹ️",
        )
        st.markdown("**플랫폼 지원**")
        pc1, pc2, pc3 = st.columns(3)
        win   = pc1.checkbox("Windows", value=True)
        mac   = pc2.checkbox("Mac",     value=False)
        linux = pc3.checkbox("Linux",   value=False)

    # ── 콘텐츠 규모 ──────────────────────────────────────────────────────
    with st.expander("📄 콘텐츠 규모"):
        desc_mode = st.radio("설명 글자 수", ["직접 입력", "텍스트 붙여넣기"], horizontal=True)
        if desc_mode == "직접 입력":
            desc_len = st.number_input("게임 설명 글자 수", min_value=0,
                                       max_value=5000, value=200, step=10)
        else:
            desc_text = st.text_area("게임 설명 텍스트 (자동 계산)", height=80,
                                     placeholder="Steam 스토어 설명을 붙여넣으세요...")
            desc_len  = len(desc_text)
            st.caption(f"현재 {desc_len:,}자  (캡핑 기준: {DESC_CAP}자)")

        title_mode = st.radio("타이틀 글자 수", ["직접 입력", "텍스트 입력"], horizontal=True)
        if title_mode == "직접 입력":
            title_len = st.number_input("게임 타이틀 글자 수", min_value=1,
                                        max_value=200, value=15, step=1)
        else:
            title_text = st.text_input("게임 타이틀", value="My Indie Game")
            title_len  = len(title_text)
            st.caption(f"현재 {title_len}자  (캡핑 기준: {TITLE_CAP}자)")

        dlc_count       = st.number_input("DLC 수", min_value=0, max_value=100, value=0, step=1)
        content_warning = st.checkbox("성인 콘텐츠 경고 있음")

    # ── 개발사 / 퍼블리셔 ────────────────────────────────────────────────
    with st.expander("🏢 개발사 / 퍼블리셔"):
        dev_games = st.number_input(
            "개발사 Steam 총 게임 수 (이 게임 포함)",
            min_value=1, max_value=500, value=1, step=1,
            help="같은 개발사 명의로 Steam에 등록된 전체 게임 수 (경험치 프록시).",
        )
        pub_games = st.number_input(
            "퍼블리셔 Steam 총 게임 수 (이 게임 포함)",
            min_value=1, max_value=500, value=1, step=1,
        )

    # ── 트랙 1 전용: 목표 긍정 비율 (Steam 등급 추정용) ──────────────────
    st.divider()
    st.markdown("**🏅 트랙 1 Steam 등급 추정**")
    target_pct = st.slider(
        "목표 긍정 비율 (%)", min_value=0, max_value=100, value=75,
        help="트랙 1은 리뷰 수만 예측합니다. 긍정 비율은 이 값을 사용해 등급을 추정합니다.",
    )

# GDW를 선택된 장르로 자동 계산
genre_dep_weight = compute_genre_dep_weight(selected_genres)

# 공통 입력 딕셔너리 조합
common_inp = dict(
    price=price, age_rating=age_rating,
    release_year=release_year, release_month=release_month,
    genre_dep_weight=genre_dep_weight, lang_count=lang_count,
    win=win, mac=mac, linux=linux,
    desc_len=desc_len, title_len=title_len,
    dlc=dlc_count, content_warning=content_warning,
    genres=selected_genres, cats=selected_cats,
    dev_games=dev_games, pub_games=pub_games,
)

errs = validate_inputs(common_inp)


# ═══════════════════════════════════════════════════════════════════════════
#  메인 영역 — 탭 구성
# ═══════════════════════════════════════════════════════════════════════════
tab1, tab2 = st.tabs(["🚀 트랙 1 — 출시 전 예측", "📊 트랙 2 — 출시 후 정밀 예측"])


# ───────────────────────────────────────────────────────────────────────────
#  탭 1: 트랙 1
# ───────────────────────────────────────────────────────────────────────────
with tab1:
    st.header("트랙 1 — 출시 전 매출 예측")
    st.caption(
        "출시 전 게임 정보(가격·장르·카테고리 등)만으로 예상 리뷰 수와 매출을 예측합니다. "
        f"모델 R² ≈ 0.58  |  피처 50개  |  Boxleiter 배율 {BOXLEITER}"
    )

    if errs:
        for e in errs:
            st.error(e)
    else:
        try:
            # 피처 벡터 구성 → 예측
            X1           = build_track1_vector(common_inp)
            pred_log     = float(t1_model.predict(X1)[0])
            pred_reviews = max(int(np.expm1(pred_log)), 0)
            pred_revenue = pred_reviews * price * BOXLEITER

            rating_lbl, rating_emoji = get_steam_rating(target_pct, pred_reviews)

            # ── 결과 카드 ──────────────────────────────────────────────────
            st.subheader("📈 예측 결과")
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("예상 전체 리뷰 수",   f"{pred_reviews:,}개")
            m2.metric("예상 매출 (추정)",     f"{pred_revenue:,.0f}")
            m3.metric("Steam 등급 (추정)",    f"{rating_emoji} {rating_lbl}",
                      help=f"목표 긍정 비율 {target_pct}% 기준")
            m4.metric("목표 긍정 비율 (입력)", f"{target_pct}%")

            # ── 매출 계산 근거 ─────────────────────────────────────────────
            with st.expander("💡 매출 계산 근거"):
                st.markdown(f"""
| 항목 | 값 |
|------|-----|
| 예측 리뷰 수 | {pred_reviews:,}개 |
| 가격 (Effective_Price) | {price:,.0f} |
| Boxleiter 배율 | {BOXLEITER} |
| **예상 매출** | **{pred_reviews:,} × {price:,.0f} × {BOXLEITER} = {pred_revenue:,.0f}** |

*Boxleiter method: 리뷰 1개당 약 {BOXLEITER}명의 구매자를 가정 (Steam 업계 경험칙)*
                """)

            # ── 입력 요약 ─────────────────────────────────────────────────
            st.divider()
            st.subheader("📋 입력 요약")
            summary_df = pd.DataFrame([
                ("가격",           f"{price:,.0f}"),
                ("연령 등급",      f"{age_rating}"),
                ("출시 연도/월",   f"{release_year}년 {release_month}월"),
                ("장르",           ", ".join(GENRE_KO.get(g, g) for g in selected_genres) or "(없음)"),
                ("카테고리 수",    f"{len(selected_cats)}개"),
                ("지원 언어 수",   f"{lang_count}개"),
                ("플랫폼",         " / ".join([p for p, v in [("Windows", win), ("Mac", mac), ("Linux", linux)] if v])),
                ("DLC 수",         f"{dlc_count}개"),
                ("성인 콘텐츠 경고", "있음" if content_warning else "없음"),
                ("개발사 게임 수", f"{dev_games}개"),
                ("퍼블리셔 게임 수", f"{pub_games}개"),
            ], columns=["항목", "값"])
            st.table(summary_df)

            st.info(
                "📌 트랙 1은 출시 전 정보만 사용해 불확실성이 높습니다 (R² ≈ 0.58).\n"
                "출시 후 리뷰 데이터가 생기면 **트랙 2**로 더 정밀한 예측이 가능합니다."
            )

        except Exception as e:
            st.error(f"예측 오류: {e}")
            st.exception(e)


# ───────────────────────────────────────────────────────────────────────────
#  탭 2: 트랙 2
# ───────────────────────────────────────────────────────────────────────────
with tab2:
    st.header("트랙 2 — 출시 후 정밀 예측 + 흑자 전환")
    st.caption(
        "출시 후 실제 리뷰 데이터를 반영해 예측을 보정하고 흑자 전환 시점을 추정합니다. "
        f"모델 R² ≈ 0.79  |  피처 55개 (트랙1 + 출시후 5개)"
    )

    # ── 출시 후 추가 입력 ─────────────────────────────────────────────────
    st.subheader("📥 출시 후 데이터 입력")
    col_left, col_right = st.columns(2)

    with col_left:
        exposure_days = st.number_input(
            "출시 후 경과일 (Market_Exposure_Days)",
            min_value=1, max_value=15000, value=180, step=1,
            help="Steam 출시일로부터 오늘까지의 일수",
        )
        overall_pct = st.slider(
            "현재 전체 긍정 비율 (%)", 0, 100, 75,
            help="Steam overall_review_% — Steam 페이지의 누적 긍정 리뷰 비율",
        )
        has_recent = st.checkbox("최근 리뷰 데이터 있음", value=True,
                                 help="체크 해제 시 최근 리뷰 수=0, 최근 긍정 비율=전체 비율로 대체")

    with col_right:
        recent_count = st.number_input(
            "최근 리뷰 수",
            min_value=0, max_value=500_000, value=50, step=1,
            disabled=not has_recent,
            help="Steam recent_review_count (최근 기간 내 리뷰 수)",
        )
        recent_pct = st.slider(
            "최근 긍정 비율 (%)", 0, 100, 75,
            disabled=not has_recent,
            help="비활성 시 전체 긍정 비율로 자동 대체",
        )
        dev_currency = st.radio(
            "개발 비용 입력 통화",
            options=["INR (루피)", "USD (달러)", "KRW (원)"],
            horizontal=True,
            key="dev_currency",
            help="학습 데이터는 인도 루피(INR) 기준입니다. 다른 통화 선택 시 자동 변환됩니다.",
        )
        if dev_currency == "INR (루피)":
            dev_cost_input = st.number_input(
                "총 개발 비용 (₹ INR)", min_value=0.0, value=6_150_000.0, step=100_000.0,
                format="%.0f", help="0 입력 시 흑자 전환 계산 생략.",
            )
            dev_cost = dev_cost_input
        elif dev_currency == "USD (달러)":
            dev_cost_input = st.number_input(
                "총 개발 비용 ($ USD)", min_value=0.0, value=74_000.0, step=1_000.0,
                format="%.0f", help="0 입력 시 흑자 전환 계산 생략.",
            )
            dev_cost = dev_cost_input * USD_TO_INR
        else:  # KRW
            dev_cost_input = st.number_input(
                "총 개발 비용 (₩ KRW)", min_value=0.0, value=100_000_000.0, step=1_000_000.0,
                format="%.0f", help="0 입력 시 흑자 전환 계산 생략.",
            )
            dev_cost = dev_cost_input * KRW_TO_INR
        st.caption(f"≈ ₹{dev_cost:,.0f}로 변환되어 계산에 사용됩니다")

    st.divider()

    if errs:
        for e in errs:
            st.error(e)
    else:
        # 트랙 2 입력 딕셔너리 구성
        t2_inp = {
            **common_inp,
            "exposure_days": exposure_days,
            "overall_pct":   overall_pct,
            "has_recent":    has_recent,
            "recent_count":  recent_count if has_recent else 0,
            "recent_pct":    recent_pct   if has_recent else overall_pct,
        }

        try:
            # 트랙 1 예측 (비교 기준)
            X1          = build_track1_vector(common_inp)
            t1_log      = float(t1_model.predict(X1)[0])
            t1_reviews  = max(int(np.expm1(t1_log)), 0)
            t1_revenue  = t1_reviews * price * BOXLEITER

            # 트랙 2 예측
            X2          = build_track2_vector(t2_inp)
            t2_log      = float(t2_model.predict(X2)[0])
            t2_reviews  = max(int(np.expm1(t2_log)), 0)
            t2_revenue  = t2_reviews * price * BOXLEITER

            # ── 정밀 예측 결과 카드 ───────────────────────────────────────
            st.subheader("📈 정밀 예측 결과")
            mc1, mc2, mc3, mc4 = st.columns(4)
            mc1.metric(
                "정밀 예측 리뷰 수", f"{t2_reviews:,}개",
                delta=f"{t2_reviews - t1_reviews:+,}개 vs 트랙1",
            )
            mc2.metric(
                "예상 매출 (추정)", f"{t2_revenue:,.0f}",
                delta=f"{t2_revenue - t1_revenue:+,.0f}",
            )
            rating2, emoji2 = get_steam_rating(overall_pct, t2_reviews)
            mc3.metric("Steam 등급", f"{emoji2} {rating2}")
            mc4.metric("현재 긍정 비율", f"{overall_pct}%")

            # ── 흑자 전환 시점 ────────────────────────────────────────────
            st.divider()
            st.subheader("💰 흑자 전환 시점 추정")

            # 일별 리뷰 속도 산정: has_recent가 없으면 전체 예측량 / 경과일로 대체
            eff_recent = float(recent_count) if has_recent else max(t2_reviews / max(exposure_days, 1), 0.1)

            days_bep, cur_rev, tot_rev = calc_breakeven(
                pred_reviews=t2_reviews,
                price=price,
                recent_count=eff_recent,
                exposure_days=exposure_days,
                dev_cost=dev_cost,
            )

            # 가정 설명
            with st.expander("📐 추정 모델 가정 보기"):
                st.markdown(f"""
**감쇄 모델 (지수 감소, 반감기 365일)**

```
현재 일별 리뷰 속도  r₀  = 최근 리뷰 수 / 30  = {eff_recent:.2f} / 30 = {eff_recent/30:.3f} 개/일
현재까지 누적 리뷰 추정  = 예측 총량 × (1 − exp(−경과일 / 365))
미래 T일간 누적 리뷰  = r₀ × (365 / ln2) × (1 − exp(−T × ln2 / 365))
흑자 전환 조건  : 현재 매출 + 미래 매출  ≥  개발 비용
```

*단순 선형·로그 모델보다 지수 감소가 게임 리뷰 시계열에 더 현실적입니다.
마케팅 이벤트, 할인 세일, 콘텐츠 업데이트에 의한 급등은 반영되지 않습니다.*
                """)

            # 흑자 전환 지표 카드
            bc1, bc2, bc3 = st.columns(3)
            bc1.metric("현재 추정 누적 매출", f"{cur_rev:,.0f}")
            bc2.metric("예상 총 평생 매출",   f"{tot_rev:,.0f}")
            bc3.metric("총 개발 비용",         f"{dev_cost:,.0f}")

            st.divider()

            if dev_cost <= 0:
                st.success("개발 비용이 0으로 설정되었습니다. 흑자 전환 계산을 생략합니다.")
            elif days_bep == 0:
                st.success(
                    f"✅ **이미 흑자!**  현재 누적 매출 추정치({cur_rev:,.0f})가 "
                    f"개발 비용({dev_cost:,.0f})을 초과했습니다."
                )
            elif days_bep == float("inf"):
                st.error(
                    "❌ 현재 리뷰 추세로는 개발 비용 회수가 어렵습니다.\n\n"
                    "**제안**: 가격 인상 / 마케팅 강화 / DLC 출시 / 플랫폼 확장을 검토하세요."
                )
            else:
                months_bep = days_bep / 30
                st.success(
                    f"⏱ **오늘부터 약 {days_bep:.0f}일 ({months_bep:.1f}개월) 후 흑자 전환 예상**"
                )

            # ── 트랙 1 vs 트랙 2 비교 ─────────────────────────────────────
            st.divider()
            st.subheader("🔄 트랙 1 vs 트랙 2 예측 비교")
            cmp_df = pd.DataFrame({
                "항목":            ["예측 리뷰 수", "예상 매출", "모델 R²"],
                "트랙 1 (출시 전)": [f"{t1_reviews:,}개", f"{t1_revenue:,.0f}", "≈ 0.58"],
                "트랙 2 (출시 후)": [f"{t2_reviews:,}개", f"{t2_revenue:,.0f}", "≈ 0.79"],
                "변화":            [
                    f"{t2_reviews - t1_reviews:+,}개",
                    f"{t2_revenue - t1_revenue:+,.0f}",
                    "정밀도 향상 (+35%)",
                ],
            })
            st.table(cmp_df)

            st.info(
                "📌 트랙 2는 실제 리뷰 데이터를 반영해 예측 정확도가 크게 향상됩니다 (R² ≈ 0.79).\n"
                "흑자 전환 계산은 **지수 감소 모델** 기반 추정치이며, "
                "실제 마케팅 효과나 갑작스러운 바이럴은 반영되지 않습니다."
            )

        except Exception as e:
            st.error(f"예측 오류: {e}")
            st.exception(e)
