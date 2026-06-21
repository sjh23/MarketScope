import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import font_manager
import seaborn as sns


def _resolve_data_path(base_dir: Path, data_arg: str) -> Path:
    p = (base_dir / data_arg).resolve() if not Path(data_arg).is_absolute() else Path(data_arg)
    if p.exists():
        return p
    for name in ["steam_final_analysis.csv", "steam_final_analysis_paid_only.csv", "steam_data.csv", "steam-games.csv"]:
        cand = (base_dir / name).resolve()
        if cand.exists():
            return cand
    raise FileNotFoundError(
        "입력 CSV를 찾을 수 없습니다.\n"
        f"- 요청한 경로: {p}\n"
        "해결: --data에 실제 CSV 파일명을 지정하세요."
    )


def _pick_korean_font() -> None:
    preferred = ["Malgun Gothic", "NanumGothic", "Apple SD Gothic Neo", "Noto Sans CJK KR", "Noto Sans KR"]
    installed = {f.name.lower() for f in font_manager.fontManager.ttflist}
    chosen = next((f for f in preferred if f.lower() in installed), None)
    if chosen:
        plt.rcParams["font.family"] = "sans-serif"
        plt.rcParams["font.sans-serif"] = [chosen, "DejaVu Sans", "sans-serif"]
    else:
        plt.rcParams["font.family"] = ["DejaVu Sans", "sans-serif"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="무료/초저가 제거 전후 가격-매출 산점도 비교")
    p.add_argument("--data", type=str, default="steam_final_analysis.csv", help="입력 CSV 경로")
    p.add_argument("--out", type=str, default="07_데이터정제_산점도_진짜최종.png", help="저장 PNG 파일명/경로")
    p.add_argument("--usd-multiplier", type=float, default=0.012, help="Estimated_Revenue -> USD 변환 배수")
    p.add_argument("--min-price", type=float, default=0.99, help="유료 필터 기준(기본 0.99)")
    p.add_argument("--max-points", type=int, default=150000, help="표시할 최대 점(많으면 샘플링)")
    p.add_argument("--seed", type=int, default=42, help="샘플링 시드")
    return p.parse_args()


def _downsample_df(df: pd.DataFrame, max_points: int, seed: int) -> pd.DataFrame:
    if max_points <= 0 or len(df) <= max_points:
        return df
    return df.sample(n=int(max_points), random_state=int(seed))


_NUM_RE = re.compile(r"([-+]?\d[\d,]*\.?\d*)")


def _parse_price_series_to_float(s: pd.Series) -> pd.Series:
    s_str = s.astype("string")
    free_mask = s_str.str.strip().str.lower().isin(["free", "free to play", "free-to-play", "무료", "0", "0.0"])
    extracted = s_str.str.extract(_NUM_RE, expand=False)
    extracted = extracted.str.replace(",", "", regex=False)
    out = pd.to_numeric(extracted, errors="coerce")
    out = out.where(~free_mask, 0.0)
    return out


def _infer_price_unit_and_convert_to_usd(price_raw: pd.Series) -> pd.Series:
    x = pd.to_numeric(price_raw, errors="coerce").replace([np.inf, -np.inf], np.nan)
    pos = x[(x > 0) & x.notna()]
    if len(pos) == 0:
        return x.fillna(0.0).clip(lower=0.0)
    p99 = float(pos.quantile(0.99))
    if p99 > 200.0:
        return (x / 100.0).fillna(0.0).clip(lower=0.0)
    return x.fillna(0.0).clip(lower=0.0)


def _pick_price_usd(df: pd.DataFrame) -> pd.Series:
    if "Effective_Price" in df.columns:
        s = pd.to_numeric(df["Effective_Price"], errors="coerce")
        if s.notna().any():
            return s.fillna(0.0).clip(lower=0.0)
    for col in ["discounted_price", "original_price"]:
        if col in df.columns:
            parsed = _parse_price_series_to_float(df[col])
            if parsed.notna().any():
                return _infer_price_unit_and_convert_to_usd(parsed)
    raise KeyError("가격 컬럼을 찾지 못했습니다. 후보: Effective_Price / discounted_price / original_price")


def _pick_revenue_usd(df: pd.DataFrame, usd_multiplier: float) -> pd.Series:
    for col in ["Estimated_Revenue", "estimated_revenue", "추정 매출"]:
        if col in df.columns:
            est = pd.to_numeric(df[col], errors="coerce").replace([np.inf, -np.inf], np.nan)
            return (est.fillna(0.0).clip(lower=0.0) * float(usd_multiplier)).astype(float)
    raise KeyError("추정 매출 컬럼을 찾지 못했습니다. 후보: Estimated_Revenue / estimated_revenue")


def main() -> None:
    args = parse_args()
    base_dir = Path(__file__).resolve().parent
    data_path = _resolve_data_path(base_dir, args.data)
    out_path = (base_dir / args.out).resolve() if not Path(args.out).is_absolute() else Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    df_raw = pd.read_csv(data_path, low_memory=False)
    price_usd = _pick_price_usd(df_raw)
    revenue_usd = _pick_revenue_usd(df_raw, args.usd_multiplier)

    df = pd.DataFrame({"price": price_usd, "revenue_usd": revenue_usd})
    df["log_price"] = np.log1p(df["price"].to_numpy(dtype=float))
    df["log_revenue"] = np.log1p(df["revenue_usd"].to_numpy(dtype=float))

    df_before = _downsample_df(df, args.max_points, args.seed)
    df_after = _downsample_df(df[df["price"] >= float(args.min_price)], args.max_points, args.seed)

    print(len(df_after))

    plt.rcParams["figure.facecolor"] = "#FFFFFF"
    plt.rcParams["axes.facecolor"] = "#FFFFFF"
    plt.rcParams["savefig.facecolor"] = "#FFFFFF"
    plt.rcParams["axes.unicode_minus"] = False
    _pick_korean_font()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6), facecolor="#FFFFFF")
    for ax in (ax1, ax2):
        ax.set_facecolor("#FFFFFF")
        ax.grid(color="#E6E6E6", linewidth=0.8)

    sns.scatterplot(data=df_before, x="log_price", y="log_revenue", alpha=0.1, s=5, color="royalblue", ax=ax1)
    ax1.set_title("Before", fontweight="bold")
    ax1.set_xlabel("log1p(가격)")
    ax1.set_ylabel("log1p(매출 USD)")
    ax1.set_xlim(-0.1, 5)

    sns.scatterplot(data=df_after, x="log_price", y="log_revenue", alpha=0.3, s=10, color="royalblue", ax=ax2)
    ax2.set_title("After (price ≥ 0.99)", fontweight="bold")
    ax2.set_xlabel("log1p(가격)")
    ax2.set_ylabel("log1p(매출 USD)")
    ax2.set_xlim(0.5, 5)

    plt.autoscale(enable=True)
    ax1.set_xlim(-0.1, 5)
    ax2.set_xlim(0.5, 5)

    fig.tight_layout()
    fig.savefig(out_path, dpi=240, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()

# END_MARKER_DO_NOT_APPEND
import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import font_manager
import seaborn as sns


def _resolve_data_path(base_dir: Path, data_arg: str) -> Path:
    p = (base_dir / data_arg).resolve() if not Path(data_arg).is_absolute() else Path(data_arg)
    if p.exists():
        return p

    for name in ["steam_final_analysis.csv", "steam_final_analysis_paid_only.csv", "steam_data.csv", "steam-games.csv"]:
        cand = (base_dir / name).resolve()
        if cand.exists():
            return cand

    raise FileNotFoundError(
        "입력 CSV를 찾을 수 없습니다.\n"
        f"- 요청한 경로: {p}\n"
        "해결: --data에 실제 CSV 파일명을 지정하세요."
    )


def _pick_korean_font() -> None:
    preferred = ["Malgun Gothic", "NanumGothic", "Apple SD Gothic Neo", "Noto Sans CJK KR", "Noto Sans KR"]
    installed = {f.name.lower() for f in font_manager.fontManager.ttflist}
    chosen = next((f for f in preferred if f.lower() in installed), None)
    if chosen:
        plt.rcParams["font.family"] = "sans-serif"
        plt.rcParams["font.sans-serif"] = [chosen, "DejaVu Sans", "sans-serif"]
    else:
        plt.rcParams["font.family"] = ["DejaVu Sans", "sans-serif"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="무료/초저가 제거 전후 가격-매출 산점도 비교")
    p.add_argument("--data", type=str, default="steam_final_analysis.csv", help="입력 CSV 경로")
    p.add_argument("--out", type=str, default="07_데이터정제_산점도_진짜최종.png", help="저장 PNG 파일명/경로")
    p.add_argument("--usd-multiplier", type=float, default=0.012, help="Estimated_Revenue -> USD 변환 배수")
    p.add_argument("--min-price", type=float, default=0.99, help="유료 필터 기준(기본 0.99)")
    p.add_argument("--max-points", type=int, default=150000, help="표시할 최대 점(많으면 샘플링)")
    p.add_argument("--seed", type=int, default=42, help="샘플링 시드")
    return p.parse_args()


def _downsample_df(df: pd.DataFrame, max_points: int, seed: int) -> pd.DataFrame:
    if max_points <= 0 or len(df) <= max_points:
        return df
    return df.sample(n=int(max_points), random_state=int(seed))


_NUM_RE = re.compile(r"([-+]?\d[\d,]*\.?\d*)")


def _parse_price_series_to_float(s: pd.Series) -> pd.Series:
    s_str = s.astype("string")
    free_mask = s_str.str.strip().str.lower().isin(["free", "free to play", "free-to-play", "무료", "0", "0.0"])
    extracted = s_str.str.extract(_NUM_RE, expand=False)
    extracted = extracted.str.replace(",", "", regex=False)
    out = pd.to_numeric(extracted, errors="coerce")
    out = out.where(~free_mask, 0.0)
    return out


def _infer_price_unit_and_convert_to_usd(price_raw: pd.Series) -> pd.Series:
    x = pd.to_numeric(price_raw, errors="coerce").replace([np.inf, -np.inf], np.nan)
    pos = x[(x > 0) & x.notna()]
    if len(pos) == 0:
        return x.fillna(0.0).clip(lower=0.0)

    p99 = float(pos.quantile(0.99))
    if p99 > 200.0:
        return (x / 100.0).fillna(0.0).clip(lower=0.0)
    return x.fillna(0.0).clip(lower=0.0)


def _pick_price_usd(df: pd.DataFrame) -> pd.Series:
    if "Effective_Price" in df.columns:
        s = pd.to_numeric(df["Effective_Price"], errors="coerce")
        if s.notna().any():
            return s.fillna(0.0).clip(lower=0.0)

    for col in ["discounted_price", "original_price"]:
        if col in df.columns:
            parsed = _parse_price_series_to_float(df[col])
            if parsed.notna().any():
                return _infer_price_unit_and_convert_to_usd(parsed)

    raise KeyError("가격 컬럼을 찾지 못했습니다. 후보: Effective_Price / discounted_price / original_price")


def _pick_revenue_usd(df: pd.DataFrame, usd_multiplier: float) -> pd.Series:
    for col in ["Estimated_Revenue", "estimated_revenue", "추정 매출"]:
        if col in df.columns:
            est = pd.to_numeric(df[col], errors="coerce").replace([np.inf, -np.inf], np.nan)
            return (est.fillna(0.0).clip(lower=0.0) * float(usd_multiplier)).astype(float)
    raise KeyError("추정 매출 컬럼을 찾지 못했습니다. 후보: Estimated_Revenue / estimated_revenue")


def main() -> None:
    args = parse_args()
    base_dir = Path(__file__).resolve().parent
    data_path = _resolve_data_path(base_dir, args.data)
    out_path = (base_dir / args.out).resolve() if not Path(args.out).is_absolute() else Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    df_raw = pd.read_csv(data_path, low_memory=False)
    price_usd = _pick_price_usd(df_raw)
    revenue_usd = _pick_revenue_usd(df_raw, args.usd_multiplier)

    df = pd.DataFrame({"price": price_usd, "revenue_usd": revenue_usd})
    df["log_price"] = np.log1p(df["price"].to_numpy(dtype=float))
    df["log_revenue"] = np.log1p(df["revenue_usd"].to_numpy(dtype=float))

    df_before = _downsample_df(df, args.max_points, args.seed)
    df_after = _downsample_df(df[df["price"] >= float(args.min_price)], args.max_points, args.seed)

    # 필터링 검증(요구사항)
    print(len(df_after))

    plt.rcParams["figure.facecolor"] = "#FFFFFF"
    plt.rcParams["axes.facecolor"] = "#FFFFFF"
    plt.rcParams["savefig.facecolor"] = "#FFFFFF"
    plt.rcParams["axes.unicode_minus"] = False
    _pick_korean_font()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6), facecolor="#FFFFFF")
    for ax in (ax1, ax2):
        ax.set_facecolor("#FFFFFF")
        ax.grid(color="#E6E6E6", linewidth=0.8)

    sns.scatterplot(data=df_before, x="log_price", y="log_revenue", alpha=0.1, s=5, color="royalblue", ax=ax1)
    ax1.set_title("Before", fontweight="bold")
    ax1.set_xlabel("log1p(가격)")
    ax1.set_ylabel("log1p(매출 USD)")
    ax1.set_xlim(-0.1, 5)

    sns.scatterplot(data=df_after, x="log_price", y="log_revenue", alpha=0.3, s=10, color="royalblue", ax=ax2)
    ax2.set_title("After (price ≥ 0.99)", fontweight="bold")
    ax2.set_xlabel("log1p(가격)")
    ax2.set_ylabel("log1p(매출 USD)")
    ax2.set_xlim(0.5, 5)

    # 축 고정 해제(요구사항) + xlim은 요구대로 유지
    plt.autoscale(enable=True)
    ax1.set_xlim(-0.1, 5)
    ax2.set_xlim(0.5, 5)

    fig.tight_layout()
    fig.savefig(out_path, dpi=240, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)

    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import font_manager
import seaborn as sns


def _resolve_data_path(base_dir: Path, data_arg: str) -> Path:
    p = (base_dir / data_arg).resolve() if not Path(data_arg).is_absolute() else Path(data_arg)
    if p.exists():
        return p

    for name in ["steam_final_analysis.csv", "steam_final_analysis_paid_only.csv", "steam_data.csv", "steam-games.csv"]:
        cand = (base_dir / name).resolve()
        if cand.exists():
            return cand

    raise FileNotFoundError(
        "입력 CSV를 찾을 수 없습니다.\n"
        f"- 요청한 경로: {p}\n"
        "해결: --data에 실제 CSV 파일명을 지정하세요."
    )


def _pick_korean_font() -> None:
    preferred = ["Malgun Gothic", "NanumGothic", "Apple SD Gothic Neo", "Noto Sans CJK KR", "Noto Sans KR"]
    installed = {f.name.lower() for f in font_manager.fontManager.ttflist}
    chosen = next((f for f in preferred if f.lower() in installed), None)
    if chosen:
        plt.rcParams["font.family"] = "sans-serif"
        plt.rcParams["font.sans-serif"] = [chosen, "DejaVu Sans", "sans-serif"]
    else:
        plt.rcParams["font.family"] = ["DejaVu Sans", "sans-serif"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="무료/초저가 제거 전후 가격-매출 산점도 비교")
    p.add_argument("--data", type=str, default="steam_final_analysis.csv", help="입력 CSV 경로")
    p.add_argument("--out", type=str, default="07_데이터정제_산점도_진짜최종.png", help="저장 PNG 파일명/경로")
    p.add_argument("--usd-multiplier", type=float, default=0.012, help="Estimated_Revenue -> USD 변환 배수")
    p.add_argument("--min-price", type=float, default=0.99, help="유료 필터 기준(기본 0.99)")
    p.add_argument("--max-points", type=int, default=150000, help="표시할 최대 점(많으면 샘플링)")
    p.add_argument("--seed", type=int, default=42, help="샘플링 시드")
    return p.parse_args()


def _downsample_df(df: pd.DataFrame, max_points: int, seed: int) -> pd.DataFrame:
    if max_points <= 0 or len(df) <= max_points:
        return df
    return df.sample(n=int(max_points), random_state=int(seed))


_NUM_RE = re.compile(r"[-+]?\d[\d,]*\.?\d*")


def _parse_price_series_to_float(s: pd.Series) -> pd.Series:
    s_str = s.astype("string")
    free_mask = s_str.str.strip().str.lower().isin(["free", "free to play", "free-to-play", "무료", "0", "0.0"])
    extracted = s_str.str.extract(_NUM_RE, expand=False)
    extracted = extracted.str.replace(",", "", regex=False)
    out = pd.to_numeric(extracted, errors="coerce")
    out = out.where(~free_mask, 0.0)
    return out


def _infer_price_unit_and_convert_to_usd(price_raw: pd.Series) -> pd.Series:
    x = pd.to_numeric(price_raw, errors="coerce").replace([np.inf, -np.inf], np.nan)
    pos = x[(x > 0) & x.notna()]
    if len(pos) == 0:
        return x.fillna(0.0).clip(lower=0.0)

    p99 = float(pos.quantile(0.99))
    if p99 > 200.0:
        return (x / 100.0).fillna(0.0).clip(lower=0.0)
    return x.fillna(0.0).clip(lower=0.0)


def _pick_price_usd(df: pd.DataFrame) -> pd.Series:
    if "Effective_Price" in df.columns:
        s = pd.to_numeric(df["Effective_Price"], errors="coerce")
        if s.notna().any():
            return s.fillna(0.0).clip(lower=0.0)

    for col in ["discounted_price", "original_price"]:
        if col in df.columns:
            parsed = _parse_price_series_to_float(df[col])
            if parsed.notna().any():
                return _infer_price_unit_and_convert_to_usd(parsed)

    raise KeyError("가격 컬럼을 찾지 못했습니다. 후보: Effective_Price / discounted_price / original_price")


def _pick_revenue_usd(df: pd.DataFrame, usd_multiplier: float) -> pd.Series:
    for col in ["Estimated_Revenue", "estimated_revenue", "추정 매출"]:
        if col in df.columns:
            est = pd.to_numeric(df[col], errors="coerce").replace([np.inf, -np.inf], np.nan)
            return (est.fillna(0.0).clip(lower=0.0) * float(usd_multiplier)).astype(float)
    raise KeyError("추정 매출 컬럼을 찾지 못했습니다. 후보: Estimated_Revenue / estimated_revenue")


def main() -> None:
    args = parse_args()
    base_dir = Path(__file__).resolve().parent
    data_path = _resolve_data_path(base_dir, args.data)
    out_path = (base_dir / args.out).resolve() if not Path(args.out).is_absolute() else Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    df_raw = pd.read_csv(data_path, low_memory=False)
    price_usd = _pick_price_usd(df_raw)
    revenue_usd = _pick_revenue_usd(df_raw, args.usd_multiplier)

    df = pd.DataFrame({"price": price_usd, "revenue_usd": revenue_usd})
    df["log_price"] = np.log1p(df["price"].to_numpy(dtype=float))
    df["log_revenue"] = np.log1p(df["revenue_usd"].to_numpy(dtype=float))

    df_before = _downsample_df(df, args.max_points, args.seed)
    df_after = _downsample_df(df[df["price"] >= float(args.min_price)], args.max_points, args.seed)

    # 필터링 검증(요구사항)
    print(len(df_after))

    plt.rcParams["figure.facecolor"] = "#FFFFFF"
    plt.rcParams["axes.facecolor"] = "#FFFFFF"
    plt.rcParams["savefig.facecolor"] = "#FFFFFF"
    plt.rcParams["axes.unicode_minus"] = False
    _pick_korean_font()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6), facecolor="#FFFFFF")
    for ax in (ax1, ax2):
        ax.set_facecolor("#FFFFFF")
        ax.grid(color="#E6E6E6", linewidth=0.8)

    sns.scatterplot(data=df_before, x="log_price", y="log_revenue", alpha=0.1, s=5, color="royalblue", ax=ax1)
    ax1.set_title("Before", fontweight="bold")
    ax1.set_xlabel("log1p(가격)")
    ax1.set_ylabel("log1p(매출 USD)")
    ax1.set_xlim(-0.1, 5)

    sns.scatterplot(data=df_after, x="log_price", y="log_revenue", alpha=0.3, s=10, color="royalblue", ax=ax2)
    ax2.set_title("After (price ≥ 0.99)", fontweight="bold")
    ax2.set_xlabel("log1p(가격)")
    ax2.set_ylabel("log1p(매출 USD)")
    ax2.set_xlim(0.5, 5)

    # 축 고정 해제(요구사항) + xlim은 요구대로 유지
    plt.autoscale(enable=True)
    ax1.set_xlim(-0.1, 5)
    ax2.set_xlim(0.5, 5)

    fig.tight_layout()
    fig.savefig(out_path, dpi=240, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)

    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import font_manager
import seaborn as sns


def _resolve_data_path(base_dir: Path, data_arg: str) -> Path:
    p = (base_dir / data_arg).resolve() if not Path(data_arg).is_absolute() else Path(data_arg)
    if p.exists():
        return p

    for name in ["steam_final_analysis.csv", "steam_final_analysis_paid_only.csv", "steam_data.csv", "steam-games.csv"]:
        cand = (base_dir / name).resolve()
        if cand.exists():
            return cand

    raise FileNotFoundError(
        "입력 CSV를 찾을 수 없습니다.\n"
        f"- 요청한 경로: {p}\n"
        "해결: --data에 실제 CSV 파일명을 지정하세요."
    )


def _pick_korean_font() -> None:
    preferred = ["Malgun Gothic", "NanumGothic", "Apple SD Gothic Neo", "Noto Sans CJK KR", "Noto Sans KR"]
    installed = {f.name.lower() for f in font_manager.fontManager.ttflist}
    chosen = next((f for f in preferred if f.lower() in installed), None)
    if chosen:
        plt.rcParams["font.family"] = "sans-serif"
        plt.rcParams["font.sans-serif"] = [chosen, "DejaVu Sans", "sans-serif"]
    else:
        plt.rcParams["font.family"] = ["DejaVu Sans", "sans-serif"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="무료/초저가 제거 전후 가격-매출 산점도 비교")
    p.add_argument("--data", type=str, default="steam_final_analysis.csv", help="입력 CSV 경로")
    p.add_argument("--out", type=str, default="07_데이터정제_산점도_진짜최종.png", help="저장 PNG 파일명/경로")
    p.add_argument("--usd-multiplier", type=float, default=0.012, help="Estimated_Revenue -> USD 변환 배수")
    p.add_argument("--min-price", type=float, default=0.99, help="유료 필터 기준(기본 0.99)")
    p.add_argument("--max-points", type=int, default=150000, help="표시할 최대 점(많으면 샘플링)")
    p.add_argument("--seed", type=int, default=42, help="샘플링 시드")
    return p.parse_args()


def _downsample_df(df: pd.DataFrame, max_points: int, seed: int) -> pd.DataFrame:
    if max_points <= 0 or len(df) <= max_points:
        return df
    return df.sample(n=int(max_points), random_state=int(seed))


_NUM_RE = re.compile(r"[-+]?\d[\d,]*\.?\d*")


def _parse_price_series_to_float(s: pd.Series) -> pd.Series:
    """
    'Free', '₹3,999.00', '$19.99', '1,999' 같은 문자열을 float로 파싱.
    파싱 불가 -> NaN.
    """
    s_str = s.astype("string")
    free_mask = s_str.str.strip().str.lower().isin(["free", "free to play", "free-to-play", "무료", "0", "0.0"])

    extracted = s_str.str.extract(_NUM_RE, expand=False)
    extracted = extracted.str.replace(",", "", regex=False)
    out = pd.to_numeric(extracted, errors="coerce")
    out = out.where(~free_mask, 0.0)
    return out


def _infer_price_unit_and_convert_to_usd(price_raw: pd.Series) -> pd.Series:
    """
    steam_final_analysis.csv의 가격은 보통 '₹3,999.00'처럼 들어있고
    값이 3999 == $39.99처럼 센트 단위(= /100)로 보이는 케이스가 많다.

    휴리스틱:
    - 유효값(>0) 99퍼센타일이 200보다 크면 /100 적용.
    - 아니면 그대로 사용.
    """
    x = pd.to_numeric(price_raw, errors="coerce").replace([np.inf, -np.inf], np.nan)
    pos = x[(x > 0) & x.notna()]
    if len(pos) == 0:
        return x.fillna(0.0).clip(lower=0.0)

    p99 = float(pos.quantile(0.99))
    if p99 > 200.0:
        return (x / 100.0).fillna(0.0).clip(lower=0.0)
    return x.fillna(0.0).clip(lower=0.0)


def _pick_price_usd(df: pd.DataFrame) -> pd.Series:
    """
    우선순위:
    1) Effective_Price (paid_only에 존재, 이미 숫자일 가능성 높음)
    2) discounted_price (steam_final_analysis에 존재, 문자열/Free 혼재)
    3) original_price (문자열)
    """
    if "Effective_Price" in df.columns:
        s = pd.to_numeric(df["Effective_Price"], errors="coerce")
        if s.notna().any():
            return s.fillna(0.0).clip(lower=0.0)

    for col in ["discounted_price", "original_price"]:
        if col in df.columns:
            parsed = _parse_price_series_to_float(df[col])
            if parsed.notna().any():
                return _infer_price_unit_and_convert_to_usd(parsed)

    raise KeyError("가격 컬럼을 찾지 못했습니다. 후보: Effective_Price / discounted_price / original_price")


def _pick_revenue_usd(df: pd.DataFrame, usd_multiplier: float) -> pd.Series:
    for col in ["Estimated_Revenue", "estimated_revenue", "추정 매출"]:
        if col in df.columns:
            est = pd.to_numeric(df[col], errors="coerce").replace([np.inf, -np.inf], np.nan)
            return (est.fillna(0.0).clip(lower=0.0) * float(usd_multiplier)).astype(float)
    raise KeyError("추정 매출 컬럼을 찾지 못했습니다. 후보: Estimated_Revenue / estimated_revenue")


def main() -> None:
    args = parse_args()
    base_dir = Path(__file__).resolve().parent
    data_path = _resolve_data_path(base_dir, args.data)
    out_path = (base_dir / args.out).resolve() if not Path(args.out).is_absolute() else Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    df_raw = pd.read_csv(data_path, low_memory=False)
    price_usd = _pick_price_usd(df_raw)
    revenue_usd = _pick_revenue_usd(df_raw, args.usd_multiplier)

    df = pd.DataFrame(
        {
            "price": price_usd,
            "revenue_usd": revenue_usd,
        }
    )
    df["log_price"] = np.log1p(df["price"].to_numpy(dtype=float))
    df["log_revenue"] = np.log1p(df["revenue_usd"].to_numpy(dtype=float))

    df_before = _downsample_df(df, args.max_points, args.seed)
    df_after = _downsample_df(df[df["price"] >= float(args.min_price)], args.max_points, args.seed)

    # 필터링 검증(요구사항)
    print(len(df_after))

    plt.rcParams["figure.facecolor"] = "#FFFFFF"
    plt.rcParams["axes.facecolor"] = "#FFFFFF"
    plt.rcParams["savefig.facecolor"] = "#FFFFFF"
    plt.rcParams["axes.unicode_minus"] = False
    _pick_korean_font()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6), facecolor="#FFFFFF")
    for ax in (ax1, ax2):
        ax.set_facecolor("#FFFFFF")
        ax.grid(color="#E6E6E6", linewidth=0.8)

    sns.scatterplot(data=df_before, x="log_price", y="log_revenue", alpha=0.1, s=5, color="royalblue", ax=ax1)
    ax1.set_title("Before", fontweight="bold")
    ax1.set_xlabel("log1p(가격)")
    ax1.set_ylabel("log1p(매출 USD)")
    ax1.set_xlim(-0.1, 5)

    sns.scatterplot(data=df_after, x="log_price", y="log_revenue", alpha=0.3, s=10, color="royalblue", ax=ax2)
    ax2.set_title("After (price ≥ 0.99)", fontweight="bold")
    ax2.set_xlabel("log1p(가격)")
    ax2.set_ylabel("log1p(매출 USD)")
    ax2.set_xlim(0.5, 5)

    # 축 고정 해제(요구사항) + xlim은 요구대로 유지
    plt.autoscale(enable=True)
    ax1.set_xlim(-0.1, 5)
    ax2.set_xlim(0.5, 5)

    fig.tight_layout()
    fig.savefig(out_path, dpi=240, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)

    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import font_manager
import seaborn as sns


"""
무료 및 초저가 게임 제거 전/후 산점도 (사용자 지정 스펙)

데이터 필터링
- df_before: 원본 데이터 전체 사용.
- df_after: df[df["price"] >= 0.99] 유료 게임만 남김.
  - 필터링 검증: print(len(df_after))로 개수 확인.

그래프 설정(사용자 지정)
- plt.subplots(1, 2, figsize=(16, 6))
- 왼쪽(Before): sns.scatterplot(data=df_before, x="log_price", y="log_revenue", alpha=0.1, s=5)
  - ax.set_xlim(-0.1, 5)
- 오른쪽(After): sns.scatterplot(data=df_after, x="log_price", y="log_revenue", alpha=0.3, s=10)
  - ax.set_xlim(0.5, 5)
- 축 고정 해제: plt.autoscale(enable=True)

저장
- 07_데이터정제_산점도_진짜최종.png
"""


def _resolve_data_path(base_dir: Path, data_arg: str) -> Path:
    p = (base_dir / data_arg).resolve() if not Path(data_arg).is_absolute() else Path(data_arg)
    if p.exists():
        return p

    for name in ["steam_final_analysis.csv", "steam_final_analysis_paid_only.csv", "steam-games.csv", "steam_data.csv"]:
        cand = (base_dir / name).resolve()
        if cand.exists():
            return cand

    raise FileNotFoundError(
        "입력 CSV를 찾을 수 없습니다.\n"
        f"- 요청한 경로: {p}\n"
        "해결: --data에 실제 CSV 파일명을 지정하세요."
    )


def _pick_korean_font() -> None:
    preferred = ["Malgun Gothic", "NanumGothic", "Apple SD Gothic Neo", "Noto Sans CJK KR", "Noto Sans KR"]
    installed = {f.name.lower() for f in font_manager.fontManager.ttflist}
    chosen = next((f for f in preferred if f.lower() in installed), None)
    if chosen:
        plt.rcParams["font.family"] = "sans-serif"
        plt.rcParams["font.sans-serif"] = [chosen, "DejaVu Sans", "sans-serif"]
    else:
        plt.rcParams["font.family"] = ["DejaVu Sans", "sans-serif"]


def _pick_series(df: pd.DataFrame, candidates: list[str]) -> pd.Series:
    for c in candidates:
        if c in df.columns:
            return pd.to_numeric(df[c], errors="coerce")
    raise KeyError(f"컬럼을 찾지 못했습니다. 후보: {candidates}")


def _downsample_df(df: pd.DataFrame, max_points: int, seed: int) -> pd.DataFrame:
    if max_points <= 0 or len(df) <= max_points:
        return df
    return df.sample(n=int(max_points), random_state=int(seed))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="무료/초저가 제거 전후 가격-매출 산점도 비교")
    p.add_argument("--data", type=str, default="steam_data.csv", help="입력 CSV 경로")
    p.add_argument("--out", type=str, default="07_데이터정제_산점도_진짜최종.png", help="저장 PNG 파일명/경로")
    p.add_argument("--price-col", type=str, default="Effective_Price", help="가격 컬럼명(예: Effective_Price)")
    p.add_argument("--estimated-revenue-col", type=str, default="estimated_revenue", help="추정 매출 컬럼명")
    p.add_argument("--usd-multiplier", type=float, default=0.012, help="estimated_revenue -> USD 변환 배수")
    p.add_argument("--max-points", type=int, default=150000, help="표시할 최대 점(많으면 샘플링)")
    p.add_argument("--seed", type=int, default=42, help="샘플링 시드")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    base_dir = Path(__file__).resolve().parent
    data_path = _resolve_data_path(base_dir, args.data)
    out_path = (base_dir / args.out).resolve() if not Path(args.out).is_absolute() else Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    df_raw = pd.read_csv(data_path, low_memory=False)

    price = (
        _pick_series(
            df_raw,
            [
                "price",
                args.price_col,
                "Effective_Price",
                "discounted_price",
                "original_price",
                "실판매가",
                "할인 가격",
                "정가",
            ],
        )
        .replace([np.inf, -np.inf], np.nan)
        .fillna(0.0)
        .clip(lower=0.0)
    )

    est_rev = (
        _pick_series(df_raw, [args.estimated_revenue_col, "estimated_revenue", "Estimated_Revenue", "추정 매출"])
        .replace([np.inf, -np.inf], np.nan)
        .fillna(0.0)
        .clip(lower=0.0)
    )
    revenue_usd = est_rev * float(args.usd_multiplier)

    df = df_raw.copy()
    df["price"] = price
    df["revenue_usd"] = revenue_usd
    df["log_price"] = np.log1p(df["price"].to_numpy(dtype=float))
    df["log_revenue"] = np.log1p(df["revenue_usd"].to_numpy(dtype=float))

    df_before = _downsample_df(df, args.max_points, args.seed)
    df_after = _downsample_df(df[df["price"] >= 0.99], args.max_points, args.seed)

    print(len(df_after))

    plt.rcParams["figure.facecolor"] = "#FFFFFF"
    plt.rcParams["axes.facecolor"] = "#FFFFFF"
    plt.rcParams["savefig.facecolor"] = "#FFFFFF"
    plt.rcParams["axes.unicode_minus"] = False
    _pick_korean_font()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6), facecolor="#FFFFFF")
    for ax in (ax1, ax2):
        ax.set_facecolor("#FFFFFF")
        ax.grid(color="#E6E6E6", linewidth=0.8)

    sns.scatterplot(data=df_before, x="log_price", y="log_revenue", alpha=0.1, s=5, color="royalblue", ax=ax1)
    ax1.set_title("Before", fontweight="bold")
    ax1.set_xlabel("log1p(가격)")
    ax1.set_ylabel("log1p(매출 USD)")
    ax1.set_xlim(-0.1, 5)

    sns.scatterplot(data=df_after, x="log_price", y="log_revenue", alpha=0.3, s=10, color="royalblue", ax=ax2)
    ax2.set_title("After (price ≥ 0.99)", fontweight="bold")
    ax2.set_xlabel("log1p(가격)")
    ax2.set_ylabel("log1p(매출 USD)")
    ax2.set_xlim(0.5, 5)

    plt.autoscale(enable=True)

    fig.tight_layout()
    fig.savefig(out_path, dpi=240, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)

    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()


def _pick_korean_font() -> None:
    preferred = ["Malgun Gothic", "NanumGothic", "Apple SD Gothic Neo", "Noto Sans CJK KR", "Noto Sans KR"]
    installed = {f.name.lower() for f in font_manager.fontManager.ttflist}
    chosen = next((f for f in preferred if f.lower() in installed), None)
    if chosen:
        plt.rcParams["font.family"] = "sans-serif"
        plt.rcParams["font.sans-serif"] = [chosen, "DejaVu Sans", "sans-serif"]
    else:
        plt.rcParams["font.family"] = ["DejaVu Sans", "sans-serif"]


def _pick_series(df: pd.DataFrame, candidates: list[str]) -> pd.Series:
    for c in candidates:
        if c in df.columns:
            return pd.to_numeric(df[c], errors="coerce")
    raise KeyError(f"컬럼을 찾지 못했습니다. 후보: {candidates}")


def _downsample_df(df: pd.DataFrame, max_points: int, seed: int) -> pd.DataFrame:
    if max_points <= 0 or len(df) <= max_points:
        return df
    return df.sample(n=int(max_points), random_state=int(seed))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="무료/초저가 제거 전후 가격-매출 산점도 비교")
    p.add_argument("--data", type=str, default="steam_data.csv", help="입력 CSV 경로")
    p.add_argument("--out", type=str, default="07_데이터정제_산점도_진짜최종.png", help="저장 PNG 파일명/경로")
    p.add_argument("--price-col", type=str, default="Effective_Price", help="가격 컬럼명(예: Effective_Price)")
    p.add_argument("--estimated-revenue-col", type=str, default="estimated_revenue", help="추정 매출 컬럼명")
    p.add_argument("--usd-multiplier", type=float, default=0.012, help="estimated_revenue -> USD 변환 배수")
    p.add_argument("--max-points", type=int, default=150000, help="표시할 최대 점(많으면 샘플링)")
    p.add_argument("--seed", type=int, default=42, help="샘플링 시드")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    base_dir = Path(__file__).resolve().parent
    data_path = _resolve_data_path(base_dir, args.data)
    out_path = (base_dir / args.out).resolve() if not Path(args.out).is_absolute() else Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    df_raw = pd.read_csv(data_path, low_memory=False)

    # price / revenue_usd + log 파생
    price = (
        _pick_series(
            df_raw,
            [
                "price",  # 사용자가 원하는 필터 컬럼명 우선
                args.price_col,
                "Effective_Price",
                "discounted_price",
                "original_price",
                "실판매가",
                "할인 가격",
                "정가",
            ],
        )
        .replace([np.inf, -np.inf], np.nan)
        .fillna(0.0)
        .clip(lower=0.0)
    )
    est_rev = (
        _pick_series(df_raw, [args.estimated_revenue_col, "estimated_revenue", "Estimated_Revenue", "추정 매출"])
        .replace([np.inf, -np.inf], np.nan)
        .fillna(0.0)
        .clip(lower=0.0)
    )
    revenue_usd = est_rev * float(args.usd_multiplier)

    df = df_raw.copy()
    df["price"] = price
    df["revenue_usd"] = revenue_usd
    df["log_price"] = np.log1p(df["price"].to_numpy(dtype=float))
    df["log_revenue"] = np.log1p(df["revenue_usd"].to_numpy(dtype=float))

    df_before = _downsample_df(df, args.max_points, args.seed)
    df_after = _downsample_df(df[df["price"] >= 0.99], args.max_points, args.seed)

    # 필터링 검증
    print(len(df_after))

    # 스타일
    plt.rcParams["figure.facecolor"] = "#FFFFFF"
    plt.rcParams["axes.facecolor"] = "#FFFFFF"
    plt.rcParams["savefig.facecolor"] = "#FFFFFF"
    plt.rcParams["axes.unicode_minus"] = False
    _pick_korean_font()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6), facecolor="#FFFFFF")
    for ax in (ax1, ax2):
        ax.set_facecolor("#FFFFFF")
        ax.grid(color="#E6E6E6", linewidth=0.8)

    sns.scatterplot(data=df_before, x="log_price", y="log_revenue", alpha=0.1, s=5, color="royalblue", ax=ax1)
    ax1.set_title("Before", fontweight="bold")
    ax1.set_xlabel("log1p(가격)")
    ax1.set_ylabel("log1p(매출 USD)")
    ax1.set_xlim(-0.1, 5)

    sns.scatterplot(data=df_after, x="log_price", y="log_revenue", alpha=0.3, s=10, color="royalblue", ax=ax2)
    ax2.set_title("After (price ≥ 0.99)", fontweight="bold")
    ax2.set_xlabel("log1p(가격)")
    ax2.set_ylabel("log1p(매출 USD)")
    ax2.set_xlim(0.5, 5)

    plt.autoscale(enable=True)

    fig.tight_layout()
    fig.savefig(out_path, dpi=240, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)

    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
def _resolve_data_path(base_dir: Path, data_arg: str) -> Path:
    p = (base_dir / data_arg).resolve() if not Path(data_arg).is_absolute() else Path(data_arg)
    if p.exists():
        return p
    for name in ["steam_final_analysis.csv", "steam_final_analysis_paid_only.csv", "steam-games.csv", "steam_data.csv"]:
        cand = (base_dir / name).resolve()
        if cand.exists():
            return cand
    raise FileNotFoundError(
        "입력 CSV를 찾을 수 없습니다.\n"
        f"- 요청한 경로: {p}\n"
        "해결: --data에 실제 CSV 파일명을 지정하세요."
    )


def _pick_korean_font() -> None:
    preferred = ["Malgun Gothic", "NanumGothic", "Apple SD Gothic Neo", "Noto Sans CJK KR", "Noto Sans KR"]
    installed = {f.name.lower() for f in font_manager.fontManager.ttflist}
    chosen = next((f for f in preferred if f.lower() in installed), None)
    if chosen:
        plt.rcParams["font.family"] = "sans-serif"
        plt.rcParams["font.sans-serif"] = [chosen, "DejaVu Sans", "sans-serif"]
    else:
        plt.rcParams["font.family"] = ["DejaVu Sans", "sans-serif"]


def _pick_series(df: pd.DataFrame, candidates: list[str]) -> pd.Series:
    for c in candidates:
        if c in df.columns:
            return pd.to_numeric(df[c], errors="coerce")
    raise KeyError(f"컬럼을 찾지 못했습니다. 후보: {candidates}")


def _downsample_df(df: pd.DataFrame, max_points: int, seed: int) -> pd.DataFrame:
    if max_points <= 0 or len(df) <= max_points:
        return df
    return df.sample(n=int(max_points), random_state=int(seed))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="무료/초저가 제거 전후 가격-매출 산점도 비교")
    p.add_argument("--data", type=str, default="steam_data.csv", help="입력 CSV 경로")
    p.add_argument("--out", type=str, default="07_데이터정제_산점도_진짜최종.png", help="저장 PNG 파일명/경로")
    p.add_argument("--price-col", type=str, default="Effective_Price", help="가격 컬럼명(예: Effective_Price)")
    p.add_argument("--estimated-revenue-col", type=str, default="estimated_revenue", help="추정 매출 컬럼명")
    p.add_argument("--usd-multiplier", type=float, default=0.012, help="estimated_revenue -> USD 변환 배수")
    p.add_argument("--max-points", type=int, default=150000, help="표시할 최대 점(많으면 샘플링)")
    p.add_argument("--seed", type=int, default=42, help="샘플링 시드")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    base_dir = Path(__file__).resolve().parent
    data_path = _resolve_data_path(base_dir, args.data)
    out_path = (base_dir / args.out).resolve() if not Path(args.out).is_absolute() else Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    df_raw = pd.read_csv(data_path, low_memory=False)

    price = (
        _pick_series(
            df_raw,
            [args.price_col, "price", "Effective_Price", "discounted_price", "original_price", "실판매가", "할인 가격", "정가"],
        )
        .replace([np.inf, -np.inf], np.nan)
        .fillna(0.0)
        .clip(lower=0.0)
    )
    est_rev = (
        _pick_series(df_raw, [args.estimated_revenue_col, "estimated_revenue", "Estimated_Revenue", "추정 매출"])
        .replace([np.inf, -np.inf], np.nan)
        .fillna(0.0)
        .clip(lower=0.0)
    )
    revenue_usd = est_rev * float(args.usd_multiplier)

    df = df_raw.copy()
    df["price"] = price
    df["revenue_usd"] = revenue_usd
    df["log_price"] = np.log1p(df["price"].to_numpy(dtype=float))
    df["log_revenue"] = np.log1p(df["revenue_usd"].to_numpy(dtype=float))

    df_before = _downsample_df(df, args.max_points, args.seed)
    df_after = _downsample_df(df[df["price"] >= 0.99], args.max_points, args.seed)

    print(len(df_after))

    plt.rcParams["figure.facecolor"] = "#FFFFFF"
    plt.rcParams["axes.facecolor"] = "#FFFFFF"
    plt.rcParams["savefig.facecolor"] = "#FFFFFF"
    plt.rcParams["axes.unicode_minus"] = False
    _pick_korean_font()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6), facecolor="#FFFFFF")
    for ax in (ax1, ax2):
        ax.set_facecolor("#FFFFFF")
        ax.grid(color="#E6E6E6", linewidth=0.8)

    sns.scatterplot(data=df_before, x="log_price", y="log_revenue", alpha=0.1, s=5, color="royalblue", ax=ax1)
    ax1.set_title("Before", fontweight="bold")
    ax1.set_xlabel("log1p(가격)")
    ax1.set_ylabel("log1p(매출 USD)")
    ax1.set_xlim(-0.1, 5)

    sns.scatterplot(data=df_after, x="log_price", y="log_revenue", alpha=0.3, s=10, color="royalblue", ax=ax2)
    ax2.set_title("After (price ≥ 0.99)", fontweight="bold")
    ax2.set_xlabel("log1p(가격)")
    ax2.set_ylabel("log1p(매출 USD)")
    ax2.set_xlim(0.5, 5)

    plt.autoscale(enable=True)

    fig.tight_layout()
    fig.savefig(out_path, dpi=240, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)

    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()


def _prepare_frame(df: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    price = (
        _pick_series(
            df,
            [args.price_col, "price", "Effective_Price", "discounted_price", "original_price", "실판매가", "할인 가격", "정가"],
        )
        .replace([np.inf, -np.inf], np.nan)
        .fillna(0.0)
        .clip(lower=0.0)
    )
    est_rev = (
        _pick_series(df, [args.estimated_revenue_col, "estimated_revenue", "Estimated_Revenue", "추정 매출"])
        .replace([np.inf, -np.inf], np.nan)
        .fillna(0.0)
        .clip(lower=0.0)
    )
    revenue_usd = est_rev * float(args.usd_multiplier)

    out = df.copy()
    out["price"] = price
    out["revenue_usd"] = revenue_usd
    out["log_price"] = np.log1p(out["price"].to_numpy(dtype=float))
    out["log_revenue"] = np.log1p(out["revenue_usd"].to_numpy(dtype=float))
    return out


def main() -> None:
    args = parse_args()
    base_dir = Path(__file__).resolve().parent
    data_path = _resolve_data_path(base_dir, args.data)
    out_path = (base_dir / args.out).resolve() if not Path(args.out).is_absolute() else Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    df_raw = pd.read_csv(data_path, low_memory=False)
    df = _prepare_frame(df_raw, args)

    df_before = _downsample_df(df, args.max_points, args.seed)
    df_after = _downsample_df(df[df["price"] >= 0.99], args.max_points, args.seed)

    print(len(df_after))

    plt.rcParams["figure.facecolor"] = "#FFFFFF"
    plt.rcParams["axes.facecolor"] = "#FFFFFF"
    plt.rcParams["savefig.facecolor"] = "#FFFFFF"
    plt.rcParams["axes.unicode_minus"] = False
    _pick_korean_font()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6), facecolor="#FFFFFF")
    for ax in (ax1, ax2):
        ax.set_facecolor("#FFFFFF")
        ax.grid(color="#E6E6E6", linewidth=0.8)

    sns.scatterplot(data=df_before, x="log_price", y="log_revenue", alpha=0.1, s=5, color="royalblue", ax=ax1)
    ax1.set_title("Before", fontweight="bold")
    ax1.set_xlabel("log1p(가격)")
    ax1.set_ylabel("log1p(매출 USD)")
    ax1.set_xlim(-0.1, 5)

    sns.scatterplot(data=df_after, x="log_price", y="log_revenue", alpha=0.3, s=10, color="royalblue", ax=ax2)
    ax2.set_title("After (price ≥ 0.99)", fontweight="bold")
    ax2.set_xlabel("log1p(가격)")
    ax2.set_ylabel("log1p(매출 USD)")
    ax2.set_xlim(0.5, 5)

    # 축 고정 해제(데이터가 화면 밖으로 나가지 않게)
    plt.autoscale(enable=True)

    fig.tight_layout()
    fig.savefig(out_path, dpi=240, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)

    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()


def _pick_korean_font() -> None:
    preferred = ["Malgun Gothic", "NanumGothic", "Apple SD Gothic Neo", "Noto Sans CJK KR", "Noto Sans KR"]
    installed = {f.name.lower() for f in font_manager.fontManager.ttflist}
    chosen = next((f for f in preferred if f.lower() in installed), None)
    if chosen:
        plt.rcParams["font.family"] = "sans-serif"
        plt.rcParams["font.sans-serif"] = [chosen, "DejaVu Sans", "sans-serif"]
    else:
        plt.rcParams["font.family"] = ["DejaVu Sans", "sans-serif"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="무료/초저가 제거 전후 가격-매출 산점도 비교")
    p.add_argument("--data", type=str, default="steam_data.csv", help="입력 CSV 경로")
    p.add_argument("--out", type=str, default="07_데이터정제_산점도_진짜최종.png", help="저장 PNG 파일명/경로")
    p.add_argument(
        "--price-col",
        type=str,
        default="Effective_Price",
        help="가격 컬럼명(예: Effective_Price, discounted_price, original_price)",
    )
    p.add_argument(
        "--estimated-revenue-col",
        type=str,
        default="estimated_revenue",
        help="추정 매출 컬럼명(예: estimated_revenue, Estimated_Revenue)",
    )
    p.add_argument("--usd-multiplier", type=float, default=0.012, help="estimated_revenue -> USD 변환 배수")
    p.add_argument("--min-price", type=float, default=0.99, help="After에서 제거할 가격 기준(미만 제거)")
    p.add_argument("--before-alpha", type=float, default=0.2, help="Before 점 투명도(기본 0.2)")
    p.add_argument("--after-alpha", type=float, default=0.3, help="After 점 투명도(기본 0.3)")
    p.add_argument("--before-size", type=float, default=2.0, help="Before 점 크기(기본 2)")
    p.add_argument("--after-size", type=float, default=10.0, help="After 점 크기(기본 10)")
    p.add_argument("--max-points", type=int, default=120000, help="표시할 최대 점(많으면 샘플링)")
    p.add_argument("--seed", type=int, default=42, help="샘플링 시드")
    return p.parse_args()


def _pick_series(df: pd.DataFrame, candidates: list[str]) -> pd.Series:
    for c in candidates:
        if c in df.columns:
            return pd.to_numeric(df[c], errors="coerce")
    raise KeyError(f"컬럼을 찾지 못했습니다. 후보: {candidates}")


def _style_axes(ax: plt.Axes) -> None:
    ax.set_facecolor("#FFFFFF")
    ax.grid(color="#E6E6E6", linewidth=0.8)
    for s in ax.spines.values():
        s.set_color("#B5B5B5")
        s.set_linewidth(0.9)


def _autoscale_from_offsets(ax: plt.Axes, offsets: np.ndarray) -> None:
    """
    scatter(PathCollection)는 relim()이 데이터 범위를 자동으로 잡지 못하는 경우가 있어,
    offsets로 datalim을 갱신한 뒤 autoscale_view를 호출한다.
    """
    if offsets.size == 0:
        return
    ax.dataLim.update_from_data_xy(offsets, ignore=False)
    # 지시사항: plt.autoscale() 사용(또는 축 설정 생략). 여기서는 현재 축을 맞춰 호출.
    plt.sca(ax)
    plt.autoscale(enable=True, axis="both", tight=False)
    ax.autoscale_view()


def _prepare_xy(df: pd.DataFrame, args: argparse.Namespace) -> tuple[np.ndarray, np.ndarray]:
    price = _pick_series(
        df,
        [args.price_col, "Effective_Price", "discounted_price", "original_price", "실판매가", "할인 가격", "정가"],
    ).replace([np.inf, -np.inf], np.nan)
    est_rev = _pick_series(
        df,
        [args.estimated_revenue_col, "estimated_revenue", "Estimated_Revenue", "추정 매출"],
    ).replace([np.inf, -np.inf], np.nan)

    price = price.fillna(0.0).clip(lower=0.0)
    revenue_usd = est_rev.fillna(0.0).clip(lower=0.0) * float(args.usd_multiplier)

    x = np.log1p(price.to_numpy(dtype=float))
    y = np.log1p(revenue_usd.to_numpy(dtype=float))
    return x, y


def _downsample(x: np.ndarray, y: np.ndarray, max_points: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    n = int(x.size)
    if max_points <= 0 or n <= max_points:
        return x, y
    rng = np.random.default_rng(int(seed))
    idx = rng.choice(n, size=int(max_points), replace=False)
    return x[idx], y[idx]


def main() -> None:
    args = parse_args()
    base_dir = Path(__file__).resolve().parent
    data_path = _resolve_data_path(base_dir, args.data)
    out_path = (base_dir / args.out).resolve() if not Path(args.out).is_absolute() else Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(data_path, low_memory=False)

    # 공통 스타일
    plt.rcParams["figure.facecolor"] = "#FFFFFF"
    plt.rcParams["axes.facecolor"] = "#FFFFFF"
    plt.rcParams["savefig.facecolor"] = "#FFFFFF"
    plt.rcParams["axes.unicode_minus"] = False
    _pick_korean_font()

    # Before: 원본 전체
    x_all, y_all = _prepare_xy(df, args)
    x_all, y_all = _downsample(x_all, y_all, args.max_points, args.seed)

    # After: price >= 0.99 필터(원 스케일 가격으로 필터링)
    price_raw = (
        _pick_series(
            df,
            [args.price_col, "Effective_Price", "discounted_price", "original_price", "실판매가", "할인 가격", "정가"],
        )
        .replace([np.inf, -np.inf], np.nan)
        .fillna(0.0)
        .clip(lower=0.0)
    )
    df_after = df.loc[price_raw >= float(args.min_price)].copy()
    x_after, y_after = _prepare_xy(df_after, args)
    x_after, y_after = _downsample(x_after, y_after, args.max_points, args.seed)

    fig, (ax_b, ax_a) = plt.subplots(1, 2, figsize=(15.2, 6.2), facecolor="#FFFFFF")
    _style_axes(ax_b)
    _style_axes(ax_a)

    sc_b = ax_b.scatter(
        x_all,
        y_all,
        s=float(args.before_size),
        alpha=float(args.before_alpha),
        c="royalblue",
        linewidths=0,
    )
    ax_b.set_title("Before (원본: 무료/0매출 밀집)", fontweight="bold")
    ax_b.set_xlabel("log1p(가격)")
    ax_b.set_ylabel("log1p(매출 USD)")
    _autoscale_from_offsets(ax_b, sc_b.get_offsets())

    sc_a = ax_a.scatter(
        x_after,
        y_after,
        s=float(args.after_size),
        alpha=float(args.after_alpha),
        c="royalblue",
        linewidths=0,
    )
    ax_a.set_title(f"After (가격 ≥ ${float(args.min_price):.2f} 제거 후)", fontweight="bold")
    ax_a.set_xlabel("log1p(가격)")
    ax_a.set_ylabel("log1p(매출 USD)")
    _autoscale_from_offsets(ax_a, sc_a.get_offsets())

    fig.suptitle("무료 및 초저가 게임 제거 전/후: 가격-매출 산점도", fontsize=15.5, fontweight="bold", y=0.98)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out_path, dpi=240, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)

    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()

