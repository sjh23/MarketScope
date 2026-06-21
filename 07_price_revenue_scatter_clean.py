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
    raise FileNotFoundError(f"CSV not found: {p}")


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
    p = argparse.ArgumentParser(description="Before/After paid filter scatter")
    p.add_argument("--data", type=str, default="steam_final_analysis.csv")
    p.add_argument("--out", type=str, default="07_데이터정제_산점도_진짜최종.png")
    p.add_argument("--usd-multiplier", type=float, default=0.012)
    p.add_argument("--min-price", type=float, default=0.99)
    p.add_argument("--max-points", type=int, default=150000)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def _downsample(df: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    if n <= 0 or len(df) <= n:
        return df
    return df.sample(n=n, random_state=seed)


_NUM_RE = re.compile(r"([-+]?\d[\d,]*\.?\d*)")


def _parse_price(s: pd.Series) -> pd.Series:
    s_str = s.astype("string")
    free = s_str.str.strip().str.lower().isin(["free", "free to play", "free-to-play", "무료", "0", "0.0"])
    extracted = s_str.str.extract(_NUM_RE, expand=False).str.replace(",", "", regex=False)
    x = pd.to_numeric(extracted, errors="coerce")
    return x.where(~free, 0.0)


def _infer_usd(x: pd.Series) -> pd.Series:
    x = pd.to_numeric(x, errors="coerce").replace([np.inf, -np.inf], np.nan)
    pos = x[(x > 0) & x.notna()]
    if len(pos) and float(pos.quantile(0.99)) > 200.0:
        x = x / 100.0
    return x.fillna(0.0).clip(lower=0.0)


def _price_usd(df: pd.DataFrame) -> pd.Series:
    if "Effective_Price" in df.columns:
        s = pd.to_numeric(df["Effective_Price"], errors="coerce")
        if s.notna().any():
            return s.fillna(0.0).clip(lower=0.0)
    if "discounted_price" in df.columns:
        return _infer_usd(_parse_price(df["discounted_price"]))
    if "original_price" in df.columns:
        return _infer_usd(_parse_price(df["original_price"]))
    raise KeyError("No price column found")


def _revenue_usd(df: pd.DataFrame, mult: float) -> pd.Series:
    for col in ["Estimated_Revenue", "estimated_revenue"]:
        if col in df.columns:
            s = pd.to_numeric(df[col], errors="coerce").replace([np.inf, -np.inf], np.nan)
            return (s.fillna(0.0).clip(lower=0.0) * float(mult)).astype(float)
    raise KeyError("No Estimated_Revenue column found")


def main() -> None:
    args = parse_args()
    base = Path(__file__).resolve().parent
    data_path = _resolve_data_path(base, args.data)
    out_path = (base / args.out).resolve() if not Path(args.out).is_absolute() else Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    raw = pd.read_csv(data_path, low_memory=False)
    price = _price_usd(raw)
    rev = _revenue_usd(raw, args.usd_multiplier)

    df = pd.DataFrame({"price": price, "revenue_usd": rev})
    df["log_price"] = np.log1p(df["price"].to_numpy(float))
    df["log_revenue"] = np.log1p(df["revenue_usd"].to_numpy(float))

    before = _downsample(df, int(args.max_points), int(args.seed))
    after = _downsample(df[df["price"] >= float(args.min_price)], int(args.max_points), int(args.seed))

    print(len(after))

    plt.rcParams["figure.facecolor"] = "#FFFFFF"
    plt.rcParams["axes.facecolor"] = "#FFFFFF"
    plt.rcParams["savefig.facecolor"] = "#FFFFFF"
    plt.rcParams["axes.unicode_minus"] = False
    _pick_korean_font()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6), facecolor="#FFFFFF")
    for ax in (ax1, ax2):
        ax.set_facecolor("#FFFFFF")
        ax.grid(color="#E6E6E6", linewidth=0.8)

    sns.scatterplot(data=before, x="log_price", y="log_revenue", alpha=0.1, s=5, color="royalblue", ax=ax1)
    ax1.set_xlim(-0.1, 5)
    ax1.set_title("Before", fontweight="bold")
    ax1.set_xlabel("log1p(가격)")
    ax1.set_ylabel("log1p(매출 USD)")

    sns.scatterplot(data=after, x="log_price", y="log_revenue", alpha=0.3, s=10, color="royalblue", ax=ax2)
    ax2.set_xlim(0.5, 5)
    ax2.set_title("After (price ≥ 0.99)", fontweight="bold")
    ax2.set_xlabel("log1p(가격)")
    ax2.set_ylabel("log1p(매출 USD)")

    plt.autoscale(enable=True)
    ax1.set_xlim(-0.1, 5)
    ax2.set_xlim(0.5, 5)

    fig.tight_layout()
    fig.savefig(out_path, dpi=240, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()

