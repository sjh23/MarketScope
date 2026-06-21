"""
steam_final_analysis.csv 에서 실제 유료(표시 가격 > 0) 게임만 추출해 별도 CSV로 저장.

무료(Free), 가격 미기재 등은 제외. 가격은 steam_final_analysis.effective_price 와 동일 규칙
(할인가 우선, 없으면 정가, 숫자 파싱).
"""

import sys
from pathlib import Path

import pandas as pd

from steam_final_analysis import effective_price

INPUT_CSV = Path(__file__).resolve().parent / "steam_final_analysis.csv"
OUTPUT_CSV = Path(__file__).resolve().parent / "steam_final_analysis_paid_only.csv"


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except (OSError, ValueError):
            pass

    df = pd.read_csv(INPUT_CSV, low_memory=False)
    before = len(df)

    df["Effective_Price"] = df.apply(effective_price, axis=1)
    paid = df[df["Effective_Price"] > 0].copy()

    # 분석용으로만 쓰는 파생 컬럼 유지 (필요 시 드롭 가능)
    paid.to_csv(OUTPUT_CSV, index=False, encoding="utf-8-sig")

    print("=== 유료 게임만 추출 ===")
    print(f"입력: {INPUT_CSV} ({before:,} 행)")
    print(f"유료(Effective_Price > 0): {len(paid):,} 행")
    print(f"제외(무료·가격 없음 등): {before - len(paid):,} 행")
    print(f"저장: {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
