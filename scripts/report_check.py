"""Check aggregate arithmetic and regenerate the zero-shot chart without ML packages."""
import csv
from decimal import Decimal
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]


def rows(path):
    with (ROOT / path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def chart(scores):
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 920 356" width="920" height="356">',
           '<rect width="920" height="356" fill="#f7f9fc" rx="12"/>',
           '<g font-family="Arial, sans-serif" fill="#16283b" font-size="17">',
           '<text x="34" y="43" font-weight="bold" font-size="24">XLM-R · English to target language</text>',
           '<text x="34" y="77">Zero-shot Macro-F1 (%) · seed 42 · detail view from 68 to 75</text>']
    for tick in range(68, 76):
        x = 168 + (tick - 68) * 94
        svg += [f'<path d="M{x} 115v182" stroke="#d5dfe8"/>',
                f'<text x="{x}" y="107" text-anchor="middle">{tick}</text>']
    for i, (lang, name) in enumerate(zip(("de", "vi", "zh"), ("German", "Vietnamese", "Chinese"))):
        y = 143 + i * 61
        svg.append(f'<text x="34" y="{y+6}">{name}</text>')
        for domain, off, color in [("restaurant", -12, "#006d63"), ("phone", 12, "#7042a4")]:
            v = scores[domain, lang]
            x = 168 + (v - 68) * 94
            svg += [f'<circle cx="{x}" cy="{y+off}" r="7" fill="{color}"/>',
                    f'<text x="{x+13}" y="{y+off+6}" fill="{color}" font-weight="bold">{v}</text>']
    svg += ['<text x="34" y="333" fill="#006d63">● Restaurant</text>',
            '<text x="180" y="333" fill="#7042a4">● Phone</text>',
            '<text x="885" y="333" text-anchor="end">Team report · Tables 4.1 and 4.3 · 24 June 2026</text>',
            '</g></svg>']
    return "\n".join(svg) + "\n"


def main():
    scores = {(r["domain"], r["language"]): Decimal(r["macro_f1_pct"])
              for r in rows("results/xlmr.csv") if r["setting"] == "S1"}
    data = rows("corpus-audit.csv")
    total = sum(int(r["valid_triplets"]) for r in data)
    zh = next(r for r in data if r["file"].endswith("restaurant/zh/test.txt"))
    kept = int(zh["valid_triplets"]) - int(zh["short_by_whitespace"])
    if (len(scores), len(data), total, kept) != (6, 24, 32372, 150):
        raise ValueError("Coverage differs from the documented snapshot")
    print(f"Unweighted mean of six reported S1 cells: {sum(scores.values()) / 6:.2f}%")
    print(f"Annotations before filtering: {total}. Restaurant ZH test after length check: {kept}.")
    plot = ROOT / "results/zero-shot.svg"
    if "--write" in sys.argv:
        plot.write_text(chart(scores), encoding="utf-8", newline="\n")
    if plot.read_text(encoding="utf-8") != chart(scores):
        raise ValueError("Chart does not match the report table")


if __name__ == "__main__":
    main()
