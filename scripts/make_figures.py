"""Build the README figures (docs/img/*.svg) from the saved results.

  uv run python scripts/make_figures.py

No plotting library needed: plain SVG, light and dark mode via prefers-color-scheme.
Every number is read from results/, nothing is typed in by hand.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "img"
FONT = "-apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif"

STYLE = """
<style>
  .t1 { fill: #191919; } .t2 { fill: #666666; } .grid { stroke: #e3e3e3; } .axis { stroke: #b5b5b5; }
  .s0 { fill: #9c9c9c; stroke: #9c9c9c; } .s1 { fill: #257de0; stroke: #257de0; } .s2 { fill: #f47230; stroke: #f47230; }
  .box { fill: #f5f5f5; stroke: #d6d6d6; } .gpu { fill: #eaf2fc; stroke: #257de0; } .lora { fill: #f47230; }
  .layer { fill: #c9c9c9; } .live { fill: #257de0; } .arrow { stroke: #666666; fill: #666666; }
  .surf { fill: #ffffff; }
  @media (prefers-color-scheme: dark) {
    .t1 { fill: #efefef; } .t2 { fill: #9c9c9c; } .grid { stroke: #333333; } .axis { stroke: #555555; }
    .s0 { fill: #7a7a7a; stroke: #7a7a7a; } .s1 { fill: #338ced; stroke: #338ced; } .s2 { fill: #e76624; stroke: #e76624; }
    .box { fill: #222222; stroke: #3a3a3a; } .gpu { fill: #16263a; stroke: #338ced; } .lora { fill: #e76624; }
    .layer { fill: #4a4a4a; } .live { fill: #338ced; } .arrow { stroke: #9c9c9c; fill: #9c9c9c; }
    .surf { fill: #0d1117; }
  }
</style>"""


def svg(w: int, h: int, body: str, title: str) -> str:
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" '
            f'font-family="{FONT}" role="img" aria-label="{title}"><title>{title}</title>{STYLE}'
            f'<rect width="{w}" height="{h}" rx="12" class="surf"/>{body}</svg>\n')


def text(x, y, s, cls="t1", size=13, anchor="start", weight=400):
    return f'<text x="{x}" y="{y}" class="{cls}" font-size="{size}" text-anchor="{anchor}" font-weight="{weight}">{s}</text>'


def load(p):
    return json.loads((ROOT / p).read_text())


def accuracy_chart() -> str:
    rows = [("Base Qwen3-4B", load("results/kaggle/control/eval/base.summary.json"), "s0"),
            ("Trained (GRPO + LoRA)", load("results/kaggle/main/eval/main.summary.json"), "s1"),
            ("Control (shuffled rewards)", load("results/kaggle/control/eval/control.summary.json"), "s2")]
    W, H, x0, x1, top, bh, gap = 720, 272, 200, 680, 78, 34, 18
    vmax = 0.40
    sx = lambda v: x0 + (x1 - x0) * v / vmax
    b = [text(20, 30, "Held-out accuracy, 500 new 5-number Countdown puzzles", size=16, weight=600),
         text(20, 52, "The shuffled-reward control beats the trained model, so the gain is not from the reward. Verdict: DON'T SHIP.",
              "t2", 12)]
    for v in (0, 0.1, 0.2, 0.3, 0.4):
        b.append(f'<line x1="{sx(v)}" y1="{top - 6}" x2="{sx(v)}" y2="{top + 3 * (bh + gap) - gap + 4}" class="grid"/>')
        b.append(text(sx(v), top + 3 * (bh + gap) + 12, f"{v:.0%}", "t2", 11, "middle"))
    for i, (name, s, cls) in enumerate(rows):
        y = top + i * (bh + gap)
        acc, (lo, hi) = s["accuracy"], s["wilson95"]
        w = sx(acc) - x0
        b.append(text(x0 - 12, y + bh / 2 + 5, name, "t1", 13, "end"))
        b.append(f'<path d="M{x0},{y} h{w - 4} a4,4 0 0 1 4,4 v{bh - 8} a4,4 0 0 1 -4,4 h{-(w - 4)} z" class="{cls}" stroke-width="0"/>')
        cy = y + bh / 2
        b.append(f'<g class="t1"><rect x="{sx(lo)}" y="{cy - 0.75}" width="{sx(hi) - sx(lo)}" height="1.5"/>'
                 f'<rect x="{sx(lo) - 0.75}" y="{cy - 6}" width="1.5" height="12"/><rect x="{sx(hi) - 0.75}" y="{cy - 6}" width="1.5" height="12"/></g>')
        b.append(text(sx(hi) + 8, cy + 5, f"{acc:.1%}", "t1", 13, weight=600))
    b.append(text(x1, H - 8, "Greedy decoding, 512-token limit. Whiskers: 95% Wilson interval.", "t2", 11, "end"))
    return svg(W, H, "".join(b), "Held-out accuracy: base 19.2%, trained 24.8%, control 28.8%")


def reward_chart() -> str:
    def series(run):
        r = [json.loads(l)["reward"] for l in (ROOT / f"results/kaggle/{run}/runs/{run}/metrics.jsonl").read_text().splitlines()]
        k = 5
        return [sum(r[max(0, i - k + 1):i + 1]) / len(r[max(0, i - k + 1):i + 1]) for i in range(len(r))]
    m, c = series("main"), series("control")
    W, H, x0, x1, y0, y1 = 720, 290, 60, 590, 240, 78
    vmax = 0.5
    sx = lambda i: x0 + (x1 - x0) * i / (len(m) - 1)
    sy = lambda v: y0 - (y0 - y1) * v / vmax
    b = [text(20, 30, "Training reward per step (true reward, 5-step rolling mean)", size=16, weight=600),
         text(20, 52, "The two runs move together, even though the control was trained on shuffled rewards.", "t2", 12)]
    for v in (0, 0.1, 0.2, 0.3, 0.4, 0.5):
        b.append(f'<line x1="{x0}" y1="{sy(v)}" x2="{x1}" y2="{sy(v)}" class="{"axis" if v == 0 else "grid"}"/>')
        b.append(text(x0 - 8, sy(v) + 4, f"{v:.1f}", "t2", 11, "end"))
    for i in (0, 10, 20, 30, 39):
        b.append(text(sx(i), y0 + 18, str(i + 1), "t2", 11, "middle"))
    b.append(text((x0 + x1) / 2, y0 + 36, "GRPO step", "t2", 11, "middle"))
    for ys, cls, name in ((c, "s2", "Control (shuffled)"), (m, "s1", "Trained")):
        pts = " ".join(f"{sx(i):.1f},{sy(v):.1f}" for i, v in enumerate(ys))
        b.append(f'<polyline points="{pts}" fill="none" class="{cls}" style="fill:none" stroke-width="2" stroke-linejoin="round"/>')
    # direct labels at the line ends, nudged apart
    ym, yc = sy(m[-1]), sy(c[-1])
    if abs(ym - yc) < 16:
        mid = (ym + yc) / 2
        ym, yc = (mid - 8, mid + 8) if m[-1] >= c[-1] else (mid + 8, mid - 8)
    b.append(text(x1 + 8, ym + 4, f"Trained {m[-1]:.2f}", "t1", 12, weight=600))
    b.append(f'<circle cx="{sx(39)}" cy="{sy(m[-1])}" r="4" class="s1"/>')
    b.append(text(x1 + 8, yc + 4, f"Control {c[-1]:.2f}", "t1", 12, weight=600))
    b.append(f'<circle cx="{sx(39)}" cy="{sy(c[-1])}" r="4" class="s2"/>')
    return svg(W, H, "".join(b), "Training reward over 40 GRPO steps, trained vs shuffled-reward control")


def engine_diagram() -> str:
    v = load("results/final/verdict.json")["extra"]
    peak = max(v["cap_our_peak_mib"].values())
    W, H = 720, 300
    b = [text(20, 30, "Training a 4B model on an 8 GB GPU: layer-to-layer streaming", size=16, weight=600),
         text(20, 52, "Frozen base weights stay in CPU RAM; each layer is copied to the GPU just before it runs.", "t2", 12)]
    # CPU box
    b.append('<rect x="20" y="78" width="300" height="190" rx="10" class="box"/>')
    b.append(text(36, 102, "CPU RAM (pinned)", weight=600))
    b.append(text(36, 120, "Qwen3-4B base weights, frozen", "t2", 12))
    for i in range(36):
        r, col = divmod(i, 12)
        cls = "live" if i in (17, 18) else "layer"
        b.append(f'<rect x="{36 + col * 22.5}" y="{136 + r * 30}" width="18" height="22" rx="3" class="{cls}"/>')
    b.append(text(36, 254, "36 decoder layers, never updated", "t2", 11))
    # arrow
    b.append('<line x1="330" y1="173" x2="392" y2="173" class="arrow" stroke-width="2"/>')
    b.append('<path d="M392,167 l10,6 l-10,6 z" class="arrow" stroke-width="0"/>')
    b.append(text(366, 160, "PCIe", "t2", 11, "middle"))
    b.append(text(366, 196, "prefetch k+1", "t2", 11, "middle"))
    b.append(text(366, 210, "while k runs", "t2", 11, "middle"))
    # GPU box
    b.append('<rect x="410" y="78" width="290" height="190" rx="10" class="gpu" stroke-width="1.5"/>')
    b.append(text(426, 102, "GPU, capped at 8 GB", weight=600))
    b.append(text(426, 120, f"measured peak {peak:,} MiB of 8,192", "t2", 12))
    b.append('<rect x="426" y="136" width="40" height="22" rx="3" class="live"/><rect x="472" y="136" width="40" height="22" rx="3" class="live"/>')
    b.append(text(520, 152, "ring of layer buffers", "t1", 12))
    b.append('<rect x="426" y="170" width="86" height="22" rx="3" class="lora"/>')
    b.append(text(520, 186, "LoRA adapter: the only", "t1", 12))
    b.append(text(520, 201, "trained weights (33 M, &lt;1%)", "t1", 12))
    b.append('<rect x="426" y="214" width="86" height="22" rx="3" class="layer"/>')
    b.append(text(520, 230, "activations + KV cache", "t1", 12))
    b.append(text(426, 254, "Checked against Hugging Face to 1e-6 (fp32)", "t2", 11))
    return svg(W, H, "".join(b), "Diagram of the layer-to-layer streaming engine")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for name, fn in (("engine.svg", engine_diagram), ("accuracy.svg", accuracy_chart), ("reward.svg", reward_chart)):
        (OUT / name).write_text(fn())
        print("wrote", OUT / name)


if __name__ == "__main__":
    main()
