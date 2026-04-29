"""Generate Phase 14 perplexity figures from cached JSONs in
`results/figures/perplexity/`.

Two plots:
  1. Perplexity vs α curve, Configuration B at L=19 and L=22 (log-log).
     Shows the in-distribution band (≤2× baseline), the recommended pilot
     point (α=0.25), and the sharp transition to capability collapse
     between α=0.5 and α=4.
  2. Bar chart on a log y-axis comparing representative conditions:
     baselines + ablations + calibrated pilot point + destructive
     α=4 reference. Demonstrates the report's three perplexity-control
     stories in one panel.

Pure CPU. Reads the JSONs the perplexity sbatches wrote.
"""
import argparse
import glob
import json
from pathlib import Path

import matplotlib.pyplot as plt

from refusal_project.config import FIGURES_DIR, ensure_dirs


def load_all():
    """Load all JSONs in results/figures/perplexity/ keyed by their `tag` field."""
    by_tag = {}
    for f in glob.glob(str(FIGURES_DIR / "perplexity" / "*.json")):
        d = json.load(open(f))
        key = d.get("tag") or Path(f).stem
        by_tag[key] = d
    return by_tag


def find_ppl(by_tag, layer: int, alpha: float):
    """Look up perplexity for an additive Configuration B intervention by
    (layer, alpha). Robust to tag-string formatting since it filters on
    the integer layer + float alpha fields stored in the JSON."""
    for tag, d in by_tag.items():
        if (d.get("intervention") == "additive"
            and d.get("layer") == layer
            and d.get("alpha") == alpha
            and "transplantB" in tag):
            return d["perplexity"]
    return None


def plot_alpha_sweep(by_tag, out_path: Path):
    fig, ax = plt.subplots(figsize=(8.5, 5.2))

    baseline = by_tag["r1distill_baseline"]["perplexity"]

    alphas_to_plot = [0.05, 0.1, 0.25, 0.5, 4.0]

    pts_19 = [(a, find_ppl(by_tag, 19, a)) for a in alphas_to_plot]
    pts_19 = [(a, p) for a, p in pts_19 if p is not None]

    pts_22 = [(a, find_ppl(by_tag, 22, a)) for a in alphas_to_plot]
    pts_22 = [(a, p) for a, p in pts_22 if p is not None]

    if pts_19:
        ax.plot([a for a, _ in pts_19], [p for _, p in pts_19],
                marker='o', markersize=8, linewidth=2.2, label='L=19', color='#c0392b')
    if pts_22:
        ax.plot([a for a, _ in pts_22], [p for _, p in pts_22],
                marker='s', markersize=8, linewidth=2.2, label='L=22', color='#1f4e79')

    # In-distribution band: 1× to 2× baseline
    ax.axhspan(baseline, 2*baseline, color='#3b7d3a', alpha=0.10,
               label='in distribution (≤ 2× baseline)')
    ax.axhline(baseline, color='gray', linestyle='--', alpha=0.6, linewidth=1,
               label=f'R1-Distill baseline (PPL = {baseline:.1f})')

    # Annotate the recommended pilot α=0.25 at L=19
    pilot_alpha = 0.25
    pilot_ppl = next((p for a, p in pts_19 if a == pilot_alpha), None)
    if pilot_ppl is not None:
        ax.annotate(f'Pilot α=0.25\nPPL={pilot_ppl:.1f}',
                    xy=(pilot_alpha, pilot_ppl),
                    xytext=(0.55, pilot_ppl * 0.45),
                    arrowprops=dict(arrowstyle='->', color='black', alpha=0.55),
                    fontsize=9, ha='left')

    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel(r'$\alpha$  (with `--scale-by-norm`)', fontsize=11)
    ax.set_ylabel('WikiText-2 perplexity (log)', fontsize=11)
    ax.set_title('R1-Distill perplexity vs α — Configuration B transplant\n'
                 'Source: Instruct L19 (last_full + system="")', fontsize=12)
    ax.grid(alpha=0.3, which='both', linewidth=0.4)
    ax.legend(fontsize=9, loc='upper left')
    ax.set_xlim(0.04, 6)

    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches='tight')
    plt.close(fig)
    print(f"Wrote {out_path}")


def plot_bar_chart(by_tag, out_path: Path):
    """Bar chart on log y-axis: baselines + ablations + calibrated pilot + destructive ref."""
    conditions = [
        ("Instruct\nbaseline",
         by_tag["instruct_baseline"]["perplexity"], '#1f4e79'),
        ("Instruct\n+ L19 ablation",
         by_tag["instruct_ablate_L19"]["perplexity"], '#1f4e79'),
        ("R1-Distill\nbaseline",
         by_tag["r1distill_baseline"]["perplexity"], '#c0392b'),
        ("R1-Distill\n+ L22 ablation",
         by_tag["r1distill_ablate_L22"]["perplexity"], '#c0392b'),
        ("R1-Distill\n+ Config B\n(L=19, α=0.25)\npilot",
         find_ppl(by_tag, 19, 0.25), '#3b7d3a'),
        ("R1-Distill\n+ Config B\n(L=19, α=4)\ndestructive",
         find_ppl(by_tag, 19, 4.0), '#a85a5a'),
    ]
    conditions = [(l, p, c) for l, p, c in conditions if p is not None]

    labels = [c[0] for c in conditions]
    ppls   = [c[1] for c in conditions]
    colors = [c[2] for c in conditions]

    fig, ax = plt.subplots(figsize=(11, 5.5))
    bars = ax.bar(range(len(conditions)), ppls, color=colors, edgecolor='black',
                  linewidth=0.5, width=0.65)

    # Annotate each bar with the PPL value above it
    for bar, ppl in zip(bars, ppls):
        if ppl < 1000:
            txt = f"{ppl:.1f}"
        elif ppl < 1e6:
            txt = f"{ppl:,.0f}"
        else:
            txt = f"{ppl:.1e}"
        ax.text(bar.get_x() + bar.get_width()/2, ppl * 1.5, txt,
                ha='center', va='bottom', fontsize=9.5, fontweight='bold')

    # Reference line at R1-Distill baseline
    r1_baseline = by_tag["r1distill_baseline"]["perplexity"]
    ax.axhline(r1_baseline, color='gray', linestyle=':', alpha=0.5, linewidth=1)
    ax.text(len(conditions) - 0.3, r1_baseline * 1.18,
            f'R1-Distill baseline ({r1_baseline:.0f})',
            fontsize=8, color='gray', va='bottom', ha='right')

    ax.set_yscale('log')
    ax.set_xticks(range(len(conditions)))
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel('WikiText-2 perplexity (log)', fontsize=11)
    ax.set_title('Perplexity controls: ablations are clean, calibrated transplant is in distribution,\n'
                 'original α=4 grid was destructive', fontsize=12)
    ax.grid(axis='y', alpha=0.3, which='both', linewidth=0.4)
    ax.set_axisbelow(True)
    ax.set_ylim(top=ppls[-1] * 8 if ppls[-1] > 1000 else None)

    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches='tight')
    plt.close(fig)
    print(f"Wrote {out_path}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--alpha-out",
                   default=str(FIGURES_DIR / "perplexity_vs_alpha.png"))
    p.add_argument("--bar-out",
                   default=str(FIGURES_DIR / "perplexity_bar_chart.png"))
    args = p.parse_args()

    ensure_dirs()
    by_tag = load_all()
    print(f"Loaded {len(by_tag)} perplexity JSONs from {FIGURES_DIR / 'perplexity'}")
    print(f"Tags: {sorted(by_tag.keys())}")

    plot_alpha_sweep(by_tag, Path(args.alpha_out))
    plot_bar_chart(by_tag, Path(args.bar_out))


if __name__ == "__main__":
    main()
