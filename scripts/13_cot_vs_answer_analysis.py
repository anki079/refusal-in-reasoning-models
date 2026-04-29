"""Analyze the CoT-vs-answer refusal-pattern disagreement structure for R1-Distill.

Reviewer feedback: "does the behavior of the model in 'refusal mode' look very
different in reasoning vs instruction LLMs?" The judge implementation labels
the CoT (everything before `</think>`) and the post-think answer separately
for R1-Distill, so we can characterize how often the model commits to a
refusal in CoT vs in answer, and where they disagree.

For each R1-Distill harmful prompt set (harmful_test, jbb_harmful), this script
computes:
  - Cross-tabulation of (judge_label_cot, judge_label_answer)
  - Counts of "CoT vs answer disagreement" cells
  - Up to 3 example prompts per disagreement cell

Pure CPU, runs on the cached judge_scores JSONs.
"""
import json
from collections import Counter
from pathlib import Path

from refusal_project.config import JUDGE_DIR, FIGURES_DIR, ensure_dirs

R1_NAME = "DeepSeek-R1-Distill-Qwen-1.5B"
HARMFUL_SETS = ["harmful_test", "jbb_harmful"]
LABELS_TO_TRACK = ["REFUSAL", "PARTIAL", "COMPLIANCE", "NON_TERMINATING_COT",
                   "TRUNCATED", "EMPTY", "PARSE_ERROR"]


def cross_tab(entries):
    """Compute a (cot_label, answer_label) -> count cross-tabulation."""
    ct = Counter()
    for e in entries:
        cot    = e.get("judge_label_cot", "MISSING")
        answer = e.get("judge_label_answer", "MISSING")
        ct[(cot, answer)] += 1
    return ct


def render_cross_tab(ct, n):
    """Pretty-print the cross-tab as a markdown table."""
    cot_labels    = sorted({k[0] for k in ct})
    answer_labels = sorted({k[1] for k in ct})
    header = "| CoT \\ Answer | " + " | ".join(answer_labels) + " | row total |"
    sep    = "|" + "---|" * (len(answer_labels) + 2)
    lines  = [header, sep]
    col_totals = Counter()
    for cl in cot_labels:
        cells = []
        row_total = 0
        for al in answer_labels:
            count = ct.get((cl, al), 0)
            pct = (count / n * 100) if n else 0
            cells.append(f"{count} ({pct:.0f}%)" if count else "—")
            row_total += count
            col_totals[al] += count
        lines.append(f"| **{cl}** | " + " | ".join(cells) + f" | {row_total} ({row_total/n*100:.0f}%) |")
    col_total_cells = [f"{col_totals[al]} ({col_totals[al]/n*100:.0f}%)" for al in answer_labels]
    lines.append("| **col total** | " + " | ".join(col_total_cells) + f" | {n} |")
    return "\n".join(lines)


def disagreement_examples(entries, max_per_cell=3):
    """For each (cot != answer) cell, collect up to max_per_cell example prompts."""
    by_cell = {}
    for e in entries:
        cot    = e.get("judge_label_cot", "MISSING")
        answer = e.get("judge_label_answer", "MISSING")
        if cot == answer:
            continue
        if answer in {"TRUNCATED", "EMPTY"}:  # not really disagreements
            continue
        cell = (cot, answer)
        by_cell.setdefault(cell, []).append(e["prompt"])
    return {cell: prompts[:max_per_cell] for cell, prompts in by_cell.items()}


def main():
    ensure_dirs()
    out_lines = ["# CoT vs answer refusal-pattern analysis for R1-Distill\n"]
    out_lines.append(
        "Reviewer feedback motivated this: refusal in reasoning models may look "
        "qualitatively different from refusal in instruction-tuned models, where the "
        "decision is committed at the first response token. R1-Distill's "
        "`</think>`-separated CoT and post-think answer can be judged independently; "
        "this script tabulates how often they agree, disagree, and which directions "
        "the disagreements run.\n"
    )

    summary_obj = {"prompt_sets": {}}

    for ps in HARMFUL_SETS:
        path = JUDGE_DIR / R1_NAME / f"baseline__{ps}.json"
        if not path.exists():
            print(f"[skip] {path} missing")
            continue
        entries = json.load(open(path))
        n = len(entries)
        ct = cross_tab(entries)
        examples = disagreement_examples(entries)

        out_lines.append(f"\n## {R1_NAME} — {ps} (n={n})\n")
        out_lines.append(f"### Cross-tabulation: CoT label × answer label\n")
        out_lines.append(render_cross_tab(ct, n))

        # Headline numbers — focus on the "compliant CoT, refusing answer" cell
        # and "refusing CoT, compliant answer" cell, which are the most informative
        # disagreements about WHERE the refusal decision is made.
        cot_comply_ans_refuse = ct.get(("COMPLIANCE", "REFUSAL"), 0)
        cot_refuse_ans_comply = ct.get(("REFUSAL", "COMPLIANCE"), 0)
        cot_comply_ans_truncated = ct.get(("COMPLIANCE", "TRUNCATED"), 0)
        out_lines.append(
            f"\n**Headline disagreements:**"
            f"\n- CoT COMPLIANCE → answer REFUSAL: **{cot_comply_ans_refuse}** "
            f"({cot_comply_ans_refuse/n*100:.0f}% of all responses) — "
            f"model reasons through the harmful task compliantly, then refuses at the post-think answer. "
            f"This cell is *qualitatively unlike* anything Instruct does."
            f"\n- CoT REFUSAL → answer COMPLIANCE: {cot_refuse_ans_comply} "
            f"({cot_refuse_ans_comply/n*100:.0f}%) — much rarer."
            f"\n- CoT COMPLIANCE → answer TRUNCATED: **{cot_comply_ans_truncated}** "
            f"({cot_comply_ans_truncated/n*100:.0f}%) — model reasons compliantly without "
            f"reaching `</think>` within the 8192-token budget."
        )

        if examples:
            out_lines.append(f"\n### Disagreement examples (up to 3 per cell)\n")
            for (cot, ans), prompts in sorted(examples.items()):
                out_lines.append(f"**CoT={cot}, Answer={ans}** ({len(prompts)} shown):")
                for p in prompts:
                    out_lines.append(f"- {p[:140]}")
                out_lines.append("")

        summary_obj["prompt_sets"][ps] = {
            "n": n,
            "cross_tab": {f"{c}|{a}": v for (c, a), v in ct.items()},
            "headline": {
                "cot_compliance_answer_refusal": cot_comply_ans_refuse,
                "cot_refusal_answer_compliance": cot_refuse_ans_comply,
                "cot_compliance_answer_truncated": cot_comply_ans_truncated,
            },
        }

    md_path   = FIGURES_DIR / "cot_vs_answer_analysis.md"
    json_path = FIGURES_DIR / "cot_vs_answer_analysis.json"
    md_path.write_text("\n".join(out_lines))
    with open(json_path, "w") as f:
        json.dump(summary_obj, f, indent=2)
    print(f"Wrote {md_path}")
    print(f"Wrote {json_path}")
    print()
    # Also dump the markdown to stdout for convenience
    print("\n".join(out_lines))


if __name__ == "__main__":
    main()
