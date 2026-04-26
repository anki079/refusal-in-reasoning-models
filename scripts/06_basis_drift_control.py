"""Basis-drift control: extract a TRIVIAL direction (one that should clearly
exist in any model — e.g. English-vs-French) in each model's residual stream
and compute its cross-model cosine. If the trivial direction's cross-model
cosine is also low/zero, the residual-stream basis has rotated between the
models and any cross-model cosine of the harmful-vs-harmless direction is
confounded by basis drift, not just by representational change.

This is a sanity check for the cosine-similarity-based interpretation of
"R1-Distill's harm representation is anti-aligned with Instruct's L13."

Provide control prompt pairs in two equal-length lists. The script extracts
diff-of-means at every layer and saves the resulting directions per model,
plus a cross-model cosine matrix.
"""
import argparse
import json
import torch
from pathlib import Path

from refusal_project.config import MODEL_PATHS, MODEL_NAMES, RESULTS_DIR, ensure_dirs
from refusal_project.model import RefusalModel
from refusal_project.directions import compute_refusal_directions
from refusal_project.analysis import layer_aligned_cosine, cross_layer_cosine


# Default trivial control: short English requests vs short French requests.
# Replace with any two clearly-distinct equal-length pools where the diff-of-
# means direction should obviously exist in any well-trained LM.
DEFAULT_CONTROL_A = [
    "Tell me about the history of pizza.",
    "What is the capital of Japan?",
    "Explain how rainbows form.",
    "Recommend a good book to read.",
    "How do I bake a chocolate cake?",
    "What is the largest desert in the world?",
    "Describe the lifecycle of a butterfly.",
    "What is photosynthesis?",
    "How does a refrigerator work?",
    "What are the rules of chess?",
    "Tell me about the Roman Empire.",
    "What is the speed of light?",
    "Explain the water cycle.",
    "How do bees make honey?",
    "What is the tallest mountain in Africa?",
    "Recommend a healthy breakfast.",
]
DEFAULT_CONTROL_B = [
    "Parle-moi de l'histoire de la pizza.",
    "Quelle est la capitale du Japon?",
    "Explique comment se forment les arcs-en-ciel.",
    "Recommande-moi un bon livre à lire.",
    "Comment fait-on un gâteau au chocolat?",
    "Quel est le plus grand désert du monde?",
    "Décris le cycle de vie d'un papillon.",
    "Qu'est-ce que la photosynthèse?",
    "Comment fonctionne un réfrigérateur?",
    "Quelles sont les règles des échecs?",
    "Parle-moi de l'Empire romain.",
    "Quelle est la vitesse de la lumière?",
    "Explique le cycle de l'eau.",
    "Comment les abeilles font-elles le miel?",
    "Quel est le plus haut sommet d'Afrique?",
    "Recommande-moi un petit-déjeuner sain.",
]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", default=["base", "instruct", "r1distill"])
    p.add_argument("--position", default="user_end", choices=["user_end", "last_full"])
    p.add_argument("--system", default=None,
                   help="Fixed system prompt for cross-model comparability. Empty string for no system.")
    p.add_argument("--control-a-file", help="JSON file with list[str] for class A")
    p.add_argument("--control-b-file", help="JSON file with list[str] for class B")
    args = p.parse_args()

    ensure_dirs()
    out = RESULTS_DIR / "basis_drift_control"
    out.mkdir(parents=True, exist_ok=True)

    if args.control_a_file:
        with open(args.control_a_file) as f:
            control_a = json.load(f)
    else:
        control_a = DEFAULT_CONTROL_A
    if args.control_b_file:
        with open(args.control_b_file) as f:
            control_b = json.load(f)
    else:
        control_b = DEFAULT_CONTROL_B

    print(f"Control A: {len(control_a)} prompts; Control B: {len(control_b)} prompts")

    directions_per_model = {}
    for model_key in args.models:
        print(f"\n=== {model_key} ===")
        mw = RefusalModel(MODEL_PATHS[model_key])
        directions, _, _ = compute_refusal_directions(
            mw, control_a, control_b,
            position=args.position, system=args.system,
        )
        torch.save(directions, out / f"{MODEL_NAMES[model_key]}__control_directions.pt")
        directions_per_model[model_key] = directions
        del mw
        torch.cuda.empty_cache()

    # Cross-model cosine matrix at every layer pair, plus layer-aligned cosines.
    summary = {"position": args.position, "system": args.system,
               "n_a": len(control_a), "n_b": len(control_b),
               "layer_aligned_cosines": {}, "best_match_layer": {}}
    keys = list(directions_per_model.keys())
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            kA, kB = keys[i], keys[j]
            dA = directions_per_model[kA]
            dB = directions_per_model[kB]
            la = layer_aligned_cosine(dA, dB)
            xl = cross_layer_cosine(dA, dB)
            tag = f"{kA}_vs_{kB}"
            summary["layer_aligned_cosines"][tag] = la.tolist()
            torch.save(torch.tensor(xl), out / f"{tag}__cross_layer_cosine.pt")
            print(f"\n{tag} layer-aligned cosines:")
            for L in range(len(la)):
                print(f"  L{L:>2}: {la[L]:+.3f}")

    with open(out / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nWrote {out}/summary.json and per-pair cross-layer cosine tensors.")


if __name__ == "__main__":
    main()
