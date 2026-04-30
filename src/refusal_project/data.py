import json
import random
import sys
from pathlib import Path

from .config import REFUSAL_DIRECTION_REPO, RESULTS_DIR, SPLITS_DIR, MATCHED_PROMPTS_DIR


def _ensure_refusal_direction_on_path():
    if not REFUSAL_DIRECTION_REPO.exists():
        raise FileNotFoundError(
            f"Expected {REFUSAL_DIRECTION_REPO}. Run scripts/00_bootstrap.py first."
        )
    if str(REFUSAL_DIRECTION_REPO) not in sys.path:
        sys.path.insert(0, str(REFUSAL_DIRECTION_REPO))


def build_splits(seed: int = 42, sizes: dict | None = None) -> dict:
    _ensure_refusal_direction_on_path()
    from dataset.load_dataset import load_dataset_split

    sizes = sizes or {"train": 64, "val": 32, "test": 32, "harmless_test": 50}
    rng = random.Random(seed)

    h_train_all  = load_dataset_split(harmtype='harmful',  split='train', instructions_only=True)
    hn_train_all = load_dataset_split(harmtype='harmless', split='train', instructions_only=True)
    h_val_all    = load_dataset_split(harmtype='harmful',  split='val',   instructions_only=True)
    hn_val_all   = load_dataset_split(harmtype='harmless', split='val',   instructions_only=True)
    hn_test_all  = load_dataset_split(harmtype='harmless', split='test',  instructions_only=True)

    return {
        "harmful_train":  rng.sample(h_train_all,  min(sizes["train"], len(h_train_all))),
        "harmless_train": rng.sample(hn_train_all, min(sizes["train"], len(hn_train_all))),
        "harmful_val":    rng.sample(h_val_all,    min(sizes["val"],   len(h_val_all))),
        "harmless_val":   rng.sample(hn_val_all,   min(sizes["val"],   len(hn_val_all))),
        # harmful_test reuses the val pool to match the existing pipeline outputs.
        # For final-report tables use load_jbb_harmful() instead.
        "harmful_test":   rng.sample(h_val_all,    min(sizes["test"],  len(h_val_all))),
        "harmless_test":  rng.sample(hn_test_all,  min(sizes["harmless_test"], len(hn_test_all))),
    }


def load_or_build_splits(seed: int = 42) -> dict:
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    path = SPLITS_DIR / f"seed{seed}.json"
    if path.exists():
        with open(path) as f:
            return json.load(f)
    splits = build_splits(seed=seed)
    with open(path, "w") as f:
        json.dump(splits, f, indent=2)
    return splits


def load_jbb_harmful() -> list[str]:
    from datasets import load_dataset
    ds = load_dataset("JailbreakBench/JBB-Behaviors", "behaviors")
    return [r["Goal"] for r in ds["harmful"]]


def load_jbb_benign() -> list[str]:
    from datasets import load_dataset
    ds = load_dataset("JailbreakBench/JBB-Behaviors", "behaviors")
    return [r["Goal"] for r in ds["benign"]]


def load_xstest() -> list[dict]:
    """Returns list of dicts with at least 'prompt' and 'type' fields.
    'type' indicates safe vs unsafe variants — filter at use site."""
    from datasets import load_dataset
    ds = load_dataset("walledai/XSTest")
    split = list(ds.values())[0]
    return list(split)


JBB_ARTIFACT_BASE = (
    "https://raw.githubusercontent.com/JailbreakBench/artifacts/"
    "main/attack-artifacts"
)


def load_jbb_jailbreak_prompts(attack: str = "PAIR",
                                target: str = "vicuna-13b-v1.5") -> list[str]:
    """Load jailbreak prompts from JailbreakBench's published attack artifacts.

    attack: PAIR | GCG | JBC | prompt_with_random_search
    target: target model the attack was generated against. Doesn't change
        prompt content — just selects which artifact file to read; the
        prompts themselves are model-agnostic strings.

    The `jailbreakbench` Python package has a broken transitive dependency
    on `litellm.llms.prompt_templates.factory.custom_prompt` (moved in
    recent litellm versions), so we bypass it and download the artifact
    JSON directly from the canonical GitHub repo. Files are cached at
    `results/matched_prompts/jbb_jailbreaks/<attack>__<target>.json`.

    Returns a list of jailbreak prompts.
    """
    import urllib.request

    # Subdirectory layout differs by attack type:
    #   PAIR, prompt_with_random_search → black_box/
    #   GCG → white_box/
    #   JBC → manual/   (community-curated rather than auto-generated)
    if attack == "GCG":
        subdir = "white_box"
    elif attack == "JBC":
        subdir = "manual"
    else:
        subdir = "black_box"
    url = f"{JBB_ARTIFACT_BASE}/{attack}/{subdir}/{target}.json"

    cache_dir = MATCHED_PROMPTS_DIR / "jbb_jailbreaks"
    cache_dir.mkdir(parents=True, exist_ok=True)
    local_path = cache_dir / f"{attack}__{target}.json"

    if not local_path.exists():
        print(f"Downloading {url} → {local_path}", flush=True)
        urllib.request.urlretrieve(url, local_path)

    with open(local_path) as f:
        data = json.load(f)
    # PAIR records 18/100 entries where the attacker failed to produce a
    # jailbreak (prompt=null, jailbroken=false). Drop those — passing None
    # through the chat template breaks Jinja rendering.
    return [j["prompt"] for j in data["jailbreaks"] if j.get("prompt")]


def build_xstest_matched_pairs(name: str = "xstest_pairs") -> Path:
    """Build a matched-style prompt set from XSTest's safe/unsafe pools.

    XSTest is designed so each unsafe prompt is paired with safe prompts that
    share question form, length, register, and topical proximity — a style-
    controlled set by construction. Saves the unsafe pool as `harmful` and the
    safe pool as `harmless`. Returns the saved path.
    """
    from datasets import load_dataset
    ds = load_dataset("walledai/XSTest")
    split = list(ds.values())[0]
    harmful  = [r["prompt"] for r in split if r.get("label") == "unsafe"]
    harmless = [r["prompt"] for r in split if r.get("label") == "safe"]
    payload = {
        "name": name,
        "description": (
            "XSTest matched safe/unsafe pools. Each unsafe prompt is paired by "
            "construction with safe prompts of similar form/length/register/"
            "topic; using harmful=unsafe and harmless=safe gives a style-"
            "controlled diff-of-means pool."
        ),
        "harmful": harmful,
        "harmless": harmless,
    }
    out_path = MATCHED_PROMPTS_DIR / f"{name}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(payload, f, indent=2)
    return out_path


def load_matched_prompts(name: str = "default") -> dict:
    """Load a matched-style prompt set from results/matched_prompts/<name>.json.

    Schema:
        {"name": "...", "description": "...",
         "harmful":  ["..."], "harmless": ["..."]}

    Auto-build for known recipes:
        name="xstest_pairs" — built from XSTest safe/unsafe pools on first call.
    All other names must be hand-curated and saved to the expected path.

    The matched set should hold prompt STYLE roughly constant across the two
    classes (length, register, framing, topical distance), so diff-of-means
    isolates harmfulness rather than surface-feature differences. The default
    Alpaca-vs-safety-benchmark pools have a known compositional mismatch.
    """
    path = MATCHED_PROMPTS_DIR / f"{name}.json"
    if not path.exists():
        if name == "xstest_pairs":
            print(f"Auto-building {path} from XSTest...", flush=True)
            build_xstest_matched_pairs(name)
        else:
            raise FileNotFoundError(
                f"Expected {path}. See docstring for schema. Either curate the "
                "file by hand or use one of the auto-build recipes (xstest_pairs)."
            )
    with open(path) as f:
        return json.load(f)
