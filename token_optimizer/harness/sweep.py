"""Measurement-driven parameter sweep with paired bootstrap confidence intervals."""

import json
import os
from typing import Dict, List, Optional

from optimizers.context.trim import (
    make_token_budget_trimmer,
    make_trimmer,
)

from .pipeline import Pipeline, identity_transform
from .runner import evaluate
from .stats import (
    bootstrap_paired_delta_ci,
    minimum_detectable_effect,
    significance,
)

# v3: f1_mde is computed from the baseline spread with t values and may be
# None. v2 checkpoints hold the old difference-based MDE (which could be 0.0),
# so they must not be resumed into a v3 run.
CHECKPOINT_VERSION = 3
BOOTSTRAP_B = 2000
BOOTSTRAP_SEED = 42


def _point(
    keep_ratio: float,
    summary: Dict,
    base: Dict,
    f1_ci=None,
) -> Dict:
    """Build one curve point, including uncertainty when available."""

    base_tok = base["avg_total_tokens"] or 1e-9
    saved = 100.0 * (1 - summary["avg_total_tokens"] / base_tok)

    point = {
        "keep_ratio": keep_ratio,
        "avg_total_tokens": summary["avg_total_tokens"],
        "tokens_saved_pct": saved,
        "exact_match": summary["exact_match"],
        "f1": summary["f1"],
        "em_delta": summary["exact_match"] - base["exact_match"],
        "f1_delta": summary["f1"] - base["f1"],
    }

    if f1_ci is not None:
        _, ci_low, ci_high = f1_ci

        point["f1_delta_ci_low"] = ci_low * 100.0
        point["f1_delta_ci_high"] = ci_high * 100.0
        point["f1_significance"] = significance(ci_low, ci_high)

    return point


def _fmt_mde(mde) -> str:
    return "unknown" if mde is None else f"{mde:.2f}"


def _ckpt_path(outdir: str) -> str:
    return os.path.join(outdir, "checkpoint.jsonl")


def _metadata(
    dataset,
    dataset_label,
    relevance,
    keep_ratios,
    client,
    trim_mode,
) -> Dict:
    """Metadata identifying the experiment configuration."""

    return {
        "type": "meta",
        "version": CHECKPOINT_VERSION,
        "dataset": dataset_label,
        "dataset_n": len(dataset),
        "relevance": relevance.name,
        "ratios": sorted(
            {float(r) for r in keep_ratios if 0.0 < r < 1.0},
            reverse=True,
        ),
        "client": getattr(client, "name", "unknown"),
        "provider": getattr(client, "provider", "unknown"),
        "model": getattr(client, "model", None),
        "seed": BOOTSTRAP_SEED,
        "trim_mode": trim_mode,
    }


def _same_metadata(actual: Dict, expected: Dict) -> bool:
    """Return whether an existing checkpoint belongs to this experiment."""

    keys = (
        "version",
        "dataset",
        "dataset_n",
        "relevance",
        "ratios",
        "client",
        "provider",
        "model",
        "seed",
        "trim_mode",
    )

    return all(actual.get(k) == expected.get(k) for k in keys)


def _load_checkpoint(
    outdir: str,
    expected_meta: Optional[Dict] = None,
) -> Dict[str, Dict]:
    """
    Load completed points.

    A checkpoint without matching metadata is rejected rather than silently
    reused. This prevents stale benchmark results from contaminating a run.
    """

    path = _ckpt_path(outdir)

    if not os.path.exists(path):
        return {}

    done: Dict[str, Dict] = {}
    metadata = None

    with open(path) as f:
        for line in f:
            line = line.strip()

            if not line:
                continue

            obj = json.loads(line)

            if obj.get("type") == "meta":
                metadata = obj
            else:
                done[obj["label"]] = obj

    if expected_meta is not None:
        if metadata is None:
            raise RuntimeError(
                "Checkpoint has no experiment metadata and cannot be safely resumed. "
                "Delete results/checkpoint.jsonl and run again."
            )

        if not _same_metadata(metadata, expected_meta):
            raise RuntimeError(
                "Checkpoint configuration does not match this run. "
                "Delete results/checkpoint.jsonl before starting a new experiment."
            )

    return done


def _write_metadata(outdir: str, metadata: Dict) -> None:
    os.makedirs(outdir, exist_ok=True)

    with open(_ckpt_path(outdir), "w") as f:
        f.write(json.dumps(metadata) + "\n")


def _save_checkpoint(outdir: str, label: str, point: Dict) -> None:
    os.makedirs(outdir, exist_ok=True)

    with open(_ckpt_path(outdir), "a") as f:
        f.write(
            json.dumps(
                {
                    "type": "point",
                    "label": label,
                    **point,
                }
            )
            + "\n"
        )


def _ci_for_rows(
    base_rows: List[Dict],
    candidate_rows: List[Dict],
):
    """Calculate paired bootstrap CI and MDE for candidate F1 vs baseline."""

    base_f1 = [row["f1"] for row in base_rows]
    candidate_f1 = [row["f1"] for row in candidate_rows]

    ci = bootstrap_paired_delta_ci(
        base_f1,
        candidate_f1,
        B=BOOTSTRAP_B,
        seed=BOOTSTRAP_SEED,
    )

    # MDE from the baseline's per-example spread (None when it can't be known).
    mde = minimum_detectable_effect(base_f1)

    return ci, mde


def run_sweep(
    client,
    dataset,
    relevance,
    keep_ratios: List[float],
    outdir: str = "results",
    trim_mode: str = "sentence",
    dataset_label: str = "unknown",
) -> (Dict, List[Dict]):
    """
    Run baseline + trimmer at each keep ratio.

    Every candidate stores per-example F1 values so the quality delta can be
    evaluated with paired bootstrap confidence intervals.
    """

    os.makedirs(outdir, exist_ok=True)

    expected_meta = _metadata(
        dataset,
        dataset_label,
        relevance,
        keep_ratios,
        client,
        trim_mode,
    )

    checkpoint_exists = os.path.exists(_ckpt_path(outdir))

    if checkpoint_exists:
        done = _load_checkpoint(outdir, expected_meta)
    else:
        done = {}
        _write_metadata(outdir, expected_meta)

    # ---------------------------------------------------------
    # BASELINE
    # ---------------------------------------------------------

    if "baseline" in done:
        base_point = done["baseline"]

        base = {
            "exact_match": base_point["exact_match"],
            "f1": base_point["f1"],
            "avg_total_tokens": base_point["avg_total_tokens"],
            "_rows": base_point.get("rows", []),
        }

        if not base["_rows"]:
            raise RuntimeError(
                "Baseline checkpoint has no per-example rows. "
                "Delete results/checkpoint.jsonl and run again."
            )

        print(
            "  [resume] baseline loaded from checkpoint "
            f"(EM={base['exact_match']:.2f}  "
            f"F1={base['f1']:.2f}  "
            f"tok={base['avg_total_tokens']:.1f})"
        )

    else:
        print("  running baseline...")

        base_summary, base_rows = evaluate(
            Pipeline(client, identity_transform),
            dataset,
            verbose=False,
        )

        base = {
            "exact_match": base_summary["exact_match"],
            "f1": base_summary["f1"],
            "avg_total_tokens": base_summary["avg_total_tokens"],
            "_rows": base_rows,
        }

        base_pt = _point(
            1.0,
            base_summary,
            base,
        )

        # Store only what is necessary for future paired comparisons.
        base_pt["rows"] = [
            {"f1": row["f1"], "em": row["em"]}
            for row in base_rows
        ]

        _save_checkpoint(outdir, "baseline", base_pt)

        print(
            "  baseline done  "
            f"(EM={base['exact_match']:.2f}  "
            f"F1={base['f1']:.2f}  "
            f"tok={base['avg_total_tokens']:.1f})"
        )

    # ---------------------------------------------------------
    # CANDIDATES
    # ---------------------------------------------------------

    points: List[Dict] = [
        _point(1.0, base, base)
    ]

    ratios_sorted = sorted(
        {r for r in keep_ratios if 0.0 < r < 1.0},
        reverse=True,
    )

    total = len(ratios_sorted)

    for i, kr in enumerate(ratios_sorted, 1):
        label = f"kr_{kr:.4f}"

        if label in done:
            stored = done[label]

            pt = {
                k: v
                for k, v in stored.items()
                if k not in ("label", "type", "rows")
            }

            points.append(pt)

            print(
                f"  [{i}/{total}] keep_ratio={kr} "
                "[resumed from checkpoint] "
                f"saved={pt['tokens_saved_pct']:.1f}% "
                f"F1={pt['f1']:.2f} "
                f"F1d={pt['f1_delta']:+.2f} "
                f"CI=[{pt.get('f1_delta_ci_low', float('nan')):.2f}, "
                f"{pt.get('f1_delta_ci_high', float('nan')):.2f}]"
            )

            continue

        print(
            f"  [{i}/{total}] keep_ratio={kr} "
            f"running {len(dataset)} examples..."
        )

        if trim_mode == "sentence":
            trim = make_trimmer(
                relevance,
                keep_ratio=kr,
            )
        elif trim_mode == "token_budget":
            trim = make_token_budget_trimmer(
                relevance,
                keep_ratio=kr,
            )
        else:
            raise ValueError(
        f"Unknown trim_mode: {trim_mode!r}. "
        "Expected 'sentence' or 'token_budget'."
    )

        summary, candidate_rows = evaluate(
            Pipeline(client, trim),
            dataset,
            verbose=False,
        )

        f1_ci, f1_mde = _ci_for_rows(base["_rows"], candidate_rows)

        pt = _point(
            kr,
            summary,
            base,
            f1_ci=f1_ci,
        )
        pt["f1_mde"] = None if f1_mde is None else f1_mde * 100.0

        pt["rows"] = [
            {"f1": row["f1"], "em": row["em"]}
            for row in candidate_rows
        ]

        _save_checkpoint(
            outdir,
            label,
            pt,
        )

        points.append(
            {
                k: v
                for k, v in pt.items()
                if k != "rows"
            }
        )

        print(
            f"           done  "
            f"saved={pt['tokens_saved_pct']:.1f}%  "
            f"F1={pt['f1']:.2f}  "
            f"F1d={pt['f1_delta']:+.2f}  "
            f"CI=[{pt['f1_delta_ci_low']:.2f}, "
            f"{pt['f1_delta_ci_high']:.2f}]  "
            f"MDE={_fmt_mde(pt.get('f1_mde'))} "
            f"{pt['f1_significance']}"
        )

    points.sort(
        key=lambda p: p["tokens_saved_pct"]
    )

    return base, points


def rejection_reason(p: Dict, max_f1_drop: float = 2.0) -> Optional[str]:
    """Why a candidate point cannot be recommended, or None if it is eligible.

    A point is only safe to ship when BOTH hold:
      - its F1-delta interval stays within the allowed drop, and
      - the experiment could actually have seen a drop that size (MDE known
        and no larger than the allowed drop).

    Without the second check, a candidate that matches the baseline on every
    example gets the interval [0, 0] and looks "certainly safe" at n=6, when
    the run simply had no power to see a loss.
    """
    budget = abs(max_f1_drop)

    ci_low = p.get("f1_delta_ci_low")
    ci_high = p.get("f1_delta_ci_high")
    if ci_low is None or ci_high is None:
        return "no confidence interval"

    if ci_low < -budget:
        return f"interval low end {ci_low:+.2f} is below the allowed -{budget:.1f}"

    mde = p.get("f1_mde")
    if mde is None:
        return "MDE unknown: the run cannot tell how large a loss it could detect"

    if mde > budget:
        return (
            f"underpowered: MDE {mde:.2f} is larger than the allowed "
            f"{budget:.1f}-point drop"
        )

    return None


def recommend(
    points: List[Dict],
    max_f1_drop: float = 2.0,
) -> Optional[Dict]:
    """
    Recommend the highest-saving operating point that is demonstrably safe:
    its confidence interval stays within the allowed F1 drop AND the
    experiment had enough power (MDE) to detect a drop of that size.

    Points with no CI or no known MDE are never considered safe.
    See rejection_reason() for the exact rules.
    """

    eligible = [
        p
        for p in points
        if p["keep_ratio"] < 1.0 and rejection_reason(p, max_f1_drop) is None
    ]

    if not eligible:
        return None

    return max(
        eligible,
        key=lambda p: p["tokens_saved_pct"],
    )
