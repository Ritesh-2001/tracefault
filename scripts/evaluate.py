"""Validate the cached judge results and score every arm. Loads no model.

--check validates the cache against the frozen protocol and stops before any scoring. Aggregates
go to results.json. Per-trace predictions stay in the local output folder.
"""

import argparse
import json
import tomllib
from pathlib import Path

import numpy as np
from run_judges import MAIN_ARMS, chosen_steps, cohort

from tracefault.categories import COARSE
from tracefault.judges.batch import PASSES, VARIANTS, plan, plan_steps
from tracefault.judges.cache import ResultCache
from tracefault.loaders.agentrx import join, read_records
from tracefault.protocol import verify
from tracefault.scoring.arms import (
    average_orders,
    learned_arms,
    perturbed_choices,
    rank_local,
    window_odds,
)
from tracefault.scoring.evaluate import (
    Item,
    Verdict,
    accuracy,
    breakdown,
    calibration,
    categories,
    chance,
    compare,
    compare_brier,
    distance_bin,
    fixed_position,
    interval,
    length_bin,
    macro_f1,
    position_bias,
    stability,
)
from tracefault.scoring.ranking import Settings

ROOT = Path(__file__).resolve().parents[1]
STUDY = tomllib.loads((ROOT / "experiments/configs/study.toml").read_text())
SHARED = STUDY["variants"]


def load(folder: Path, trajectories) -> tuple[dict, dict]:
    """Return caches and planned calls, refusing missing, extra or mismatched results."""
    steps = {t.trajectory_id: set(t.candidates) for t in trajectories}
    caches, calls, versions = {}, {}, set()
    for size, spec in STUDY["models"].items():
        for kind in ("full_trace", "local_step"):
            if kind == "local_step" and "C1" not in spec["arms"]:
                continue
            cache = ResultCache(folder / f"cohort-{size}-{kind}.jsonl")
            identities = {json.dumps(r["identity"]) for r in cache.results.values()}
            if len(identities) != 1:
                raise SystemExit(f"{size} {kind}: expected one judge identity")
            identity = json.loads(identities.pop())
            for name in ("id", "revision", "max_prompt_tokens"):
                if identity[name] != spec[name]:
                    raise SystemExit(f"{size} {kind}: {name} differs from the freeze")
            versions.add(tuple(identity[n] for n in ("mlx", "mlx-lm", "transformers")))
            planned = set()
            for variant in VARIANTS:
                if variant == "swap_labels" and kind == "full_trace":
                    continue
                rows = list(plan(trajectories, kind, variant, identity))
                calls[size, kind, variant] = rows
                planned |= {c.key for c in rows}
            if planned != set(cache.results):
                raise SystemExit(f"{size} {kind}: results differ from the planned calls")
            for row in cache.results.values():
                result = row["result"]
                if kind == "local_step" or not row["ok"]:
                    continue
                if result["number"] not in steps[row["trajectory_id"]]:
                    raise SystemExit(f"{size}: selected an unavailable step")
            caches[size, kind] = cache
            print(f"{size} {kind}: {len(planned)} results match the frozen plan")
    if len(versions) != 1:
        raise SystemExit("Software versions differ between runs")
    return caches, calls


def load_passes(args, trajectories, identity) -> dict[str, list[dict]]:
    """Return the results of the two single-step passes, or nothing before they have run."""
    size, rows = STUDY["inference"]["category_judge"], {}
    paths = {k: args.runs / f"cohort-{size}-{k}.jsonl" for k in PASSES}
    if not all(p.exists() for p in paths.values()):
        print("Category and confidence passes not run yet, so they are left out")
        return {}
    for kind, path in paths.items():
        targets = chosen_steps(kind, args.data, args.out / "predictions.jsonl")
        planned = {c.key for c in plan_steps(trajectories, kind, targets, identity)}
        cache = ResultCache(path)
        if planned != set(cache.results):
            raise SystemExit(f"{size} {kind}: results differ from the planned calls")
        rows[kind] = list(cache.results.values())
        print(f"{size} {kind}: {len(planned)} results match the plan")
    return rows


def full_trace(calls, cache) -> dict[str, Verdict]:
    verdicts = {}
    for call in calls:
        row = cache.results[call.key]
        result = row["result"]
        if row["ok"]:
            verdict = Verdict("ok", result["number"], result["confidence"])
        else:
            verdict = Verdict("resource" if result["kind"] == "resource" else "invalid")
        verdicts[call.trajectory.trajectory_id] = verdict
    return verdicts


def ranked(rows, field=None) -> dict[str, Verdict]:
    return {
        r["trajectory_id"]: Verdict("ok", r["number"], r[field] if field else None)
        for r in rows
    }


def cost(calls, cache) -> dict:
    """Warm inference per trace. Traces the machine could not run are left out."""
    seconds, tokens, peak, count = {}, 0, 0, 0
    for call in calls:
        row = cache.results[call.key]
        usage = row["result"].get("usage")
        if not usage or row["result"].get("kind") == "resource":
            continue
        name = call.trajectory.trajectory_id
        seconds[name] = seconds.get(name, 0) + usage["seconds"]
        tokens += usage["prompt_tokens"]
        peak = max(peak, usage["peak_memory_bytes"] or 0)
        count += 1
    values = list(seconds.values())
    return {
        "traces": len(values),
        "calls": count,
        "prompt_tokens": tokens,
        "total_minutes": sum(values) / 60,
        "median_seconds": float(np.median(values)),
        "p90_seconds": float(np.quantile(values, 0.9)),
        "peak_memory_gb": peak / 1e9,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="AgentRx folder")
    parser.add_argument("--runs", type=Path, required=True, help="Folder with cached results")
    parser.add_argument("--out", type=Path, help="Local folder for predictions and results")
    parser.add_argument("--check", action="store_true", help="Validate only, never score")
    args = parser.parse_args()
    if not args.check and not args.out:
        parser.error("--out is required unless --check is given")
    verify(ROOT)
    trajectories = cohort(args.data)
    caches, calls = load(args.runs, trajectories)
    if args.check:
        return

    # Annotations are first read here, after every result has been validated.
    gold = {}
    for domain, spec in STUDY["data"]["domains"].items():
        paths = (args.data / spec["trajectories"], args.data / spec["annotations"])
        data = join(*(read_records(p) for p in paths), domain)
        gold |= {g.trajectory_id: g for g in data.gold}
    frozen = json.loads((ROOT / "experiments/configs/cohort.json").read_text())
    frozen = {r["trajectory_id"]: r for r in frozen["trajectories"]}
    items = [
        Item(
            trajectory_id=t.trajectory_id,
            domain=t.domain,
            group=frozen[t.trajectory_id]["group"],
            gold=gold[t.trajectory_id].number,
            category=gold[t.trajectory_id].category,
            positions={s.number: t.position(s.number) for s in t.steps},
            candidates=len(t.candidates),
        )
        for t in sorted(trajectories, key=lambda t: t.trajectory_id)
    ]
    analysis = STUDY["analysis"]
    options = {
        "resamples": analysis["bootstrap_resamples"],
        "level": analysis["interval"],
        "seed": STUDY["seed"],
    }
    settings = Settings()
    arms, shifted, swaps, costs, chosen, ties = {}, {}, {}, {}, {}, {}

    for name, rows in learned_arms(trajectories, gold, frozen, None, settings).items():
        arms[name] = ranked(rows, "confidence")
        chosen[name] = [r["l2"] for r in rows]
    for size, spec in STUDY["models"].items():
        letter = "D" if "D" in spec["arms"] else "B"
        cache = caches[size, "full_trace"]
        name = f"{letter}.{size}"
        arms[name] = full_trace(calls[size, "full_trace", "base"], cache)
        costs[name] = cost(calls[size, "full_trace", "base"], cache)
        shifted[name] = {v: full_trace(calls[size, "full_trace", v], cache) for v in SHARED}
        if letter == "D":
            continue
        cache, odds = caches[size, "local_step"], {}
        for variant in VARIANTS:
            odds[variant], failures = window_odds(calls[size, "local_step", variant], cache)
            if failures:
                raise SystemExit(f"{size} {variant}: failed windows need a failure policy")
        costs[f"C.{size}"] = cost(calls[size, "local_step", "base"], cache)
        picks = {v: rank_local(o) for v, o in odds.items()}
        ties[f"C1.{size}"] = sum(r["tied"] for r in picks["base"])
        arms[f"C1.{size}"] = ranked(picks["base"])
        shifted[f"C1.{size}"] = {v: ranked(picks[v]) for v in SHARED}
        swaps[f"C1.{size}"] = ranked(picks["swap_labels"])
        averaged = average_orders(odds["base"], odds["swap_labels"])
        arms[f"C1.{size}.label_averaged"] = ranked(rank_local(averaged))
        learned = learned_arms(trajectories, gold, frozen, odds["base"], settings)
        for name, rows in learned.items():
            label = name.replace("C2", f"C2.{size}")
            arms[label] = ranked(rows, "probability")
            chosen[label] = [r["l2"] for r in rows]
        arms[f"C3.{size}"] = ranked(learned["C2"], "confidence")
        arms[f"C2.{size}.label_averaged"] = ranked(
            learned_arms(trajectories, gold, frozen, averaged, settings)["C2"], "probability"
        )
        others = {v: o for v, o in odds.items() if v != "base"}
        moved = perturbed_choices(trajectories, gold, frozen, odds["base"], others, settings)
        shifted[f"C2.{size}"] = {v: ranked(moved[v]) for v in SHARED}
        swaps[f"C2.{size}"] = ranked(moved["swap_labels"])
    candidates = {t.trajectory_id: t.candidates for t in trajectories}
    arms["first_step"] = fixed_position(items, candidates, 0)
    arms["last_step"] = fixed_position(items, candidates, -1)

    margin = analysis["margin"]
    bins = analysis["ece_bins"]
    primary = tuple(STUDY["primary_comparison"])
    pairs = [primary, *map(tuple, STUDY["secondary_comparisons"])]
    # Post-freeze descriptive checks: does the primary arm beat what needs no judge?
    pairs += [("C2.9B", "A"), ("C2.9B", "A.position_only"), ("D.27B", "A.position_only")]
    domains = sorted({i.domain for i in items})
    main_arms = list(MAIN_ARMS)

    def by_length(name):
        """Mean share of shared perturbations that changed or lost the answer."""
        table = {}
        for label in ("up to 25", "26 to 44", "45+"):
            rows = [
                i
                for i in items
                if length_bin(i) == label and arms[name][i.trajectory_id].status == "ok"
            ]
            values = [
                np.mean(
                    [
                        shifted[name][v][i.trajectory_id].number
                        != arms[name][i.trajectory_id].number
                        for v in SHARED
                    ]
                )
                for i in rows
            ]
            table[label] = interval(rows, values, **options)
        return table

    results = {
        "traces": len(items),
        "groups": len({i.group for i in items}),
        "domains": {d: sum(i.domain == d for i in items) for d in domains},
        "accuracy": {n: accuracy(items, v, **options) for n, v in arms.items()},
        "chance": chance(items, **options),
        "comparisons": {
            f"{a} - {b}": compare(items, arms[a], arms[b], margin, **options) for a, b in pairs
        },
        "primary_by_domain": {
            d: compare(
                [i for i in items if i.domain == d],
                arms[primary[0]],
                arms[primary[1]],
                margin,
                **options,
            )
            for d in domains
        },
        "calibration": {
            n: calibration(items, arms[n], bins, **options)
            for n in arms
            if n[:2] in ("B.", "C2", "C3", "D.") or n == "A"
        },
        "confidence_comparisons": {
            f"{a} - {b}": compare_brier(items, arms[a], arms[b], **options)
            for a, b in STUDY["confidence_comparisons"]
        },
        "stability": {
            n: {v: stability(items, arms[n], w, **options) for v, w in rows.items()}
            for n, rows in shifted.items()
        },
        "label_swap": {n: stability(items, arms[n], w, **options) for n, w in swaps.items()},
        "stability_by_length": {n: by_length(n) for n in shifted},
        "position_bias": {n: position_bias(items, arms[n], **options) for n in main_arms},
        "breakdowns": {
            label: {n: breakdown(items, arms[n], key) for n in main_arms}
            for label, key in {
                "domain": lambda i: i.domain,
                "length": length_bin,
                "distance_to_end": distance_bin,
                "category": lambda i: i.category,
            }.items()
        },
        "cost": costs,
        "tied_choices": ties,
        "l2_chosen": {
            n: {str(x): v.count(x) for x in sorted(set(v))} for n, v in chosen.items()
        },
    }
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "predictions.jsonl").open("w") as handle:
        for name, verdicts in arms.items():
            for i in items:
                v = verdicts[i.trajectory_id]
                row = {"arm": name, "domain": i.domain, "trajectory_id": i.trajectory_id}
                row |= {"fold": frozen[i.trajectory_id]["fold"], "status": v.status}
                row |= {"number": v.number, "confidence": v.confidence}
                handle.write(json.dumps(row) + "\n")
    size = STUDY["inference"]["category_judge"]
    identity = next(iter(caches[size, "full_trace"].results.values()))["identity"]
    passes = load_passes(args, trajectories, identity)
    if passes:
        labels = {
            (r["trajectory_id"], r["target"]): r["result"]["name"] if r["ok"] else None
            for r in passes["category"]
        }
        chosen_by = {n: {k: v.number for k, v in arms[n].items()} for n in main_arms}
        chosen_by = {"gold step": {i.trajectory_id: i.gold for i in items}} | chosen_by
        truth = [i.category for i in items]
        common = max(sorted(set(truth)), key=truth.count)
        results["categories"] = {
            n: categories(items, picks, labels, COARSE, **options)
            for n, picks in chosen_by.items()
        }
        results["category_majority"] = {
            "name": common,
            "category": interval(items, [t == common for t in truth], **options),
            "macro_f1": macro_f1(truth, [common] * len(truth)),
        }
        stated = {
            r["trajectory_id"]: Verdict("ok", r["target"], r["result"].get("confidence"))
            for r in passes["verbal_confidence"]
        }
        results["calibration"]["C2.9B.stated"] = calibration(items, stated, bins, **options)
        for other in ("C2.9B", "C3.9B"):
            results["confidence_comparisons"][f"{other} - C2.9B.stated"] = compare_brier(
                items, arms[other], stated, **options
            )
        results["pass_failures"] = {
            k: sum(not r["ok"] for r in rows) for k, rows in passes.items()
        }
    (args.out / "results.json").write_text(json.dumps(results, indent=1) + "\n")
    print(f"Scored {len(arms)} arms and diagnostics on {len(items)} traces: {args.out}")


if __name__ == "__main__":
    main()
