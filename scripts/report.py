"""Build docs/RESULTS.md tables and figures from the aggregate results file. Runs no scoring."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
COLOR = {"4B": "#257de0", "9B": "#f47230", "27B": "#00b894", None: "#8a8a8a"}
ARMS = {
    "D.27B": "D: 27B full trace",
    "B.9B": "B: 9B full trace",
    "B.4B": "B: 4B full trace",
    "C1.9B": "C1: 9B window",
    "C1.4B": "C1: 4B window",
    "C2.9B": "C2: 9B window + features",
    "C2.4B": "C2: 4B window + features",
    "A": "A: features only",
    "A.position_only": "Position only",
    "last_step": "Always the last step",
    "first_step": "Always the first step",
}
DIAGNOSTICS = [
    "C1.4B.label_averaged",
    "C1.9B.label_averaged",
    "C2.4B.label_averaged",
    "C2.9B.label_averaged",
    "C2.4B.with_entropy",
    "C2.9B.with_entropy",
    "C2.4B.without_position_prior",
    "C2.9B.without_position_prior",
    "A.without_position_prior",
]
COST = {"B.4B": "B.4B", "B.9B": "B.9B", "D.27B": "D.27B", "C2.4B": "C.4B", "C2.9B": "C.9B"}


def size(arm):
    return next((s for s in ("27B", "9B", "4B") if s in arm), None)


def pct(cell, signed=False):
    if cell["estimate"] is None:
        return "n/a"
    form = "{:+.1f}" if signed else "{:.1f}"
    values = [form.format(100 * cell[k]) for k in ("estimate", "low", "high")]
    return f"{values[0]} [{values[1]}, {values[2]}]"


def table(head, rows):
    lines = ["| " + " | ".join(head) + " |"]
    lines.append("| --- |" + " ---: |" * (len(head) - 1))
    return "\n".join(lines + ["| " + " | ".join(map(str, r)) + " |" for r in rows])


def tables(r):
    acc = r["accuracy"]
    parts = {}
    parts["accuracy"] = table(
        ["Arm", "All 73", "Completed traces", "Within one step", "Answered"],
        [
            [
                label,
                pct(acc[a]["all"]),
                pct(acc[a]["completed"]),
                pct(acc[a]["all_within_one"]),
                f"{r['traces'] - acc[a]['resource_failures'] - acc[a]['invalid_replies']}/73",
            ]
            for a, label in ARMS.items()
        ]
        + [["Random step (expected)", pct(r["chance"]), "", "", ""]],
    )
    parts["comparisons"] = table(
        ["Comparison", "Matched traces", "Difference", "All 73, difference"],
        [
            [k, v["matched"]["n"], pct(v["matched"], True), pct(v["all"], True)]
            for k, v in r["comparisons"].items()
        ],
    )
    parts["domains"] = table(
        ["Domain", "Traces", "C2.9B", "D.27B", "Difference"],
        [
            [
                d,
                v["all"]["n"],
                f"{100 * v['all']['first']:.1f}",
                f"{100 * v['all']['second']:.1f}",
                pct(v["all"], True),
            ]
            for d, v in r["primary_by_domain"].items()
        ],
    )
    parts["diagnostics"] = table(
        ["Diagnostic", "All 73"], [[d, pct(acc[d]["all"])] for d in DIAGNOSTICS]
    )
    parts["stability"] = table(
        ["Arm", "Reruns", "Format", "Reword", "Reword, changed or lost"],
        [
            [
                a,
                f"{100 * max(v[x]['changed']['estimate'] for x in ('rerun_1', 'rerun_2')):.1f}",
                pct(v["format"]["changed"]),
                pct(v["reword"]["changed"]),
                pct(v["reword"]["changed_or_lost"]),
            ]
            for a, v in r["stability"].items()
        ],
    )
    parts["label_swap"] = table(
        ["Arm", "Steps changed by swapping labels"],
        [[a, pct(v["changed"])] for a, v in r["label_swap"].items()],
    )
    parts["calibration"] = table(
        ["Arm", "Traces", "Mean confidence", "Accuracy", "Brier", "ECE"],
        [
            [
                a,
                c["coverage"],
                f"{100 * c['mean_confidence']:.1f}",
                f"{100 * c['accuracy']:.1f}",
                f"{c['brier']['estimate']:.3f}",
                f"{c['ece']:.3f}",
            ]
            for a in (
                "B.4B",
                "B.9B",
                "D.27B",
                "C2.4B",
                "C3.4B",
                "C2.9B",
                "C3.9B",
                "C2.9B.stated",
            )
            for c in [r["calibration"][a]]
        ],
    )
    common = r["category_majority"]
    parts["categories"] = table(
        [
            "Step named by",
            "Macro-F1",
            "Right category",
            "Right step and category",
            "Broad label",
        ],
        [
            [
                n,
                f"{c['macro_f1']:.3f}",
                pct(c["category"]),
                pct(c["joint"]) if n != "gold step" else "",
                pct(c["broad"]),
            ]
            for n, c in r["categories"].items()
        ]
        + [
            [
                f"Always {common['name']}",
                f"{common['macro_f1']:.3f}",
                pct(common["category"]),
                "",
                "",
            ]
        ],
    )
    parts["cost"] = table(
        ["Judge", "Traces", "Calls", "Median s/trace", "p90 s/trace", "Peak GB"],
        [
            [
                n,
                c["traces"],
                f"{c['calls']:,}",
                f"{c['median_seconds']:.1f}",
                f"{c['p90_seconds']:.1f}",
                f"{c['peak_memory_gb']:.1f}",
            ]
            for n, c in r["cost"].items()
        ],
    )
    for name in ("length", "distance_to_end"):
        data = r["breakdowns"][name]
        order = sorted(data["A"], key=lambda k: int(k.split()[-1].strip("+")))
        parts[name] = table(
            ["Arm", *order],
            [[a, *(f"{v[k]['correct']}/{v[k]['n']}" for k in order)] for a, v in data.items()],
        )
    return parts


def frame(width, height, title, subtitle):
    figure, axis = plt.subplots(figsize=(width, height), dpi=160)
    axis.spines[:].set_visible(False)
    axis.tick_params(length=0, colors=MUTED, labelsize=9)
    axis.set_axisbelow(True)
    figure.text(0.02, 0.965, title, fontsize=12, color=INK, weight="bold", va="top")
    figure.text(0.02, 0.965 - 0.32 / height, subtitle, fontsize=9, color=MUTED, va="top")
    return figure, axis


def save(figure, path, height):
    figure.tight_layout(rect=(0, 0, 1, 1 - 0.62 / height))
    figure.savefig(path, facecolor="white")
    plt.close(figure)


def legend(axis, sizes, **options):
    marks = [
        axis.plot([], [], "o", color=COLOR[s], markersize=7, label=s or "No model")[0]
        for s in sizes
    ]
    axis.legend(handles=marks, frameon=False, fontsize=9, labelcolor=MUTED, **options)


def accuracy_figure(r, path):
    figure, axis = frame(
        7.6,
        4.9,
        "The 27B judge leads, and small judges sit near simple baselines",
        "Exact critical step, % of all 73 traces, with 95% task-group bootstrap intervals",
    )
    for y, arm in enumerate(reversed(ARMS)):
        c = r["accuracy"][arm]["all"]
        color = COLOR[size(arm)]
        axis.plot([100 * c["low"], 100 * c["high"]], [y, y], color=color, lw=2)
        axis.plot(100 * c["estimate"], y, "o", color=color, ms=9, mec="white", mew=1.5)
    chance = 100 * r["chance"]["estimate"]
    axis.axvline(chance, color=MUTED, lw=1.5, ls=(0, (4, 3)), zorder=0)
    axis.text(chance + 0.6, len(ARMS) - 0.45, f"Random {chance:.0f}%", fontsize=8, color=MUTED)
    axis.set_yticks(range(len(ARMS)), list(reversed(ARMS.values())), color=INK)
    axis.set_ylim(-0.6, len(ARMS) + 0.1)
    axis.set_xlim(-1, 45)
    axis.grid(axis="x", color=GRID, lw=0.8)
    legend(axis, ["4B", "9B", "27B", None], loc="lower right")
    save(figure, path, 4.9)


def latency_figure(r, path):
    figure, axis = frame(
        7.6,
        4.4,
        "Sliding windows are slower than the 27B at 9B, and less accurate",
        "Exact step (% of 73) against median warm seconds per completed trace",
    )
    for arm, source in COST.items():
        x = r["cost"][source]["median_seconds"]
        y = 100 * r["accuracy"][arm]["all"]["estimate"]
        axis.plot(x, y, "o", color=COLOR[size(arm)], ms=10, mec="white", mew=1.5)
        memory = r["cost"][source]["peak_memory_gb"]
        axis.annotate(
            f"{arm} ({memory:.0f} GB)",
            (x, y),
            xytext=(0, -18 if arm == "B.4B" else 9),
            textcoords="offset points",
            ha="center",
            fontsize=9,
            color=INK,
        )
    axis.set_xlim(0, 65)
    axis.set_ylim(0, 40)
    axis.set_xlabel("Median seconds per trace", color=MUTED, fontsize=9)
    axis.set_ylabel("Exact step (%)", color=MUTED, fontsize=9)
    axis.grid(color=GRID, lw=0.8)
    legend(axis, ["4B", "9B", "27B"], loc="upper left")
    save(figure, path, 4.4)


def flips_figure(r, path):
    figure, axis = frame(
        7.6,
        4.2,
        "Changed or lost answers by trace length",
        "Mean % of the four shared perturbations, with 95% intervals. Reruns never changed.",
    )
    labels = ["up to 25", "26 to 44", "45+"]
    for shift, arm in zip((-0.12, 0, 0.12), ("C2.4B", "C2.9B", "D.27B"), strict=True):
        for x, label in enumerate(labels):
            c = r["stability_by_length"][arm][label]
            color = COLOR[size(arm)]
            axis.plot([x + shift] * 2, [100 * c["low"], 100 * c["high"]], color=color, lw=2)
            axis.plot(
                x + shift, 100 * c["estimate"], "o", color=color, ms=9, mec="white", mew=1.5
            )
    axis.set_xticks(range(3), [f"{x} steps" for x in labels], color=INK)
    axis.set_xlim(-0.5, 2.5)
    axis.set_ylim(0, 40)
    axis.set_ylabel("Changed or lost (%)", color=MUTED, fontsize=9)
    axis.grid(axis="y", color=GRID, lw=0.8)
    marks = [
        axis.plot([], [], "o", color=COLOR[size(a)], ms=7, label=a)[0]
        for a in ("C2.4B", "C2.9B", "D.27B")
    ]
    axis.legend(handles=marks, frameon=False, fontsize=9, labelcolor=MUTED, loc="upper left")
    save(figure, path, 4.2)


def category_figure(r, path):
    data = r["breakdowns"]["category"]
    names = sorted(data["D.27B"], key=lambda n: data["D.27B"][n]["n"])
    figure, axis = frame(
        7.6,
        5.2,
        "Exact hits by failure category",
        "Traces located exactly out of those annotated. Counts are too small for intervals.",
    )
    for y, name in enumerate(names):
        for shift, arm in ((0.19, "D.27B"), (-0.19, "C2.9B")):
            c = data[arm][name]
            axis.barh(y + shift, c["correct"], height=0.32, color=COLOR[size(arm)])
            axis.text(
                c["correct"] + 0.1, y + shift, c["correct"], va="center", fontsize=8, color=INK
            )
    axis.set_yticks(
        range(len(names)), [f"{n} (n={data['D.27B'][n]['n']})" for n in names], color=INK
    )
    axis.set_xlim(0, 9)
    axis.grid(axis="x", color=GRID, lw=0.8)
    axis.set_xlabel("Exact hits", color=MUTED, fontsize=9)
    marks = [
        plt.Rectangle((0, 0), 1, 1, color=COLOR[size(a)], label=a) for a in ("D.27B", "C2.9B")
    ]
    axis.legend(handles=marks, frameon=False, fontsize=9, labelcolor=MUTED, loc="lower right")
    save(figure, path, 5.2)


def reliability_figure(r, path):
    figure, axis = frame(
        6.4,
        5.4,
        "Full-trace judges are confident and usually wrong",
        "Mean confidence against exact accuracy in five fixed bins, with trace counts",
    )
    axis.plot([0, 100], [0, 100], color=MUTED, lw=1.5, ls=(0, (4, 3)))
    axis.text(60, 64, "Perfect calibration", rotation=41, fontsize=8, color=MUTED)
    for arm, name in (("C3.9B", "C3.9B, calibrated"), ("D.27B", "D.27B, stated")):
        for b in r["calibration"][arm]["bins"]:
            if b["n"]:
                x, y = 100 * b["confidence"], 100 * b["accuracy"]
                axis.plot(x, y, "o", color=COLOR[size(arm)], ms=10, mec="white", mew=1.5)
                axis.annotate(
                    f"n={b['n']}",
                    (x, y),
                    xytext=(9, -4),
                    textcoords="offset points",
                    fontsize=8,
                    color=INK,
                )
        axis.plot([], [], "o", color=COLOR[size(arm)], ms=7, label=name)
    axis.set_xlim(0, 108)
    axis.set_ylim(-2, 103)
    axis.set_xlabel("Confidence (%)", color=MUTED, fontsize=9)
    axis.set_ylabel("Exact step (%)", color=MUTED, fontsize=9)
    axis.grid(color=GRID, lw=0.8)
    axis.legend(frameon=False, fontsize=9, labelcolor=MUTED, loc="upper left")
    save(figure, path, 5.4)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, help="results.json from evaluate.py")
    args = parser.parse_args()
    results = json.loads(args.results.read_text())
    figures = ROOT / "docs/figures"
    figures.mkdir(parents=True, exist_ok=True)
    accuracy_figure(results, figures / "accuracy.png")
    latency_figure(results, figures / "accuracy-latency.png")
    flips_figure(results, figures / "flips-length.png")
    category_figure(results, figures / "category.png")
    reliability_figure(results, figures / "reliability.png")
    page = ROOT / "docs/RESULTS.md"
    text = page.read_text()
    for name, body in tables(results).items():
        start, end = f"<!-- {name} -->\n", f"\n<!-- /{name} -->"
        head, rest = text.split(start)
        text = head + start + body + end + rest.split(end, 1)[1]
    page.write_text(text)
    print("Updated docs/RESULTS.md and five figures")


if __name__ == "__main__":
    main()
