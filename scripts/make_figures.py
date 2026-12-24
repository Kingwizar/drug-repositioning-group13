"""Draw every figure of the project from the CSV files in results/.

Usage: python scripts/make_figures.py
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import FuncFormatter, PercentFormatter  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
RESULTS, FIGURES = ROOT / "results", ROOT / "figures"

INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#b4b4b4"

METHOD_NAMES = {
    "neighbour_attention": "Neighbour attention (ours)",
    "two_tower": "Two-tower network (ours)",
    "ridge": "Kernel ridge",
    "knn": "Nearest neighbours",
    "svd": "Matrix factorisation",
    "popularity": "Popularity",
}
OURS = {"neighbour_attention", "two_tower"}
SETTING_NAMES = {"known_drugs": "Known drugs: complete the list", "new_drugs": "New drugs: never seen in training"}

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Inter", "Segoe UI", "Arial", "DejaVu Sans"],
    "font.size": 11, "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": INK,
    "axes.edgecolor": AXIS, "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "axes.grid": True, "axes.grid.axis": "x", "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "ytick.major.size": 0, "xtick.major.size": 0, "axes.titlesize": 12, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "axes.titlepad": 12, "savefig.dpi": 200, "savefig.bbox": "tight",
    "savefig.pad_inches": 0.2, "legend.frameon": False,
})


def save(fig: plt.Figure, name: str) -> None:
    fig.savefig(FIGURES / f"{name}.png")
    plt.close(fig)
    print(f"figures/{name}.png")


def bars(ax, names, values, colors, errors=None, fmt="{:.2f}") -> None:
    """Horizontal bars, first name on top, value written after the bar (and its error)."""
    y = np.arange(len(names))[::-1]
    values = np.asarray(values)
    ax.barh(y, values, height=0.56, color=colors)
    if errors is not None:
        ax.errorbar(values, y, xerr=errors, fmt="none", ecolor=INK, elinewidth=1, capsize=2.5)
    reach = values + (0 if errors is None else np.asarray(errors))
    for yi, value, end in zip(y, values, reach):
        ax.annotate(fmt.format(value), (end, yi), xytext=(6, 0), textcoords="offset points", va="center", color=INK)
    ax.set_yticks(y, names)
    ax.set_xlim(0, reach.max() * 1.16)


def composition() -> None:
    from drugrepo.ctd import load_evidence
    from drugrepo.data import load_tables

    drugs, diseases, labels = load_tables()
    therapeutic, marker, _, _ = load_evidence(drugs, diseases)
    known = labels > 0
    treats, only_marker = known & therapeutic, known & marker & ~therapeutic
    top = np.argsort(-known.sum(0))[:15]
    y = np.arange(len(top))[::-1]
    fig, ax = plt.subplots(figsize=(8.6, 5.6))
    a, b = treats.sum(0)[top], only_marker.sum(0)[top]
    ax.barh(y, a, height=0.6, color=BLUE, label="Treats it")
    ax.barh(y, b, left=a, height=0.6, color=ORANGE, label="Causes it or is otherwise involved", edgecolor="white", linewidth=1.2)
    names = diseases["DiseaseName"].to_numpy()[top]
    ax.set_yticks(y, [n.replace("Chemical and Drug Induced Liver Injury", "Drug-induced liver injury") for n in names])
    ax.set_xlabel("Drugs linked to the disease in the dataset")
    ax.legend(loc="lower right")
    save(fig, "dataset_composition")


def benchmark() -> None:
    table = pd.read_csv(RESULTS / "benchmark.csv")
    table = table[table["views"].isin(["all", "none"])]
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.9))
    for ax, setting in zip(axes, SETTING_NAMES):
        part = table[table["setting"] == setting].groupby("method")[["auprc", "base_rate"]].agg(["mean", "std"])
        part = part.sort_values(("auprc", "mean"), ascending=False)
        bars(
            ax, [METHOD_NAMES[m] for m in part.index], part["auprc", "mean"],
            [BLUE if m in OURS else GRAY for m in part.index], part["auprc", "std"], "{:.3f}",
        )
        ax.set_title(SETTING_NAMES[setting])
        ax.set_xlabel(f"AUPRC, mean and SD over 5 folds (random = {part['base_rate', 'mean'].iloc[0]:.3f})")
    fig.tight_layout(w_pad=3)
    save(fig, "benchmark")


def protocol() -> None:
    table = pd.read_csv(RESULTS / "protocol.csv")
    table = table[table["setting"] == "known_drugs"]
    mean = table.groupby(["method", "negatives"])[["auroc", "auprc"]].mean()
    choices = ["easy, 1:1", "random, 1:1", "all unlisted pairs"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.3), sharey=True)
    for ax, metric in zip(axes, ["auroc", "auprc"]):
        y = np.arange(len(choices))[::-1]
        for offset, method, color in [(0.19, "neighbour_attention", BLUE), (-0.19, "popularity", GRAY)]:
            values = mean.loc[method].loc[choices, metric]
            ax.barh(y + offset, values, height=0.34, color=color, label=METHOD_NAMES[method])
            for yi, v in zip(y + offset, values):
                ax.annotate(f"{v:.2f}", (v, yi), xytext=(5, 0), textcoords="offset points", va="center")
        ax.set_yticks(y, ["Easy negatives, 1:1", "Random negatives, 1:1", "All unlisted pairs"])
        ax.set_xlim(0, 1.12)
        ax.set_xticks(np.arange(0, 1.01, 0.25))
        ax.set_title(metric.upper())
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="lower center", ncols=2, bbox_to_anchor=(0.55, -0.06))
    fig.tight_layout(w_pad=2)
    save(fig, "protocol")


VIEW_NAMES = {
    "structure": "Chemical structure", "targets": "Protein targets", "categories": "Drug categories",
    "mechanism": "Mechanism text", "pharmacology": "Pharmacology text", "description": "Description text",
}
PRECLINICAL = ("structure", "targets")


def ablation() -> None:
    """Left: each source alone. Right: what is lost when a source is removed."""
    folds = pd.read_csv(RESULTS / "ablation.csv").pivot(index="fold", columns="views", values="auprc")
    benchmark = pd.read_csv(RESULTS / "benchmark.csv").query("setting == 'new_drugs'")
    full = benchmark[benchmark.method.eq("neighbour_attention") & benchmark.views.eq("all")].set_index("fold")["auprc"]
    popularity = benchmark.query("method == 'popularity'")["auprc"].mean()

    alone = folds[[c for c in folds if c.startswith("only")]].agg(["mean", "std"]).T.sort_values("mean", ascending=False)
    # Paired per fold: the same five splits, with and without the source.
    dropped = folds[[c for c in folds if c.startswith("without")]].sub(full, axis=0)
    dropped = dropped.agg(["mean", "std"]).T.sort_values("mean")

    fig, axes = plt.subplots(1, 2, figsize=(13.4, 4.1), width_ratios=[1, 1])
    views = [v.removeprefix("only ") for v in alone.index]
    colour = lambda names: [GRAY if v in PRECLINICAL else BLUE for v in names]
    bars(axes[0], [VIEW_NAMES[v] for v in views], alone["mean"], colour(views), alone["std"], "{:.3f}")
    axes[0].set_title("Each source on its own", pad=24)
    axes[0].set_xlabel("AUPRC on new drugs, network given a single source")
    axes[0].set_xlim(0, full.mean() * 1.22)
    for value, label in [(full.mean(), "All six"), (popularity, "Popularity")]:
        axes[0].axvline(value, color=MUTED, linewidth=1.5, linestyle=(0, (6, 4)))
        axes[0].annotate(f"{label}: {value:.3f}", (value, 1), xycoords=("data", "axes fraction"), xytext=(0, 4),
                         textcoords="offset points", ha="center", color=MUTED)

    ax = axes[1]
    views = [v.removeprefix("without ") for v in dropped.index]
    y = np.arange(len(views))[::-1]
    mean, sd = dropped["mean"].to_numpy(), dropped["std"].to_numpy()
    ax.barh(y, mean, height=0.56, color=colour(views))
    ax.errorbar(mean, y, xerr=sd, fmt="none", ecolor=INK, elinewidth=1, capsize=2.5)
    for yi, value, error in zip(y, mean, sd):
        side = -1 if value < 0 else 1
        ax.annotate(f"{value:+.3f}", (value + side * error, yi), xytext=(side * 7, 0), textcoords="offset points",
                    va="center", ha="right" if value < 0 else "left", color=INK)
    ax.set_yticks(y, [VIEW_NAMES[v] for v in views])
    ax.axvline(0, color=AXIS, linewidth=1.2)
    reach = np.abs(mean) + sd
    ax.set_xlim(-reach.max() * 1.75, reach.max() * 1.35)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:+.02f}".replace("+0.00", "0")))
    ax.set_title("What is lost when one source is removed", pad=24)
    ax.set_xlabel("Change in AUPRC against all six, same five folds")
    for x, text, ha in [(0.03, "removing it hurts", "left"), (0.97, "removing it helps", "right")]:
        ax.annotate(text, (x, 1.0), xycoords="axes fraction", xytext=(0, 6), textcoords="offset points",
                    va="bottom", ha=ha, color=MUTED, style="italic")

    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (GRAY, BLUE)]
    fig.legend(handles, ["Known before any clinical use", "Written about the approved drug"],
               loc="lower center", bbox_to_anchor=(0.5, -0.06), ncols=2)
    fig.tight_layout(w_pad=5)
    save(fig, "ablation")


def evidence() -> None:
    table = pd.read_csv(RESULTS / "evidence.csv").query("method == 'network'")
    table = table.groupby(["setting", "trained_on"]).mean(numeric_only=True)
    trained = ["all links", "treatments only"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 2.5), width_ratios=[1, 1.25])
    part = table.loc["new_drugs"].loc[trained]
    names = ["Trained on all links", "Trained on treatments only"]
    bars(axes[0], names, part["treatment_vs_marker_auroc"], [GRAY, BLUE])
    axes[0].set_xlim(0, 1)
    axes[0].axvline(0.5, color=MUTED, linewidth=1.5, linestyle=(0, (6, 4)))
    axes[0].annotate("Coin flip: 0.50", (0.5, 1), xycoords=("data", "axes fraction"), xytext=(0, 4),
                     textcoords="offset points", ha="center", color=MUTED)
    axes[0].set_xlabel("AUROC, treatments ranked above side effects")
    y = [1, 0]
    a, b = part["top10_treatment"], part["top10_marker_only"]
    axes[1].barh(y, a, height=0.5, color=BLUE, label="Treatment")
    axes[1].barh(y, b, left=a, height=0.5, color=ORANGE, label="Side effect or marker", edgecolor="white", linewidth=1.2)
    for yi, va, vb in zip(y, a, b):
        axes[1].annotate(f"{va:.0%}", (va / 2, yi), ha="center", va="center", color="white", weight="bold")
        axes[1].annotate(f"{vb:.0%}", (va + vb / 2, yi), ha="center", va="center", color="white", weight="bold")
    axes[1].set_yticks(y, names)
    axes[1].set_xlim(0, 0.6)
    axes[1].xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    axes[1].set_xlabel("Share of each drug's top 10 that is a known link")
    axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, 1.24), ncols=2)
    fig.tight_layout(w_pad=3)
    save(fig, "evidence")


def new_links() -> None:
    table = pd.read_csv(RESULTS / "new_links.csv").set_index(["method", "trained_on"])
    names = {
        ("network", "treatments only"): "Network, on treatments",
        ("network", "all links"): "Network, on all links",
        ("popularity", "treatments only"): "Popularity, on treatments",
        ("ridge", "treatments only"): "Kernel ridge, on treatments",
        ("svd", "all links"): "Matrix factorisation",
    }
    part = table.loc[list(names)].sort_values("confirmed_in_top_1000", ascending=False)
    chance = part["base_rate"].iloc[0] * 1000
    fig, ax = plt.subplots(figsize=(7.6, 3.2))
    bars(ax, [names[m] for m in part.index], part["confirmed_in_top_1000"],
         [BLUE if m[0] == "network" else GRAY for m in part.index], fmt="{:.0f}")
    ax.set_xlabel(f"Confirmed treatments among the 1,000 best-ranked unlisted pairs (by chance: {chance:.1f})")
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}"))
    save(fig, "new_links")


DISEASE_NAMES = {
    "name and description + group": "Name and description\n+ MeSH group (803 dims)",
    "only group": "MeSH group only\n(35 dims)",
    "only name and description": "Name and description\nonly (768 dims)",
    "learned embedding only": "Nothing: learned\nembedding only",
}


def disease_side() -> None:
    """The drug side is ablated six ways; this is the disease side, taken away entirely.

    Left: AUPRC for each disease input. Right: the paired change against the full input, on the
    same five folds, with the cost of removing the drug text for scale.
    """
    folds = pd.read_csv(RESULTS / "disease_side.csv").pivot(index="fold", columns="disease_features", values="auprc")
    full = folds["name and description + group"]
    leakage = pd.read_csv(RESULTS / "leakage.csv").pivot(index="fold", columns="condition", values="auprc")
    text_cost = (leakage["preclinical only"] - leakage["all six"]).mean()

    order = list(DISEASE_NAMES)
    mean, sd = folds[order].mean(), folds[order].std()
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 3.6), width_ratios=[1, 1])

    bars(axes[0], [DISEASE_NAMES[v] for v in order], mean, [BLUE, GRAY, GRAY, ORANGE], sd, "{:.3f}")
    axes[0].set_title("What the disease side is given", pad=24)
    axes[0].set_xlabel("AUPRC on new drugs, all six drug sources, 5 folds")

    ax = axes[1]
    change = folds[order[1:]].sub(full, axis=0)
    names = [DISEASE_NAMES[v].replace("\n", " ") for v in order[1:]] + ["For scale: all drug text\nand categories removed"]
    values = list(change.mean()) + [text_cost]
    y = np.arange(len(values))[::-1]
    ax.barh(y, values, height=0.56, color=[GRAY, GRAY, ORANGE, BLUE])
    for yi, value in zip(y, values):
        side = -1 if value < 0 else 1
        ax.annotate(f"{value:+.3f}".replace("+0.000", "0.000"), (value, yi), xytext=(side * 7, 0),
                    textcoords="offset points", va="center", ha="right" if value < 0 else "left", color=INK)
    ax.set_yticks(y, [n.replace("\n", " ") if len(n) < 34 else n for n in names])
    ax.axvline(0, color=AXIS, linewidth=1.2)
    ax.set_xlim(min(values) * 1.35, abs(min(values)) * 0.45)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:+.02f}".replace("+0.00", "0")))
    ax.set_title("What it costs to take it away", pad=24)
    ax.set_xlabel("Change in AUPRC against the full input, same five folds")

    fig.tight_layout(w_pad=4)
    save(fig, "disease_side")


def leakage() -> None:
    """How much of the signal is knowledge recorded after the drug's use was known?

    Left: how often a known link is simply written in the drug's own text. Middle: what
    the model keeps as that knowledge is taken away. Right: which kind of category carries it.
    """
    folds = pd.read_csv(RESULTS / "leakage.csv").pivot(index="fold", columns="condition", values="auprc")
    stats = pd.read_csv(RESULTS / "leakage_mentions.csv").set_index("quantity")["value"]
    named = float(stats["share of known pairs named in the text"])
    chance = float(stats["share expected if mentions were unrelated to links"])

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.2), width_ratios=[1, 1.15, 1])

    ax = axes[0]
    bars(ax, ["Named in the drug's\nown text", "Expected if the text\nsaid nothing useful"],
         [named, chance], [ORANGE, GRAY], fmt="{:.1%}")
    ax.set_title("Known links the data already spells out", pad=24)
    ax.set_xlabel("Share of the 42,200 known (drug, disease) links")
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.annotate(f"{named / chance:.0f}x chance", (named, 1), xycoords=("data", "axes fraction"),
                xytext=(-6, 6), textcoords="offset points", ha="right", color=MUTED, style="italic")

    ax = axes[1]
    steps = ["all six", "disease names masked", "no clinical knowledge", "preclinical only"]
    labels = ["All six sources", "Disease names masked\nout of the text",
              "...and no clinical\ncategories either", "Structure and targets\nonly (reference)"]
    mean, sd = folds[steps].mean(), folds[steps].std()
    bars(ax, labels, mean, [BLUE, ORANGE, ORANGE, GRAY], sd, "{:.3f}")
    ax.set_title("What survives when that knowledge is removed", pad=24)
    ax.set_xlabel("AUPRC on drugs never seen in training, 5 folds")
    # Room on the right for the note, so it cannot sit on top of the last bar's label.
    ax.set_xlim(0, (mean + sd).max() * 1.55)
    kept = (mean[steps[2]] - mean[steps[3]]) / (mean[steps[0]] - mean[steps[3]])
    ax.annotate(f"naming diseases and labelling\nindications explain only {1 - kept:.0%}\nof the margin over\nstructure and targets",
                (0.985, 0.08), xycoords="axes fraction", ha="right", va="bottom", color=MUTED, style="italic")

    ax = axes[2]
    kinds = ["only categories", "only categories: clinical", "only categories: mechanism",
             "only categories: chemical"]
    labels = ["Every category", "Clinical\n(\"Antidiabetic Agents\")", "Mechanism\n(\"CYP2C9 Inhibitors\")",
              "Chemical class\n(\"Benzodiazepines\")"]
    bars(ax, labels, folds[kinds].mean(), [BLUE, ORANGE, GRAY, GRAY], folds[kinds].std(), "{:.3f}")
    ax.set_title("Drug categories, split by what they state", pad=24)
    ax.set_xlabel("AUPRC on new drugs, network given categories only")

    fig.tight_layout(w_pad=4)
    save(fig, "leakage")


if __name__ == "__main__":
    FIGURES.mkdir(exist_ok=True)
    for draw in [composition, benchmark, protocol, ablation, evidence, new_links, leakage, disease_side]:
        draw()
