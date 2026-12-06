"""Project figures, saved as PNG files in results/.

Conventions, following the course's visualization rules:
- bars always start from zero, and panels that can be compared share the same axes;
- no borders, backgrounds or grids: color is used only to tell the data apart;
- ER+ blue, ER- rust, ER missing grey, in all figures;
- each network has its own color (mRNA, CNA, fused SNF), never the same as the ER colors:
  a color has a single meaning;
- one marker shape only: color already carries the information;
- direct labels instead of distant legends.
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter

NAMES = {"mrna": "mRNA", "cna": "CNA", "snf": "Fused network (SNF)"}
NETWORK_ORDER = ["mrna", "snf", "cna"]  # fixed order for bar and dumbbell panels (values are descending in this order)
INK = "#22313a"
SECONDARY_TEXT = "#5b6b73"  # help labels, for the reference lines
BLUE, RUST, GREY = "#6cb4e4", "#8a3a1c", "#7a868b"  # ER+, ER-, ER missing and references
NETWORK_COLOR = {"mrna": "#2f8f6f", "cna": "#4b2e83", "snf": "#c79a1f"}  # green, dark violet, ochre: never blue/rust (ER colors)
# network -> (color, symbol) for the lines: one symbol only, the color already carries the information
NETWORK_STYLE = {"mrna": (NETWORK_COLOR["mrna"], "o"), "cna": (NETWORK_COLOR["cna"], "o"), "snf": (NETWORK_COLOR["snf"], "o")}
# ER class -> (legend name, color, symbol)
ER_STYLE = {
    "Positive": ("ER+", BLUE, "o"),
    "Negative": ("ER−", RUST, "o"),
    "Missing": ("ER missing", GREY, "o"),
}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.labelcolor": INK,
    "text.color": INK,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.grid": False,
    "legend.frameon": False,
    "legend.fontsize": 10,
})


def save(figure, filepath):
    figure.savefig(filepath, facecolor="white", dpi=170, bbox_inches="tight")
    plt.close(figure)


def percent(value):
    """0.863 -> '86.3%' (English decimal point)."""
    return f"{value:.1%}"


def title(ax, text_, gap=8):
    """Title that states the message, left-aligned above the panel."""
    ax.set_title(text_, loc="left", pad=gap)


def vertical_line(ax, x, text_):
    """Vertical reference line, with its name written above the panel."""
    ax.axvline(x, color=GREY, linestyle="--", linewidth=1.2)
    ax.text(x, 1.01, text_, transform=ax.get_xaxis_transform(), ha="center", va="bottom",
            fontsize=9, color=SECONDARY_TEXT)


def network_line(ax, x, y, name):
    """Line of a network, with its name written at the end instead of in the legend."""
    color, symbol = NETWORK_STYLE[name]
    ax.plot(x, y, color=color, marker=symbol, linewidth=1.8)
    ax.annotate(NAMES[name], (x[-1], y[-1]), xytext=(7, 0), textcoords="offset points",
                va="center", fontsize=10)


# ------------------------------------------------ 01 - PCA and t-SNE

def figure_maps(filepath, data, projection_maps):
    figure, axes_list = plt.subplots(3, 2, figsize=(10, 10.6), layout="constrained")
    status = data["ER_IHC"].fillna("Missing")
    for row, name in enumerate(projection_maps):
        for column, method in enumerate(["pca", "tsne"]):
            ax = axes_list[row, column]
            for er_class, (label, color, symbol) in ER_STYLE.items():
                points = projection_maps[name][method][status == er_class]
                ax.scatter(points[:, 0], points[:, 1], color=color, marker=symbol,
                           s=12, alpha=0.61, label=label)
            method_title = "PCA" if method == "pca" else "t-SNE"
            title(ax, f"{NAMES[name]}  ·  {method_title}")
            ax.locator_params(axis="x", nbins=6)  # fewer x-axis labels, so they do not overlap
            if method == "pca":
                var1, var2 = projection_maps[name]["variance"]
                ax.set(xlabel=f"PC1 ({var1:.1%})", ylabel=f"PC2 ({var2:.1%})")
            else:
                # t-SNE coordinates have no unit of measure: no numbers on the axes
                ax.set(xticks=[], yticks=[], xlabel="t-SNE 1", ylabel="t-SNE 2")
    handles, labels = axes_list[0, 0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower center", ncol=3)
    number = f"{len(data):,}"
    figure.suptitle("ER− separate from ER+ in the mRNA and fused (SNF) networks, little in CNA\n"
                    f"{number} patients: PCA on the left, t-SNE on the right",
                    fontweight="bold", fontsize=14)
    save(figure, filepath)


# Colors of the groups: never the ER colors (blue/rust) nor the network colors (green/purple/ochre)
GROUP_COLORS = ["#e69f00", "#2f3e46", "#2a9fb8", "#d9822b", "#8c6d46", "#4d4d4d"]


def figure_maps_by_group(filepath, projection_maps, cluster):
    """Same maps as figure 01, but each point is colored by the group found by spectral clustering."""
    figure, axes_list = plt.subplots(3, 2, figsize=(10, 10.6), layout="constrained")
    for row, name in enumerate(projection_maps):
        groups = cluster[name]
        for column, method in enumerate(["pca", "tsne"]):
            ax = axes_list[row, column]
            for g in sorted(set(groups)):
                points = projection_maps[name][method][groups == g]
                ax.scatter(points[:, 0], points[:, 1], color=GROUP_COLORS[g - 1], s=12, alpha=0.61,
                           label=f"G{g}")
            method_title = "PCA" if method == "pca" else "t-SNE"
            title(ax, f"{NAMES[name]}  ·  {method_title}")
            ax.locator_params(axis="x", nbins=6)
            if method == "pca":
                var1, var2 = projection_maps[name]["variance"]
                ax.set(xlabel=f"PC1 ({var1:.1%})", ylabel=f"PC2 ({var2:.1%})")
            else:
                ax.set(xticks=[], yticks=[], xlabel="t-SNE 1", ylabel="t-SNE 2")
    handles, labels = axes_list[0, 0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower center", ncol=len(labels),
                  title="Group numbers are assigned independently in each network (G1 of mRNA is not G1 of SNF)",
                  title_fontsize=9)
    k = len(set(cluster["snf"]))
    figure.suptitle(f"The {k} spectral-clustering groups of each network on the same maps\n"
                    "PCA on the left, t-SNE on the right (same points as figure 01)",
                    fontweight="bold", fontsize=14)
    save(figure, filepath)


# -------------------------------------------- 02 - ER agreement among neighbours

def figure_er_agreement(filepath, r):
    figure, (a, b) = plt.subplots(1, 2, figsize=(10.7, 4.2), layout="constrained")
    names = NETWORK_ORDER

    # Left: balanced agreement per network, bars from zero
    values = [r["metrics"][n]["balanced"] for n in names]
    bars = a.barh([NAMES[n] for n in names], values, color=[NETWORK_COLOR[n] for n in names], height=0.55)
    a.bar_label(bars, labels=[percent(v) for v in values], padding=4)
    a.invert_yaxis()
    reference = r["balanced_reference"]
    vertical_line(a, reference, f"chance: {percent(reference)}")
    a.set(xlim=(0, 1.1), xlabel="Share of the 10 neighbors with the same ER")
    a.xaxis.set_major_formatter(PercentFormatter(1))
    title(a, f"{percent(min(values))} to {percent(max(values))} "
              "of neighbors share the ER", gap=22)

    # Right: ER+ and ER- per network, joined by a segment: the gap is visible at once
    y = np.arange(len(names))
    positives = [r["metrics"][n]["per_class"]["Positive"] for n in names]
    negatives = [r["metrics"][n]["per_class"]["Negative"] for n in names]
    b.hlines(y, negatives, positives, color=GREY, linewidth=2)
    b.scatter(negatives, y, color=RUST, marker="o", s=60, label="ER−", zorder=3)
    b.scatter(positives, y, color=BLUE, marker="o", s=60, label="ER+", zorder=3)
    b.set(xlim=(0, 1), xlabel="Share of patients with the same ER among neighbors")
    b.set_yticks(y, [NAMES[n] for n in names])
    b.invert_yaxis()
    b.xaxis.set_major_formatter(PercentFormatter(1))
    b.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    title(b, "ER− agree less than ER+ in every network", gap=22)
    save(figure, filepath)


# ----------------------------------------------- 03 - SNF network and groups

def figure_network_and_groups(filepath, data, network, groups):
    figure, (a, b) = plt.subplots(1, 2, figsize=(10.5, 4.8), layout="constrained",
                                  gridspec_kw={"width_ratios": [1.2, 1]})
    order = np.argsort(groups, kind="stable")
    sizes = np.bincount(groups)[1:]
    borders = sizes.cumsum()
    centers = borders - (sizes + 1) / 2
    labels = [f"G{i} · {d}" for i, d in enumerate(sizes, 1)]

    # Left: heatmap of the SNF network with the patients ordered by group
    matrix = network[np.ix_(order, order)]
    limit = float(np.quantile(matrix, 0.99))  # scale up to the 99th percentile
    image = a.imshow(matrix, cmap="magma", vmin=0, vmax=limit, interpolation="nearest")
    for border in borders[:-1]:
        a.axhline(border - 0.5, color="white", linewidth=0.6)
        a.axvline(border - 0.5, color="white", linewidth=0.6)
    a.set_xticks(centers, labels)
    a.set_yticks(centers, labels)
    title(a, "SNF fused network: patients ordered by group,\ntwo blocks of similar patients")
    a.set_xlabel("Colour scale clipped at the 99th percentile of the weights",
                 fontsize=9, color=SECONDARY_TEXT)
    figure.colorbar(image, ax=a, shrink=0.8, extend="max", label="SNF similarity weight")

    # Right: ER composition of each group, with the number of patients in the segments
    table = pd.crosstab(groups, data["ER_IHC"].fillna("Missing"))
    background = np.zeros(len(sizes))
    for er_class, (label, color, _) in ER_STYLE.items():
        if er_class in table.columns:
            counts = table[er_class].to_numpy()
        else:
            counts = np.zeros(len(sizes))
        shares = counts / sizes
        segments = b.barh(labels, shares, left=background, color=color, label=label, height=0.6)
        numbers = [str(int(c)) if q >= 0.11 else "" for c, q in zip(counts, shares)]
        b.bar_label(segments, labels=numbers, label_type="center", color="white", fontsize=10)
        background += shares
    b.set(xlim=(0, 1), xlabel="Share of each ER status")
    b.invert_yaxis()
    b.xaxis.set_major_formatter(PercentFormatter(1))
    b.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3)
    title(b, "G2 is almost all ER+; G1 is mixed")
    save(figure, filepath)


# ------------------------------------------------------ 04 - checks

def figure_sensitivity(filepath, r):
    figure, (a, b) = plt.subplots(1, 2, figsize=(10.5, 4.0), layout="constrained")
    for name, values in r["sensitivity"].items():
        per_neighbors = values["balanced_er_neighbors"]
        per_k = values["ari_er_per_k"]
        # Left panel: difference from chance, so the reference sits at zero
        network_line(a, list(per_neighbors), [v - r["balanced_reference"] for v in per_neighbors.values()], name)
        network_line(b, list(per_k), list(per_k.values()), name)

    reference = r["balanced_reference"]
    a.set(xticks=[5, 10, 20], xlim=(4, 29), ylim=(-0.05, 0.45),
          xlabel="Number of neighbors",
          ylabel="Balanced ER agreement minus chance")
    a.yaxis.set_major_formatter(PercentFormatter(1))
    a.axhline(0, linestyle="--", color=GREY, linewidth=1.2)
    a.text(5, -0.015, f"same as chance (0 = {percent(reference)})", va="top",
           fontsize=9, color=SECONDARY_TEXT)
    title(a, "Agreement stays stable with 5, 10 or 20 neighbors")

    b.set(xticks=list(range(2, 7)), xlim=(1.8, 8.2),
          xlabel="Number of groups (k)", ylabel="ARI against ER")
    b.axhline(0, linestyle="--", color=GREY, linewidth=1.2)
    b.text(2, -0.015, "same as chance: 0", va="top", fontsize=9, color=SECONDARY_TEXT)
    title(b, "With 2 groups, mRNA agrees most with ER")
    save(figure, filepath)


# --------------------------------------------- 05 - KNN on the labels

def figure_knn(filepath, r):
    figure, (a, b) = plt.subplots(1, 2, figsize=(10.7, 4.2), layout="constrained")
    names = NETWORK_ORDER
    knn = r["knn"]["per_network"]

    values = [knn[n]["balanced_accuracy"] for n in names]
    bars = a.barh([NAMES[n] for n in names], values, color=[NETWORK_COLOR[n] for n in names], height=0.55)
    a.bar_label(bars, labels=[percent(v) for v in values], padding=4)
    a.invert_yaxis()
    vertical_line(a, 0.5, "always ER+: 50%")
    a.set(xlim=(0, 1.1), xlabel="Balanced accuracy (10-fold)")
    a.xaxis.set_major_formatter(PercentFormatter(1))
    title(a, f"KNN: accuracy from {percent(min(values))} to {percent(max(values))}",
           gap=22)

    # Right: how many patients are correctly predicted in each class
    y = np.arange(len(names))
    sensitivity = [knn[n]["er_positive_sensitivity"] for n in names]
    specificity = [knn[n]["er_negative_specificity"] for n in names]
    b.hlines(y, specificity, sensitivity, color=GREY, linewidth=2)
    b.scatter(specificity, y, color=RUST, marker="o", s=60, label="ER− correctly predicted", zorder=3)
    b.scatter(sensitivity, y, color=BLUE, marker="o", s=60, label="ER+ correctly predicted", zorder=3)
    b.set(xlim=(0, 1), xlabel="Share of patients correctly predicted within their class")
    b.set_yticks(y, [NAMES[n] for n in names])
    b.invert_yaxis()
    b.xaxis.set_major_formatter(PercentFormatter(1))
    b.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    title(b, "ER+ are almost always predicted correctly, ER− less often", gap=22)
    save(figure, filepath)


# ------------------------- 06 - variables that explain the groups (RF)

def figure_importance(filepath, r, tables):
    figure, (a, b) = plt.subplots(1, 2, figsize=(11, 4.6), layout="constrained",
                                  gridspec_kw={"width_ratios": [1.5, 1]})

    # Left: the 10 most important variables for the SNF groups. A single color:
    # the type of data (mRNA or CNA) is already in the variable name
    top = tables["snf"]["table"].head(10)
    n_cna = int((top["modality"] == "CNA").sum())
    a.barh(top["variable"], top["importance"], height=0.7,
           color=[NETWORK_COLOR["cna" if m == "CNA" else "mrna"] for m in top["modality"]])
    a.invert_yaxis()
    k = r["explanation"]["snf"]["k"]
    accuracy = r["explanation"]["snf"]["surrogate_accuracy"]
    a.set(xlabel=f"Importance in the random forest (balanced accuracy {accuracy:.0%})")
    title(a, f"Of the top 10 for the {k} SNF groups, {n_cna} are CNA")

    # Right: how much total importance goes to mRNA and to CNA, for each network
    names = NETWORK_ORDER
    mrna_share = [r["explanation"][n]["mrna_importance_share"] for n in names]
    cna_share = [1 - q for q in mrna_share]
    labels = [NAMES[n] for n in names]
    first = b.barh(labels, mrna_share, color=NETWORK_COLOR["mrna"], height=0.55, label="mRNA variables")
    second = b.barh(labels, cna_share, left=mrna_share, color=NETWORK_COLOR["cna"], height=0.55,
                     label="CNA variables")
    # label only where the segment is wide enough to hold it
    b.bar_label(first, labels=[f"{q:.0%}" if q >= 0.12 else "" for q in mrna_share],
                label_type="center", color="white")
    b.bar_label(second, labels=[f"{q:.0%}" if q >= 0.12 else "" for q in cna_share],
                label_type="center", color="white")
    b.invert_yaxis()
    b.set(xlim=(0, 1), xlabel="Share of the total importance")
    b.xaxis.set_major_formatter(PercentFormatter(1))
    b.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2)
    title(b, "Only SNF mixes mRNA and CNA, the others do not")
    save(figure, filepath)


# ------------------------------ 07 - box plots of the main variables

def cna_bars(ax, group_values, panel_title, color, first):
    """Bars: share of the group's patients at each copy-number value (-2 ... +2)."""
    steps = [-2, -1, 0, 1, 2]
    shares = [np.mean(group_values == step) for step in steps]
    bars = ax.bar(range(len(steps)), shares, width=0.6, color=color)
    ax.bar_label(bars, labels=[percent(q) if q >= 0.05 else "" for q in shares],
                 padding=2, fontsize=9)
    ax.set_xticks(range(len(steps)), [f"{step:+d}" if step else "0" for step in steps])
    ax.set_xlabel("Copy number value")
    ax.set_ylim(0, 1)
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.set_title(panel_title, loc="left", fontsize=11)
    if first:
        ax.set_ylabel("share of patients in the group")
    else:
        ax.tick_params(labelleft=False)


def figure_top_variables(filepath, tables, x, names, raw_cna):
    """First all the mRNA box plots, then the CNA variable as bars: G1 on the left, G2 on the right."""
    table = tables["snf"]["table"]
    groups = tables["snf"]["groups"]
    group_numbers = np.unique(groups)
    labels = [f"G{g}\nn = {np.sum(groups == g)}" for g in group_numbers]
    variables = list(table["variable"].head(6))
    mrna = [v for v in variables if v.startswith("mRNA:")]
    cna = [v for v in variables if v.startswith("CNA:")]

    figure = plt.figure(figsize=(10.5, 9.6), layout="constrained")
    grid = figure.add_gridspec(3, 6)
    # up to 3 box plots per row; a row with fewer plots is centered
    rows = [mrna[i:i + 3] for i in range(0, len(mrna), 3)]
    box_axes = []
    for r, row in enumerate(rows):
        start = (6 - 2 * len(row)) // 2
        for j, name in enumerate(row):
            ax = figure.add_subplot(grid[r, start + 2 * j: start + 2 * j + 2])
            column = int(np.flatnonzero(names == name)[0])
            values = [x[groups == g, column] for g in group_numbers]
            ax.boxplot(values, notch=True, patch_artist=True, showfliers=False, widths=0.5,
                       boxprops={"facecolor": "#dfe6ea", "edgecolor": INK},
                       medianprops={"color": INK, "linewidth": 2},
                       whiskerprops={"color": INK}, capprops={"color": INK})
            ax.set_xticks(range(1, len(group_numbers) + 1), labels)  # after boxplot, which resets labels
            ax.set_title(name, loc="left", fontsize=11)
            box_axes.append((j == 0, ax))
    # same scale for all the box plots (the values are standardized, z-score)
    lower = min(ax.get_ylim()[0] for _, ax in box_axes)
    upper = max(ax.get_ylim()[1] for _, ax in box_axes)
    for first, ax in box_axes:
        ax.set_ylim(lower, upper)
        if first:
            ax.set_ylabel("standardized value")
        else:
            ax.tick_params(labelleft=False)

    # CNA variable: one bar panel per group, same scale, side by side
    for name in cna:
        for i, g in enumerate(group_numbers):
            ax = figure.add_subplot(grid[2, 3 * i: 3 * i + 3])
            cna_bars(ax, raw_cna[name[4:]][groups == g],
                      f"{name} · G{g} (n = {np.sum(groups == g)})", GROUP_COLORS[i], i == 0)
    figure.suptitle(f"The six top variables separate the {len(group_numbers)} SNF groups",
                    fontweight="bold", fontsize=14)
    figure.supxlabel("mRNA: box = 25th to 75th percentile, line = median, notch = confidence interval "
                     "of the median, outliers not shown.\nCNA: copy number takes only a few integer "
                     "values, so the plot shows the share of patients at each value.", fontsize=9)
    save(figure, filepath)


def export(folder, data, projection_maps, cluster, networks, r, tables, x, names, raw_cna):
    figure_maps(folder / "01-pca-tsne.png", data, projection_maps)
    figure_maps_by_group(folder / "08-maps-by-group.png", projection_maps, cluster)
    figure_er_agreement(folder / "02-er-agreement.png", r)
    figure_network_and_groups(folder / "03-network-and-groups.png", data, networks["snf"], cluster["snf"])
    figure_sensitivity(folder / "04-sensitivity.png", r)
    figure_knn(folder / "05-knn-labels.png", r)
    figure_importance(folder / "06-important-variables.png", r, tables)
    figure_top_variables(folder / "07-top-variables.png", tables, x, names, raw_cna)
