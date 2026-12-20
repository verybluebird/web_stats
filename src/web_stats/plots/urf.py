"""Unsupervised random forest (URF) clustering of samples, with plots.

Method (Breiman / Shi & Horvath):
1. build a synthetic copy of the data by permuting every column independently;
2. train a random forest to tell real samples from synthetic ones;
3. proximity(i, j) = share of trees in which samples i and j end in the same leaf;
4. distance = sqrt(1 - proximity); cluster it hierarchically.
"""

from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from scipy.cluster.hierarchy import dendrogram, fcluster, leaves_list, linkage
from scipy.spatial.distance import squareform
from scipy.stats import kruskal
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    adjusted_rand_score,
    roc_auc_score,
    silhouette_samples,
    silhouette_score,
)

from web_stats.paths import picture_path

LINKAGE_METHODS = ("average", "complete", "single")
MARKERS = ("o", "s", "^", "D", "v", "P", "X", "<", ">", "h")


# --------------------------------------------------------------------------- #
# Computation (no Streamlit calls, so everything below is unit-testable)
# --------------------------------------------------------------------------- #
def urf_proximity(
    values,
    n_trees=1000,
    min_samples_leaf=1,
    max_features=None,
    random_state=0,
):
    """Return the (n x n) random forest proximity matrix (share of trees with a shared leaf)."""
    values = np.asarray(values, dtype=float)
    if values.ndim != 2:
        raise ValueError("URF needs a samples x features table.")
    n_samples, n_features = values.shape
    if n_samples < 4:
        raise ValueError("URF clustering needs at least four samples.")
    if n_features < 2:
        raise ValueError("URF clustering needs at least two measurements.")
    if not np.isfinite(values).all():
        raise ValueError("URF needs finite measurements; prepare missing values first.")

    rng = np.random.default_rng(random_state)
    synthetic = np.column_stack(
        [rng.permutation(values[:, j]) for j in range(n_features)],
    )
    training = np.vstack([values, synthetic])
    target = np.r_[np.zeros(n_samples), np.ones(n_samples)]

    forest = RandomForestClassifier(
        n_estimators=int(n_trees),
        min_samples_leaf=int(min_samples_leaf),
        max_features=max_features if max_features else "sqrt",
        n_jobs=-1,
        random_state=int(random_state),
    ).fit(training, target)

    leaves = forest.apply(values)  # samples x trees
    proximity = np.zeros((n_samples, n_samples))
    for tree in range(leaves.shape[1]):
        proximity += np.equal.outer(leaves[:, tree], leaves[:, tree])
    proximity /= leaves.shape[1]
    return proximity


def structure_auc(values, n_trees=300, n_splits=5, random_state=0):
    """Cross-validated AUC of a forest telling real samples from column-permuted copies.

    Held-out real samples and their synthetic copies never share values with the
    training data (the out-of-bag error is not usable here: on small tables it can
    reach 100% even for pure noise). About 0.5 means the measurements are
    independent, so URF has no structure to use; higher means it has.
    """
    values = np.asarray(values, dtype=float)
    n_samples, n_features = values.shape
    if n_samples < 2 * n_splits:
        n_splits = max(2, n_samples // 2)
    rng = np.random.default_rng(random_state)

    def permuted(block):
        return np.column_stack(
            [rng.permutation(block[:, j]) for j in range(block.shape[1])],
        )

    folds = np.array_split(rng.permutation(n_samples), n_splits)
    truth, score = [], []
    for held_out in folds:
        train = np.setdiff1d(np.arange(n_samples), held_out)
        real_train, real_test = values[train], values[held_out]
        forest = RandomForestClassifier(
            n_estimators=int(n_trees),
            n_jobs=-1,
            random_state=int(random_state),
        ).fit(
            np.vstack([real_train, permuted(real_train)]),
            np.r_[np.zeros(len(train)), np.ones(len(train))],
        )
        test = np.vstack([real_test, permuted(real_test)])
        truth.extend([0] * len(held_out) + [1] * len(held_out))
        score.extend(forest.predict_proba(test)[:, 1])
    return float(roc_auc_score(truth, score))


def proximity_to_distance(proximity):
    distance = np.sqrt(np.clip(1.0 - np.asarray(proximity, dtype=float), 0.0, None))
    np.fill_diagonal(distance, 0.0)
    return (distance + distance.T) / 2.0


def cluster_samples(distance, n_clusters, method="average"):
    """Hierarchical clustering of a precomputed distance matrix."""
    if method not in LINKAGE_METHODS:
        raise ValueError(f"Unsupported linkage method: {method}")
    tree = linkage(squareform(distance, checks=False), method=method)
    labels = fcluster(tree, int(n_clusters), criterion="maxclust")
    return tree, labels


def silhouette_by_k(distance, tree, k_values):
    scores = {}
    for k in k_values:
        labels = fcluster(tree, int(k), criterion="maxclust")
        scores[int(k)] = (
            float(silhouette_score(distance, labels, metric="precomputed"))
            if 2 <= len(set(labels)) < len(labels)
            else np.nan
        )
    return scores


def pcoa(distance, n_axes=2):
    """Classical multidimensional scaling; returns coordinates and variance shares."""
    n = len(distance)
    centering = np.eye(n) - np.ones((n, n)) / n
    gram = -0.5 * centering @ (distance**2) @ centering
    eigenvalues, eigenvectors = np.linalg.eigh(gram)
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues, eigenvectors = eigenvalues[order], eigenvectors[:, order]
    positive = eigenvalues > 1e-12
    coordinates = eigenvectors[:, positive] * np.sqrt(eigenvalues[positive])
    shares = eigenvalues[positive] / eigenvalues[positive].sum()
    return coordinates[:, :n_axes], shares[:n_axes]


def outlyingness(proximity):
    """Breiman's outlier measure, centred on the median and scaled by the MAD."""
    proximity = np.asarray(proximity, dtype=float)
    off_diagonal = proximity - np.diag(np.diag(proximity))
    raw = len(proximity) / np.maximum((off_diagonal**2).sum(axis=1), 1e-12)
    centre = np.median(raw)
    spread = np.median(np.abs(raw - centre))
    return (raw - centre) / (spread if spread > 0 else 1.0)


def benjamini_hochberg(p_values):
    p_values = np.asarray(p_values, dtype=float)
    adjusted = np.full(p_values.shape, np.nan)
    valid = np.isfinite(p_values)
    if not valid.any():
        return adjusted
    p = p_values[valid]
    order = np.argsort(p)
    scaled = p[order] * len(p) / (np.arange(len(p)) + 1)
    scaled = np.minimum.accumulate(scaled[::-1])[::-1].clip(max=1.0)
    result = np.empty_like(p)
    result[order] = scaled
    adjusted[valid] = result
    return adjusted


def cluster_feature_tests(values, labels, names):
    """Kruskal-Wallis per measurement across clusters (descriptive, not confirmatory)."""
    values = np.asarray(values, dtype=float)
    clusters = np.unique(labels)
    rows = []
    for j, name in enumerate(names):
        samples = [values[labels == c, j] for c in clusters]
        try:
            p_value = kruskal(*samples).pvalue
        except ValueError:  # every value identical
            p_value = np.nan
        row = {"feature": name, "p-value": p_value}
        for c, sample in zip(clusters, samples):
            row[f"median cluster {c}"] = float(np.median(sample))
        rows.append(row)
    table = pd.DataFrame(rows).set_index("feature")
    table.insert(1, "FDR", benjamini_hochberg(table["p-value"].to_numpy()))
    return table.sort_values("p-value")


def stability_scores(
    values,
    reference_labels,
    n_clusters,
    method="average",
    seeds=range(1, 6),
    **forest,
):
    """ARI between the reference clustering and clusterings from other forest seeds."""
    scores = []
    for seed in seeds:
        proximity = urf_proximity(values, random_state=1000 + seed, **forest)
        _, labels = cluster_samples(
            proximity_to_distance(proximity),
            n_clusters,
            method,
        )
        scores.append(float(adjusted_rand_score(reference_labels, labels)))
    return scores


# --------------------------------------------------------------------------- #
# Figures (return matplotlib figures; no Streamlit calls)
# --------------------------------------------------------------------------- #
def _palette(categories, name="tab20"):
    colors = plt.get_cmap(name).colors
    return {c: colors[i % len(colors)] for i, c in enumerate(categories)}


def _cluster_palette(categories):
    """Distinct from the Group palette so a colour never means both."""
    return _palette(categories, "Set1" if len(categories) <= 9 else "tab20b")


def plot_proximity_heatmap(proximity, tree, groups, labels, sample_names):
    """Proximity matrix ordered by the dendrogram, with Group and cluster colour strips."""
    order = leaves_list(tree)
    groups = np.asarray(groups)[order]
    labels = np.asarray(labels)[order]
    group_names = sorted(set(groups))
    cluster_names = sorted(set(labels))
    group_colors, cluster_colors = (
        _palette(group_names),
        _cluster_palette(cluster_names),
    )

    fig = plt.figure(figsize=(9, 8))
    grid = fig.add_gridspec(
        1,
        5,
        width_ratios=[0.16, 0.025, 0.025, 1.0, 0.03],
        wspace=0.02,
    )
    ax_tree = fig.add_subplot(grid[0, 0])
    ax_group = fig.add_subplot(grid[0, 1])
    ax_cluster = fig.add_subplot(grid[0, 2])
    ax_heat = fig.add_subplot(grid[0, 3])
    ax_bar = fig.add_subplot(grid[0, 4])

    dendrogram(
        tree,
        orientation="left",
        no_labels=True,
        ax=ax_tree,
        color_threshold=0,
        above_threshold_color="#555555",
    )
    ax_tree.invert_yaxis()
    ax_tree.axis("off")

    for axis, values, names, colors in (
        (ax_group, groups, group_names, group_colors),
        (ax_cluster, labels, cluster_names, cluster_colors),
    ):
        codes = np.array([names.index(v) for v in values])[:, None]
        axis.imshow(
            codes,
            aspect="auto",
            cmap=ListedColormap([colors[n] for n in names]),
            vmin=-0.5,
            vmax=len(names) - 0.5,
            interpolation="nearest",
        )
        axis.set_xticks([])
        axis.set_yticks([])
    ax_group.set_title("Group", fontsize=8, rotation=90)
    ax_cluster.set_title("Cluster", fontsize=8, rotation=90)

    image = ax_heat.imshow(
        np.asarray(proximity)[np.ix_(order, order)],
        aspect="auto",
        cmap="viridis",
        vmin=0,
        vmax=1,
        interpolation="nearest",
    )
    if len(order) <= 60:
        names = np.asarray(sample_names)[order]
        ax_heat.set_xticks(range(len(order)), names, rotation=90, fontsize=6)
        ax_heat.yaxis.tick_right()
        ax_heat.set_yticks(range(len(order)), names, fontsize=6)
    else:
        ax_heat.set_xticks([])
        ax_heat.set_yticks([])
    fig.colorbar(image, cax=ax_bar, label="proximity")

    handles = [
        Line2D([], [], marker="s", ls="", color=group_colors[g], label=str(g))
        for g in group_names
    ]
    handles += [
        Line2D([], [], marker="o", ls="", color=cluster_colors[c], label=f"cluster {c}")
        for c in cluster_names
    ]
    fig.legend(
        handles=handles,
        loc="center left",
        bbox_to_anchor=(1.0, 0.5),
        fontsize=8,
    )
    return fig


def plot_pcoa(coordinates, shares, groups, labels):
    """Two PCoA panels: coloured by Group (as in the PCA) and by URF cluster."""
    groups = np.asarray(groups)
    labels = np.asarray(labels)
    fig, axes = plt.subplots(1, 2, figsize=(13, 6), sharex=True, sharey=True)
    group_names, cluster_names = sorted(set(groups)), sorted(set(labels))
    group_colors, cluster_colors = (
        _palette(group_names),
        _cluster_palette(cluster_names),
    )

    for i, name in enumerate(group_names):
        keep = groups == name
        axes[0].scatter(
            coordinates[keep, 0],
            coordinates[keep, 1],
            s=80,
            color=group_colors[name],
            marker=MARKERS[i % len(MARKERS)],
            edgecolors="#222222",
            linewidths=0.7,
            alpha=0.85,
            label=str(name),
        )
    for name in cluster_names:
        keep = labels == name
        axes[1].scatter(
            coordinates[keep, 0],
            coordinates[keep, 1],
            s=80,
            color=cluster_colors[name],
            edgecolors="#222222",
            linewidths=0.7,
            alpha=0.85,
            label=f"cluster {name}",
        )
    axes[0].set_title("URF distance, coloured by Group")
    axes[1].set_title("URF distance, coloured by cluster")
    for axis in axes:
        axis.set_xlabel(f"PCoA 1 ({shares[0] * 100:.1f}%)")
        axis.grid(alpha=0.4)
        axis.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=8)
    axes[0].set_ylabel(f"PCoA 2 ({shares[1] * 100:.1f}%)")
    fig.tight_layout()
    return fig


def plot_silhouette(k_scores, silhouette_values, labels):
    fig, (ax_k, ax_s) = plt.subplots(1, 2, figsize=(11, 4.5))
    ax_k.plot(list(k_scores), list(k_scores.values()), "o-")
    ax_k.set(
        xlabel="number of clusters k",
        ylabel="mean silhouette",
        title="Choice of k",
    )
    ax_k.grid(alpha=0.4)

    labels = np.asarray(labels)
    order = np.lexsort((-np.asarray(silhouette_values), labels))
    colors = _cluster_palette(sorted(set(labels)))
    ax_s.barh(
        range(len(order)),
        np.asarray(silhouette_values)[order],
        color=[colors[labels[i]] for i in order],
    )
    ax_s.invert_yaxis()
    ax_s.axvline(0, color="#333333", lw=0.8)
    ax_s.set(
        xlabel="silhouette",
        ylabel="samples (sorted by cluster)",
        title="Silhouette per sample",
    )
    ax_s.set_yticks([])
    fig.tight_layout()
    return fig


def plot_outlyingness(scores, sample_names, groups):
    groups = np.asarray(groups)
    colors = _palette(sorted(set(groups)))
    fig, ax = plt.subplots(figsize=(10, 3.5))
    ax.bar(range(len(scores)), scores, color=[colors[g] for g in groups])
    ax.axhline(0, color="#333333", lw=0.8)
    ax.set(ylabel="outlyingness", title="Proximity-based outlier score")
    if len(scores) <= 60:
        ax.set_xticks(range(len(scores)), sample_names, rotation=90, fontsize=6)
    else:
        ax.set_xticks([])
    fig.tight_layout()
    return fig


def plot_feature_heatmap(values, names, labels, sample_names, tree):
    """z-scored top measurements; samples grouped by cluster, then by dendrogram order."""
    values = np.asarray(values, dtype=float)
    spread = values.std(axis=0, ddof=1)
    z = (values - values.mean(axis=0)) / np.where(spread > 0, spread, 1.0)
    leaf_rank = np.empty(len(labels), dtype=int)
    leaf_rank[leaves_list(tree)] = np.arange(len(labels))
    order = np.lexsort((leaf_rank, labels))
    fig, ax = plt.subplots(figsize=(10, max(3, 0.25 * len(names) + 1.5)))
    image = ax.imshow(
        z[order].T,
        aspect="auto",
        cmap="RdBu_r",
        vmin=-3,
        vmax=3,
        interpolation="nearest",
    )
    ax.set_yticks(range(len(names)), names, fontsize=7)
    boundaries = np.flatnonzero(np.diff(np.asarray(labels)[order])) + 0.5
    for position in boundaries:
        ax.axvline(position, color="black", lw=1.2)
    if len(order) <= 60:
        ax.set_xticks(
            range(len(order)),
            np.asarray(sample_names)[order],
            rotation=90,
            fontsize=6,
        )
    else:
        ax.set_xticks([])
    fig.colorbar(image, ax=ax, label="z-score", fraction=0.025)
    ax.set_title("Top measurements by cluster (black lines separate clusters)")
    fig.tight_layout()
    return fig


def plot_contingency(groups, labels):
    table = pd.crosstab(
        pd.Series(groups, name="Group"),
        pd.Series(labels, name="URF cluster"),
    )
    fig, ax = plt.subplots(
        figsize=(1.2 + 0.7 * table.shape[1], 1 + 0.4 * table.shape[0]),
    )
    ax.imshow(table.to_numpy(), cmap="Blues", aspect="auto")
    ax.set_xticks(range(table.shape[1]), table.columns)
    ax.set_yticks(range(table.shape[0]), table.index)
    for i in range(table.shape[0]):
        for j in range(table.shape[1]):
            ax.text(j, i, int(table.iat[i, j]), ha="center", va="center")
    ax.set(xlabel="URF cluster", ylabel="Group")
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------- #
# Streamlit section
# --------------------------------------------------------------------------- #
cached_urf_proximity = st.cache_data(show_spinner="Training the forest...")(
    urf_proximity,
)
cached_structure_auc = st.cache_data(show_spinner="Checking structure...")(
    structure_auc,
)


def draw_urf(df, features):
    """Interactive URF clustering section (call after draw_pca)."""
    features = list(features)
    st.subheader("Unsupervised random forest clustering")
    include_qc = st.checkbox("Include QC samples", value=False, key="urf_include_qc")
    data = df if include_qc else df.loc[df["Group"].astype(str) != "QC"]
    if len(data) < 4:
        st.info("URF clustering needs at least four samples.")
        return
    try:
        values = data.loc[:, features].to_numpy(dtype=float)
    except (TypeError, ValueError):
        st.info("URF measurements must be numeric.")
        return
    keep = np.ptp(values, axis=0) > 0  # constant measurements carry no information
    values, names = values[:, keep], [f for f, k in zip(features, keep) if k]

    left, middle, right, last = st.columns(4)
    n_trees = left.select_slider(
        "Trees",
        [200, 500, 1000, 2000, 5000],
        1000,
        key="urf_trees",
    )
    min_leaf = middle.number_input("Min. samples per leaf", 1, 20, 1, key="urf_leaf")
    mtry = right.number_input(
        "Measurements per split (mtry)",
        1,
        max(1, values.shape[1]),
        max(1, int(np.sqrt(values.shape[1]))),
        key="urf_mtry",
    )
    seed = last.number_input("Random seed", 0, 9999, 1, key="urf_seed")
    method = st.selectbox("Linkage", LINKAGE_METHODS, key="urf_linkage")

    if st.button("Run URF clustering", key="urf_run_button"):
        st.session_state.urf_run = True
    if not st.session_state.get("urf_run"):
        return

    forest = dict(
        n_trees=n_trees,
        min_samples_leaf=int(min_leaf),
        max_features=int(mtry),
    )
    try:
        proximity = cached_urf_proximity(values, random_state=int(seed), **forest)
        auc = cached_structure_auc(values, random_state=int(seed))
    except ValueError as exc:
        st.info(str(exc))
        return

    distance = proximity_to_distance(proximity)
    k_values = list(range(2, min(10, len(values) - 1) + 1))
    base_tree, _ = cluster_samples(distance, 2, method)
    k_scores = silhouette_by_k(distance, base_tree, k_values)
    best_k = max(
        k_scores,
        key=lambda k: -np.inf if np.isnan(k_scores[k]) else k_scores[k],
    )
    k = st.slider("Number of clusters", k_values[0], k_values[-1], best_k, key="urf_k")
    tree, labels = cluster_samples(distance, k, method)

    groups = data["Group"].astype(str).to_numpy()
    sample_names = (
        (data["Sample"] if "Sample" in data else data.index.to_series())
        .astype(str)
        .to_numpy()
    )
    figures = {}

    st.metric("Real vs synthetic AUC (cross-validated)", f"{auc:.2f}")
    st.caption(
        "Near 0.5: the measurements look independent, so the forest has no structure "
        "to cluster on. High values show dependence between measurements; whether "
        "that forms discrete clusters is judged by the silhouette plot.",
    )
    figures["outlyingness"] = plot_outlyingness(
        outlyingness(proximity),
        sample_names,
        groups,
    )
    figures["proximity_heatmap"] = plot_proximity_heatmap(
        proximity,
        tree,
        groups,
        labels,
        sample_names,
    )
    coordinates, shares = pcoa(distance)
    figures["pcoa"] = plot_pcoa(coordinates, shares, groups, labels)
    silhouettes = (
        silhouette_samples(distance, labels, metric="precomputed")
        if len(set(labels)) > 1
        else np.zeros(len(labels))
    )
    figures["silhouette"] = plot_silhouette(k_scores, silhouettes, labels)
    figures["clusters_vs_groups"] = plot_contingency(groups, labels)

    for key in ("outlyingness", "proximity_heatmap", "pcoa", "silhouette"):
        st.pyplot(figures[key])
    st.write(
        f"Adjusted Rand index, clusters vs Group: "
        f"{adjusted_rand_score(groups, labels):.2f}",
    )
    st.pyplot(figures["clusters_vs_groups"])

    st.markdown(
        "**Measurements that differ between clusters** (descriptive: the same data defined the clusters)",
    )
    table = cluster_feature_tests(values, labels, names)
    st.dataframe(table.head(50))
    top_n = st.slider(
        "Measurements in heatmap",
        5,
        min(100, len(names)),
        min(30, len(names)),
        key="urf_top",
    )
    top_names = list(table.index[:top_n])
    top_values = values[:, [names.index(name) for name in top_names]]
    figures["top_features"] = plot_feature_heatmap(
        top_values,
        top_names,
        labels,
        sample_names,
        tree,
    )
    st.pyplot(figures["top_features"])

    if st.button("Check stability across 5 forest seeds", key="urf_stability"):
        scores = stability_scores(values, labels, k, method, **forest)
        st.write("ARI vs current clustering:", [round(s, 2) for s in scores])
        st.caption(
            "Values near 1 mean the clusters do not depend on the forest's random seed.",
        )

    if st.button("Save figures as SVG", key="urf_save"):
        stamp = datetime.now().strftime("_%m_%d_%Y_%H_%M_%S")
        for name, figure in figures.items():
            figure.savefig(picture_path(f"urf_{name}_k{k}{stamp}"), bbox_inches="tight")
        st.success(f"Saved {len(figures)} figures to output/pictures.")
    for figure in figures.values():
        plt.close(figure)
