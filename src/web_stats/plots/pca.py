from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# import seaborn as sns
from datetime import datetime
import streamlit as st
from matplotlib.patches import Ellipse
from web_stats.paths import picture_path


def draw_pca(df, features):
    st.subheader("PCA")
    pca(df, list(features))


def pca_scores(df, features):
    """Compute two PCA coordinates for the selected rows and measurements."""
    if len(features) < 2:
        raise ValueError("PCA needs at least two measurements.")
    if len(df) < 2:
        raise ValueError("PCA needs at least two samples.")
    try:
        values = df.loc[:, features].to_numpy(dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("PCA measurements must be numeric.") from exc
    if not np.isfinite(values).all():
        raise ValueError("PCA needs finite measurements; prepare missing values first.")
    if np.count_nonzero(np.ptp(values, axis=0)) < 2:
        raise ValueError("PCA needs at least two varying measurements.")

    scaled = StandardScaler().fit_transform(values)
    model = PCA(n_components=2)
    coordinates = model.fit_transform(scaled)
    scores = pd.DataFrame(
        coordinates,
        columns=["principal component 1", "principal component 2"],
        index=df.index,
    )
    scores["Group"] = df["Group"].to_numpy()
    return scores, model.explained_variance_ratio_


def confidence_ellipse(x, y, ax, n_std=3.0, facecolor="none", **kwargs):
    """
    Create a plot of the covariance confidence ellipse of *x* and *y*.

    Parameters
    ----------
    x, y : array-like, shape (n, )
        Input data.

    ax : matplotlib.axes.Axes
        The axes object to draw the ellipse into.

    n_std : float
        The number of standard deviations to determine the ellipse's radiuses.

    **kwargs
        Forwarded to `~matplotlib.patches.Ellipse`

    Returns
    -------
    matplotlib.patches.Ellipse
    """
    if x.size != y.size:
        raise ValueError("x and y must be the same size")

    covariance = np.cov(x, y)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[order]
    major_axis = eigenvectors[:, order[0]]
    angle = np.degrees(np.arctan2(major_axis[1], major_axis[0]))
    ellipse = Ellipse(
        (np.mean(x), np.mean(y)),
        width=2 * n_std * np.sqrt(max(eigenvalues[0], 0)),
        height=2 * n_std * np.sqrt(max(eigenvalues[1], 0)),
        angle=angle,
        facecolor=facecolor,
        **kwargs,
    )
    return ax.add_patch(ellipse)


def pca(df, features):
    try:
        finalDf, explained_variance_per_component = pca_scores(df, features)
    except ValueError as exc:
        st.info(str(exc))
        return
    fig = plt.figure(figsize=(8, 8))
    ax = fig.add_subplot(1, 1, 1)
    pc1_var = explained_variance_per_component[0] * 100
    pc1_var = f"{pc1_var:.1f}"
    pc2_var = explained_variance_per_component[1] * 100
    pc2_var = f"{pc2_var:.1f}"
    ax.set_xlabel("Principal Component 1 (" + str(pc1_var) + "%)", fontsize=15)
    ax.set_ylabel("Principal Component 2 (" + str(pc2_var) + "%)", fontsize=15)
    ax.set_title("2 component PCA", fontsize=20)

    available_targets = finalDf["Group"].unique().tolist()
    targets = st.multiselect(
        "Select groups for PCA",
        available_targets,
        default=available_targets,
        max_selections=len(available_targets),
        accept_new_options=False,
    )
    if st.session_state.get("pca_selected_targets") != tuple(targets):
        st.session_state.pca_selected_targets = tuple(targets)
        st.session_state.targets = list(targets)

    if st.button("Change labels"):
        new_labels = [] * len(targets)
        for t in targets:
            t.rstrip()
            if t == "1":
                new_labels.append("B. subtilis 1/8 on L medium")
            elif t == "2":
                new_labels.append("Sterile L medium ")
            elif t == "3":
                new_labels.append("B. subtilis 1/8 on FB")
            elif t == "4":
                new_labels.append("В. atrophaeus 7 on FB ")
            elif t == "5":
                new_labels.append("B. subtilis 1/8 + B. atrophaeus 7 on FB")
            elif t == "7":
                new_labels.append("L. paraplantarum on FL")
            elif t == "8":
                new_labels.append("L. plantarum 8 on FL")
            elif t == "9":
                new_labels.append("L. plantarum 9 on FL")
            elif t == "6":
                new_labels.append("FB medium")
            elif t == "10":
                new_labels.append(
                    "L. paraplantarum + L. plantarum 8 \n + L. plantarum 9 on FL",
                )
            elif t == "11":
                new_labels.append("FL medium")
            elif t == "LP_T":
                new_labels.append("L. plantarum T on MRS")
            elif t == "LP_8":
                new_labels.append("L. plantarum 8 on MRS")
            elif t == "LP_9":
                new_labels.append("L. plantarum 9 on MRS")
            else:
                new_labels.append(t)
        st.session_state.targets = new_labels

    if targets and st.button("Draw PCA"):
        colors = plt.get_cmap("tab20").colors
        markers = ("o", "s", "^", "D", "v", "P", "X", "<", ">", "h")
        for index, target in enumerate(targets):
            color = colors[index % len(colors)]
            marker = markers[index % len(markers)]
            indicesToKeep = finalDf["Group"] == target
            ax.scatter(
                finalDf.loc[indicesToKeep, "principal component 1"],
                finalDf.loc[indicesToKeep, "principal component 2"],
                color=color,
                s=90,
                marker=marker,
                edgecolors="#222222",
                linewidths=0.7,
                alpha=0.85,
            )

        for index, target in enumerate(targets):
            color = colors[index % len(colors)]
            pc_scores = finalDf.loc[finalDf["Group"] == target]

            x = pc_scores.iloc[:, 0]
            y = pc_scores.iloc[:, 1]

            # Show a two-standard-deviation covariance ellipse.
            if len(pc_scores) >= 3 and x.var() > 0 and y.var() > 0:
                confidence_ellipse(
                    x,
                    y,
                    ax,
                    n_std=2.0,
                    edgecolor=color,
                    linewidth=1.2,
                    alpha=0.55,
                )

        # ax.legend(targets)
        ax.legend(
            st.session_state.targets,
            loc="center left",
            bbox_to_anchor=(1.02, 0.5),
            fontsize="large",
        )
        ax.grid()
        st.pyplot(fig)
        if "Injection order" in df.columns:
            order = pd.to_numeric(df["Injection order"], errors="coerce")
            if order.notna().all():
                order_fig, order_ax = plt.subplots(figsize=(8, 6))
                points = order_ax.scatter(
                    finalDf.iloc[:, 0],
                    finalDf.iloc[:, 1],
                    c=order.to_numpy(),
                    cmap="viridis",
                    edgecolors="#222222",
                )
                order_fig.colorbar(points, ax=order_ax, label="Injection order")
                order_ax.set(
                    xlabel="Principal component 1",
                    ylabel="Principal component 2",
                    title="PCA by injection order",
                )
                st.pyplot(order_fig)
                plt.close(order_fig)
                now = datetime.now()  # current date and time
                date_time = now.strftime("_%m_%d_%Y_%H_%M_%S")
                path = picture_path("pca_inj_order_" + str(targets) + date_time)
                order_fig.savefig(path, bbox_inches="tight")

        # if st.button("Save figure"):
        now = datetime.now()  # current date and time
        date_time = now.strftime("_%m_%d_%Y_%H_%M_%S")
        path = picture_path("pca_" + str(targets) + date_time)
        fig.savefig(path, bbox_inches="tight")
        # st.download_button('Download SVG', out_fig, file_name=path, mime='image/svg+xml')
