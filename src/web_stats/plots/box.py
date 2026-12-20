import matplotlib.pyplot as plt
import streamlit as st

from datetime import datetime
from web_stats.paths import picture_path


def box_plot(chosen_molecule, data, labels, save=True):
    plt.rcParams["font.size"] = 11
    plt.rcParams.update({"mathtext.default": "regular"})

    fig, ax = plt.subplots(figsize=(2.5, 4))
    # print(labels)
    mol_data = data
    # hardness = ax.boxplot(data, tick_labels=labels[0], sym="", widths=0.4, medianprops={'alpha': 1})
    for i in range(len(data)):
        # st.write(data[i])
        mol_data[i] = mol_data[i][chosen_molecule]

    ax.boxplot(mol_data, tick_labels=labels)
    ax.set_ylabel(chosen_molecule)
    st.pyplot(fig)
    # if st.button("Save figure"):
    if save:
        now = datetime.now()  # current date and time
        date_time = now.strftime("_%m_%d_%Y_%H_%M_%S")
        path = picture_path(str(chosen_molecule) + "_" + str(labels) + date_time)
        fig.savefig(path, bbox_inches="tight", format="svg")
    plt.close(fig)
    # st.download_button('Download SVG', out_fig, file_name=path , mime='image/svg+xml')
    # st.write("Your figure has been saved to ",path)


def draw_box_plot(test_df, sub_df1, sub_df2, labels):
    st.subheader("Boxplot")
    molecules = st.selectbox(
        "Select a molecule for box plot",  # Label for the widget
        test_df.index,  # The initial list of options
        index=None,  # Start with no option selected
        placeholder="Choose an option...",  # Placeholder text
        accept_new_options=False,  # Enable text input
    )

    # molecules = st.multiselect(
    #     "Select molecules for box plot",
    #     test_df.index,
    #     max_selections=len(test_df.index),
    #     accept_new_options=False,
    # )
    # if len(molecules) > 0:
    clicked = False
    if molecules is not None:
        if st.button("Draw boxplot"):
            st.session_state.boxplot_request = (tuple(labels), molecules)
            clicked = True
    request = st.session_state.get("boxplot_request")
    if request is not None and request[0] == tuple(labels):
        box_plot(request[1], [sub_df1, sub_df2], labels, save=clicked)


def draw_box_plot_3more(sub_dfs, test_df, groups):
    if len(groups) < 3:
        return
    molecules = st.selectbox(
        "Select a molecule for box plot",  # Label for the widget
        test_df.index,  # The initial list of options
        index=None,  # Start with no option selected
        placeholder="Choose an option...",  # Placeholder text
        accept_new_options=False,  # Enable text input
    )

    clicked = False
    if molecules is not None:
        if st.button("Draw boxplot"):
            st.session_state.boxplot_request = (tuple(groups), molecules)
            clicked = True
    request = st.session_state.get("boxplot_request")
    if request is not None and request[0] == tuple(groups):
        box_plot(request[1], list(sub_dfs), groups, save=clicked)
