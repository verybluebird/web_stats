from matplotlib_venn import venn3_unweighted
from matplotlib_venn import venn2_unweighted
from matplotlib import pyplot as plt
import streamlit as st
from web_stats.paths import picture_path


def venn(significant_metabolites):
    if len(significant_metabolites) == 1:
        return 0
    # st.session_state.step = 3
    # print("significant_metabolites",significant_metabolites)
    fig, ax = plt.subplots(figsize=(5.5, 4))
    # plt.figure(figsize=(4, 4))
    test_names = (x[0] for x in significant_metabolites)
    metabs = [set(x[1]) for x in significant_metabolites]
    first_elements = [pair[0] for pair in significant_metabolites]
    if len(significant_metabolites) == 2:
        venn2_unweighted(metabs, test_names)

        st.write(first_elements[0], "&", first_elements[1])
        st.write(metabs[0] & metabs[1])

        st.write(first_elements[0], "without", first_elements[1])
        st.write(metabs[0] - metabs[1])
        st.write(first_elements[1], "without", first_elements[0])
        st.write(metabs[1] - metabs[0])
    elif len(significant_metabolites) == 3:
        venn3_unweighted(metabs, test_names)

        st.write(first_elements[0], "&", first_elements[1], "&", first_elements[2])
        st.write(metabs[0] & metabs[1] & metabs[2])

        st.write(
            first_elements[0],
            "without",
            first_elements[1],
            "and",
            first_elements[2],
        )
        st.write(metabs[0] - metabs[1] - metabs[2])
        st.write(
            first_elements[2],
            "without",
            first_elements[0],
            "and",
            first_elements[1],
        )
        st.write(metabs[2] - metabs[0] - metabs[1])
        st.write(
            first_elements[1],
            "without",
            first_elements[2],
            "and",
            first_elements[0],
        )
        st.write(metabs[1] - metabs[2] - metabs[0])

        st.write(
            first_elements[0],
            "&",
            first_elements[1],
            "without",
            first_elements[2],
        )
        st.write(metabs[0] & metabs[1] - metabs[2])
        st.write(
            first_elements[2],
            "&",
            first_elements[0],
            "without",
            first_elements[1],
        )
        st.write(metabs[2] & metabs[0] - metabs[1])
        st.write(
            first_elements[1],
            "&",
            first_elements[2],
            "without",
            first_elements[0],
        )
        st.write(metabs[1] & metabs[2] - metabs[0])

        st.write(metabs[1] - metabs[0])

    plt.title("Sample Venn diagram")
    st.pyplot(fig)
    fig.savefig(picture_path("Venn"), format="svg")
