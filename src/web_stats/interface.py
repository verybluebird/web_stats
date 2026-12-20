import streamlit as st
import pandas as pd


def color_survived(val):
    color = "green" if val > 0.05 else "red"
    return f"background-color: {color}"


def yes_callback():
    st.session_state.step = 2


def result(test_df):
    st.dataframe(
        test_df.style.map(
            lambda x: (
                ""
                if pd.isna(x)
                else f"background-color: {'red' if x > 0.05 else 'green'}"
            ),
            subset="FDR",
        ),
        column_config={
            "_index": st.column_config.Column(width="medium"),
            "p-value": st.column_config.Column(width="small"),
            "FDR": st.column_config.Column(width="small"),
        },
        width="content",  # Set to True to stretch table to container width
    )


def line(width):
    if width == 5:
        st.markdown(
            """<hr style="height:5px;border:none;color:#333;background-color:#333;" /> """,
            unsafe_allow_html=True,
        )
    elif width == 10:
        st.markdown(
            """<hr style="height:10px;border:none;color:#333;background-color:#333;" /> """,
            unsafe_allow_html=True,
        )
