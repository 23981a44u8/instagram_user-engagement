import streamlit as st
import pandas as pd
import plotly.express as px
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor

# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="Instagram User Engagement Dashboard",
    page_icon="📊",
    layout="wide"
)

# ---------------- TITLE ----------------

st.title("📊 Instagram User Engagement Dashboard")
st.write("### Major Project")

# ---------------- SIDEBAR ----------------

st.sidebar.header("Navigation")
st.sidebar.write("Instagram User Engagement Analysis")

# ---------------- LOAD DATA ----------------

try:
    # Change filename if needed
    df = pd.read_csv("instagram .csv")

    st.success("✅ Dataset Loaded Successfully!")

    # ---------------- DATASET PREVIEW ----------------

    st.subheader("📋 Dataset Preview")
    st.dataframe(df.head())

    # ---------------- DATASET INFORMATION ----------------

    st.subheader("📊 Dataset Information")

    col1, col2 = st.columns(2)

    with col1:
        st.metric("Rows", df.shape[0])

    with col2:
        st.metric("Columns", df.shape[1])

    # ---------------- COLUMN NAMES ----------------

    st.subheader("📑 Column Names")
    st.write(df.columns.tolist())

    # ---------------- DATA TYPES ----------------

    st.subheader("📌 Data Types")
    st.dataframe(df.dtypes.astype(str))

    # ---------------- SUMMARY STATISTICS ----------------

    st.subheader("📈 Summary Statistics")
    st.dataframe(df.describe(include="all"))

    # ---------------- MISSING VALUES ----------------

    st.subheader("❌ Missing Values")
    st.dataframe(df.isnull().sum())

    # ---------------- BAR CHART ----------------

    st.subheader("📊 Average Likes by Media Type")

    chart = df.groupby("media_type")["likes"].mean()
    st.bar_chart(chart)

    # ---------------- TRAFFIC SOURCE ----------------

    st.subheader("📊 Traffic Source Count")
    st.dataframe(df["traffic_source"].value_counts())

    # ---------------- TOP POSTS ----------------

    st.subheader("🔥 Top 10 Posts by Likes")

    top_posts = df.sort_values(
        by="likes",
        ascending=False
    ).head(10)

    st.dataframe(
        top_posts[
            [
                "likes",
                "comments",
                "shares",
                "engagement_rate"
            ]
        ]
    )

    # ---------------- SCATTER PLOT ----------------

    st.subheader("📈 Likes vs Comments")

    fig = px.scatter(
        df,
        x="likes",
        y="comments",
        color="media_type",
        hover_data=["engagement_rate"],
        title="Likes vs Comments"
    )

    st.plotly_chart(fig, use_container_width=True)

    # ---------------- LINE CHART ----------------

    st.subheader("📉 Engagement Rate")

    st.line_chart(df["engagement_rate"])

    # ---------------- DOWNLOAD BUTTON ----------------

    csv = df.to_csv(index=False)

    st.download_button(
        label="📥 Download Dataset",
        data=csv,
        file_name="instagram .csv",
        mime="text/csv"
    )

    # ---------------- MACHINE LEARNING ----------------

    st.subheader("🤖 Machine Learning Model")

    required_columns = [
        "likes",
        "comments",
        "shares",
        "engagement_rate"
    ]

    if "saves" in df.columns:
        required_columns.insert(3, "saves")

    missing = [c for c in required_columns if c not in df.columns]

    if len(missing) == 0:

        X = df[required_columns[:-1]]
        y = df["engagement_rate"]

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.2,
            random_state=42
        )

        model = RandomForestRegressor(random_state=42)

        model.fit(X_train, y_train)

        score = model.score(X_test, y_test)

        st.success("Model Trained Successfully!")

        st.write("R² Score:", round(score, 2))

    else:
        st.warning(
            "Missing columns for Machine Learning: "
            + ", ".join(missing)
        )

    # ---------------- CONCLUSION ----------------

    st.subheader("📌 Conclusion")

    st.success("""
    This dashboard analyzes Instagram user engagement using
    likes, comments, shares, saves and engagement rate.

    The Random Forest Regression model predicts engagement rate
    based on user interaction metrics.
    """)

except Exception as e:
    st.error(f"Error: {e}")