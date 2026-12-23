
import streamlit as st
import pandas as pd
import plotly.express as px
import joblib
from pathlib import Path

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Customer Acquisition Intelligence",
    page_icon="📊",
    layout="wide"
)

# ---------------- STYLING ----------------
st.markdown("""
<style>
.main {background-color: #f7f8fc;}
h1 {color: #172554;}
.metric-card {
    background: white;
    padding: 20px;
    border-radius: 12px;
    border: 1px solid #e5e7eb;
}
</style>
""", unsafe_allow_html=True)

# ---------------- LOAD DATA ----------------
@st.cache_data
def load_data():
    return pd.read_csv("customer_data.csv")

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

@st.cache_resource
def load_model(data):
    numeric_features = [
        "Age",
        "Website_Visits",
        "Previous_Purchases",
        "Ad_Clicks"
    ]

    categorical_features = ["Marketing_Channel"]

    preprocessor = ColumnTransformer([
        ("numeric", StandardScaler(), numeric_features),
        ("categorical", OneHotEncoder(handle_unknown="ignore"),
         categorical_features)
    ])

    model = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", LogisticRegression(max_iter=1000))
    ])

    model.fit(
        data[numeric_features + categorical_features],
        data["Converted"]
    )

    return model

# ---------------- SIDEBAR ----------------
st.sidebar.title("📊 Acquisition AI")
st.sidebar.caption("Customer Intelligence Platform")

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Overview",
        "Marketing Performance",
        "Customer Insights",
        "AI Prediction",
        "AI Recommendations"
    ]
)

# ---------------- LOAD FILES ----------------
try:
    data = load_data()
    model = load_model(data)
except FileNotFoundError:
    st.error(
        "The dataset or trained model is missing. "
        "We need customer_data.csv and customer_model.pkl "
        "in the app repository."
    )
    st.stop()

# ---------------- PREPARE DATA ----------------
data["Age_Group"] = pd.cut(
    data["Age"],
    bins=[0, 25, 35, 45, 100],
    labels=["18–25", "26–35", "36–45", "45+"]
)

total_customers = len(data)
total_conversions = int(data["Converted"].sum())
conversion_rate = data["Converted"].mean() * 100

channel_stats = (
    data.groupby("Marketing_Channel", observed=True)
    .agg(
        Customers=("Converted", "count"),
        Conversions=("Converted", "sum"),
        Conversion_Rate=("Converted", "mean")
    )
    .reset_index()
)

channel_stats["Conversion_Rate"] *= 100

# ---------------- HEADER ----------------
st.title("Customer Acquisition Intelligence")
st.caption("Understand customers. Evaluate channels. Predict conversions.")

# ================= OVERVIEW =================
if page == "Overview":

    st.subheader("Business Overview")

    c1, c2, c3 = st.columns(3)

    c1.metric("Total Customers", f"{total_customers:,}")
    c2.metric("Total Conversions", f"{total_conversions:,}")
    c3.metric("Conversion Rate", f"{conversion_rate:.1f}%")

    st.divider()

    left, right = st.columns(2)

    with left:
        st.subheader("Customer Conversion Split")
        conversion_split = data["Converted"].value_counts().rename(
            index={0: "Not Converted", 1: "Converted"}
        ).reset_index()
        conversion_split.columns = ["Outcome", "Customers"]

        fig = px.pie(
            conversion_split,
            names="Outcome",
            values="Customers",
            hole=0.55,
            title="Conversion Distribution"
        )
        st.plotly_chart(fig, use_container_width=True)

    with right:
        st.subheader("Channel Performance")
        fig = px.bar(
            channel_stats,
            x="Marketing_Channel",
            y="Conversion_Rate",
            text_auto=".1f",
            title="Conversion Rate by Channel",
            labels={
                "Marketing_Channel": "Marketing Channel",
                "Conversion_Rate": "Conversion Rate (%)"
            }
        )
        st.plotly_chart(fig, use_container_width=True)

# ================= MARKETING PERFORMANCE =================
elif page == "Marketing Performance":

    st.subheader("Marketing Channel Analysis")

    fig = px.bar(
        channel_stats,
        x="Marketing_Channel",
        y="Customers",
        color="Marketing_Channel",
        title="Customer Acquisition by Channel",
        labels={"Customers": "Number of Customers"}
    )
    st.plotly_chart(fig, use_container_width=True)

    fig = px.bar(
        channel_stats,
        x="Marketing_Channel",
        y="Conversion_Rate",
        color="Marketing_Channel",
        text_auto=".1f",
        title="Conversion Rate Comparison",
        labels={"Conversion_Rate": "Conversion Rate (%)"}
    )
    st.plotly_chart(fig, use_container_width=True)

    st.dataframe(
        channel_stats.style.format({
            "Conversion_Rate": "{:.2f}%"
        }),
        use_container_width=True,
        hide_index=True
    )

# ================= CUSTOMER INSIGHTS =================
elif page == "Customer Insights":

    st.subheader("Understanding Customer Behaviour")

    left, right = st.columns(2)

    with left:
        age_stats = (
            data.groupby("Age_Group", observed=True)["Converted"]
            .mean()
            .mul(100)
            .reset_index()
        )

        fig = px.bar(
            age_stats,
            x="Age_Group",
            y="Converted",
            title="Conversion Rate by Age Group",
            labels={"Converted": "Conversion Rate (%)"}
        )
        st.plotly_chart(fig, use_container_width=True)

    with right:
        fig = px.scatter(
            data,
            x="Website_Visits",
            y="Previous_Purchases",
            color="Converted",
            title="Website Visits vs Previous Purchases",
            labels={
                "Website_Visits": "Website Visits",
                "Previous_Purchases": "Previous Purchases",
                "Converted": "Converted"
            }
        )
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Customer Dataset")
    st.dataframe(data.head(20), use_container_width=True)

# ================= AI PREDICTION =================
elif page == "AI Prediction":

    st.subheader("Predict Customer Purchase Probability")
    st.write("Enter customer details to estimate the likelihood of conversion.")

    col1, col2 = st.columns(2)

    with col1:
        age = st.slider("Customer Age", 18, 65, 27)
        visits = st.slider("Website Visits", 0, 30, 10)
        purchases = st.slider("Previous Purchases", 0, 10, 2)

    with col2:
        clicks = st.slider("Ad Clicks", 0, 20, 5)
        channel = st.selectbox(
            "Marketing Channel",
            ["Instagram", "Google", "Facebook"]
        )

    if st.button("Predict Purchase", type="primary"):
        customer = pd.DataFrame([{
            "Age": age,
            "Website_Visits": visits,
            "Previous_Purchases": purchases,
            "Marketing_Channel": channel,
            "Ad_Clicks": clicks
        }])

        probability = model.predict_proba(customer)[0][1] * 100

        st.divider()
        st.subheader("Prediction Result")

        st.metric("Purchase Probability", f"{probability:.1f}%")

        if probability >= 70:
            st.success("High likelihood of conversion")
        elif probability >= 40:
            st.warning("Moderate likelihood of conversion")
        else:
            st.error("Low likelihood of conversion")

        st.progress(int(probability))

# ================= AI RECOMMENDATIONS =================
elif page == "AI Recommendations":

    st.subheader("Marketing Intelligence & Recommendations")

    best = channel_stats.loc[
        channel_stats["Conversion_Rate"].idxmax()
    ]

    worst = channel_stats.loc[
        channel_stats["Conversion_Rate"].idxmin()
    ]

    st.success(
        f"Best-performing channel: {best['Marketing_Channel']} "
        f"({best['Conversion_Rate']:.1f}% conversion rate)"
    )

    st.warning(
        f"Weakest-performing channel: {worst['Marketing_Channel']} "
        f"({worst['Conversion_Rate']:.1f}% conversion rate)"
    )

    st.markdown("### Suggested Actions")

    st.write(
        f"1. Study the campaigns and customer characteristics "
        f"associated with {best['Marketing_Channel']}."
    )

    st.write(
        f"2. Review the targeting and messaging used on "
        f"{worst['Marketing_Channel']}."
    )

    st.write(
        "3. Use the prediction tool to identify individual customers "
        "with a higher likelihood of converting."
    )

    st.caption(
        "These recommendations are based on observed conversion rates "
        "in the synthetic dataset. Marketing spend and profitability "
        "are not included."
    )

st.sidebar.divider()
st.sidebar.caption("Classroom Demonstration | Synthetic Data")
