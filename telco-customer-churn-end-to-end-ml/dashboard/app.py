import sys
from pathlib import Path

import pandas as pd
import streamlit as st

# =========================================================
# PATH SETUP
# =========================================================
BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(BASE_DIR))

from src.config import RAW_DATA_FILE, FEATURE_IMPORTANCE_FILE
from src.data_loader import load_raw_data
from src.inference import (
    load_model_and_metadata,
    predict_from_raw_dataframe,
    sample_random_customers,
    select_rows_by_index,
    select_rows_by_range,
    generate_risk_drivers,
    generate_retention_recommendations,
    get_local_shap_explanations,
)

# =========================================================
# PAGE CONFIG
# =========================================================
st.set_page_config(
    page_title="Telco Churn Dashboard",
    page_icon="📉",
    layout="wide",
    initial_sidebar_state="expanded",
)

# =========================================================
# LOAD RESOURCES
# =========================================================
@st.cache_resource
def get_model_and_metadata():
    model, metadata = load_model_and_metadata()
    return model, metadata


@st.cache_data
def get_raw_data():
    return load_raw_data(RAW_DATA_FILE)


@st.cache_data
def get_feature_importance():
    if FEATURE_IMPORTANCE_FILE.exists():
        return pd.read_csv(FEATURE_IMPORTANCE_FILE)
    return pd.DataFrame()


model, metadata = get_model_and_metadata()
raw_df = get_raw_data()
feature_importance_df = get_feature_importance()

# =========================================================
# HELPERS
# =========================================================
def highlight_risk(val):
    if val == "high":
        return "background-color: #ffcccc; color: #900;"
    if val == "medium":
        return "background-color: #fff1cc; color: #8a6d00;"
    if val == "low":
        return "background-color: #d9f2d9; color: #126b12;"
    return ""


def show_summary_metrics(scored_df: pd.DataFrame):
    total_customers = len(scored_df)
    avg_prob = scored_df["churn_probability"].mean() if total_customers > 0 else 0
    high_count = (scored_df["churn_risk_segment"] == "high").sum()
    medium_count = (scored_df["churn_risk_segment"] == "medium").sum()
    low_count = (scored_df["churn_risk_segment"] == "low").sum()
    predicted_churn = (scored_df["churn_prediction"] == 1).sum()

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Selected Customers", total_customers)
    c2.metric("Avg Churn Probability", f"{avg_prob:.2%}")
    c3.metric("Predicted Churn", predicted_churn)
    c4.metric("High Risk", high_count)
    c5.metric("Low / Medium", low_count + medium_count)


def show_segment_distribution(scored_df: pd.DataFrame):
    if scored_df.empty:
        return

    segment_summary = (
        scored_df["churn_risk_segment"]
        .value_counts(dropna=False)
        .rename_axis("risk_segment")
        .reset_index(name="customer_count")
    )

    st.subheader("Risk Segment Distribution")
    st.dataframe(segment_summary, use_container_width=True)
    st.bar_chart(segment_summary.set_index("risk_segment"))


def show_top_risky_customers(scored_df: pd.DataFrame, top_n: int = 10):
    if scored_df.empty:
        return

    st.subheader(f"Top {min(top_n, len(scored_df))} Riski En Yüksek Müşteri")
    top_df = scored_df.sort_values(by="churn_probability", ascending=False).head(top_n)

    display_cols = [
        "gender",
        "partner",
        "dependents",
        "tenure_months",
        "contract",
        "internet_service",
        "payment_method",
        "monthly_charges",
        "total_charges",
        "churn_probability",
        "churn_prediction",
        "churn_risk_segment",
    ]
    existing_cols = [col for col in display_cols if col in top_df.columns]

    st.dataframe(
        top_df[existing_cols].style.map(highlight_risk, subset=["churn_risk_segment"]),
        use_container_width=True,
    )


def apply_segment_filter(scored_df: pd.DataFrame, selected_segments: list):
    if not selected_segments:
        return scored_df
    return scored_df[scored_df["churn_risk_segment"].isin(selected_segments)].copy()


def score_and_enrich(df_selected: pd.DataFrame) -> pd.DataFrame:
    scored_df = predict_from_raw_dataframe(
        df_raw=df_selected,
        model=model,
        metadata=metadata,
    )
    scored_df = generate_risk_drivers(scored_df)
    scored_df = generate_retention_recommendations(scored_df)
    return scored_df


def show_scored_table(scored_df: pd.DataFrame, title: str = "Scored Customers"):
    st.subheader(title)
    st.dataframe(
        scored_df.style.map(highlight_risk, subset=["churn_risk_segment"]),
        use_container_width=True,
    )


def show_download_button(scored_df: pd.DataFrame, file_name: str):
    csv_data = scored_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download as CSV",
        data=csv_data,
        file_name=file_name,
        mime="text/csv",
    )


def show_recommendation_cards(scored_df: pd.DataFrame, max_cards: int = 5):
    if scored_df.empty:
        return

    st.subheader("Priority Retention Actions")

    top_df = scored_df.sort_values(by="churn_probability", ascending=False).head(max_cards)

    for i, (_, row) in enumerate(top_df.iterrows(), start=1):
        risk = row.get("churn_risk_segment", "unknown")
        prob = row.get("churn_probability", 0)
        primary_action = row.get("primary_action", "No action available")
        risk_drivers = row.get("risk_drivers", "No drivers available")
        priority = row.get("recommendation_priority", "N/A")
        full_rec = row.get("retention_recommendation", "No recommendation")

        if isinstance(priority, str):
            priority_main = priority.split("|")[0].strip()
        else:
            priority_main = "N/A"

        with st.container():
            st.markdown(
                f"""
### Customer {i}

**Risk Segment:** `{risk.upper()}`  
**Churn Probability:** `{prob:.2%}`  

**Primary Action (Priority: {priority_main}):**  
{primary_action}

**Risk Drivers:**  
{risk_drivers}

**Detailed Recommendation:**  
{full_rec}
"""
            )
            st.markdown("---")


def show_explanation_panel(scored_df: pd.DataFrame, source_df: pd.DataFrame):
    if scored_df.empty or source_df.empty:
        return

    st.subheader("Prediction Explanation Panel")

    selected_idx = st.selectbox(
        "Select a customer to inspect",
        options=list(range(len(scored_df))),
        format_func=lambda x: f"Customer #{x}",
    )

    selected_raw = source_df.iloc[[selected_idx]].copy()
    selected_scored = scored_df.iloc[[selected_idx]].copy()

    explanation_df = get_local_shap_explanations(
        df_raw=selected_raw,
        model=model,
        metadata=metadata,
        top_n=8,
    )

    c1, c2, c3 = st.columns(3)
    c1.metric("Churn Probability", f"{selected_scored['churn_probability'].iloc[0]:.2%}")
    c2.metric(
        "Prediction",
        "Churn" if selected_scored["churn_prediction"].iloc[0] == 1 else "No Churn",
    )
    c3.metric("Risk Segment", selected_scored["churn_risk_segment"].iloc[0].upper())

    st.markdown("### Why did the model predict this?")
    st.write("**Top contributing features:**", explanation_df["top_features"].iloc[0])
    st.write(
        "**Positive drivers (increase churn risk):**",
        explanation_df["positive_drivers"].iloc[0],
    )
    st.write(
        "**Negative drivers (decrease churn risk):**",
        explanation_df["negative_drivers"].iloc[0],
    )

    if "risk_drivers" in selected_scored.columns:
        st.markdown("### Rule-based Risk Drivers")
        st.write(selected_scored["risk_drivers"].iloc[0])

    if "primary_action" in selected_scored.columns:
        st.markdown("### Recommended Action")
        st.write(selected_scored["primary_action"].iloc[0])

    if "retention_recommendation" in selected_scored.columns:
        st.markdown("### Detailed Recommendation")
        st.write(selected_scored["retention_recommendation"].iloc[0])


# =========================================================
# HEADER
# =========================================================
st.title("📉 Telco Customer Churn Risk Dashboard")
st.markdown(
    """
Bu panel ile:
- veri setinden müşteri seçebilir,
- churn risk skorlarını görebilir,
- segment bazlı dağılım inceleyebilir,
- yüksek riskli müşteriler için retention önerileri alabilirsin.
"""
)

# =========================================================
# SIDEBAR
# =========================================================
st.sidebar.header("Navigation")
page = st.sidebar.radio(
    "Select Section",
    [
        "Overview",
        "Select by Row Index",
        "Select by Row Range",
        "Random Sample Scoring",
        "Retention Recommendations",
        "Model Insights",
    ],
)

st.sidebar.markdown("---")
st.sidebar.write("Model Type:", metadata.get("model_type", "CatBoostClassifier"))
st.sidebar.write("Threshold:", metadata.get("final_threshold", 0.60))
st.sidebar.write("Raw Dataset Shape:", raw_df.shape)

# =========================================================
# PAGE: OVERVIEW
# =========================================================
if page == "Overview":
    st.subheader("Dataset Overview")

    c1, c2, c3 = st.columns(3)
    c1.metric("Rows", raw_df.shape[0])
    c2.metric("Columns", raw_df.shape[1])
    c3.metric("Target", metadata.get("target_column", "churn_value"))

    st.markdown("### Raw Dataset Preview")
    st.dataframe(raw_df.head(10), use_container_width=True)

    st.markdown("### Quick Dataset Statistics")
    overview_df = pd.DataFrame({
        "column": raw_df.columns,
        "dtype": raw_df.dtypes.astype(str).values,
        "missing_count": raw_df.isna().sum().values,
        "unique_count": raw_df.nunique(dropna=False).values,
    })
    st.dataframe(overview_df, use_container_width=True)

# =========================================================
# PAGE: SELECT BY ROW INDEX
# =========================================================
elif page == "Select by Row Index":
    st.subheader("Select Customers by Row Index")
    st.info("Virgülle ayırarak satır indexleri gir. Örnek: 0, 4, 10, 25")

    row_input = st.text_input("Enter row indices", value="0,1,2")

    if st.button("Score Selected Rows"):
        try:
            row_indices = [int(x.strip()) for x in row_input.split(",") if x.strip() != ""]
            selected_df = select_rows_by_index(raw_df, row_indices)

            if selected_df.empty:
                st.warning("Geçerli satır bulunamadı.")
            else:
                scored_df = score_and_enrich(selected_df)

                selected_segments = st.multiselect(
                    "Filter by risk segment",
                    options=["low", "medium", "high"],
                    default=["low", "medium", "high"],
                    key="row_index_filter",
                )
                filtered_df = apply_segment_filter(scored_df, selected_segments)

                show_summary_metrics(filtered_df)
                show_segment_distribution(filtered_df)
                show_top_risky_customers(filtered_df)
                show_scored_table(filtered_df, "Scored Customers")
                show_download_button(filtered_df, "selected_rows_scored.csv")

        except Exception as e:
            st.error(f"Hata oluştu: {e}")

# =========================================================
# PAGE: SELECT BY ROW RANGE
# =========================================================
elif page == "Select by Row Range":
    st.subheader("Select Customers by Row Range")

    c1, c2 = st.columns(2)
    with c1:
        start_idx = st.number_input(
            "Start Index",
            min_value=0,
            max_value=max(len(raw_df) - 1, 0),
            value=0,
            step=1,
        )
    with c2:
        end_idx = st.number_input(
            "End Index",
            min_value=0,
            max_value=max(len(raw_df) - 1, 0),
            value=9,
            step=1,
        )

    if st.button("Score Row Range"):
        try:
            selected_df = select_rows_by_range(raw_df, int(start_idx), int(end_idx))

            if selected_df.empty:
                st.warning("Seçilen aralık boş veya geçersiz.")
            else:
                scored_df = score_and_enrich(selected_df)

                selected_segments = st.multiselect(
                    "Filter by risk segment",
                    options=["low", "medium", "high"],
                    default=["low", "medium", "high"],
                    key="row_range_filter",
                )
                filtered_df = apply_segment_filter(scored_df, selected_segments)

                show_summary_metrics(filtered_df)
                show_segment_distribution(filtered_df)
                show_top_risky_customers(filtered_df)
                show_scored_table(filtered_df, "Scored Customers")
                show_download_button(filtered_df, "row_range_scored.csv")

        except Exception as e:
            st.error(f"Hata oluştu: {e}")

# =========================================================
# PAGE: RANDOM SAMPLE SCORING
# =========================================================
elif page == "Random Sample Scoring":
    st.subheader("Random Sample Scoring")

    c1, c2 = st.columns(2)
    with c1:
        sample_size = st.slider("Number of random customers", 1, 100, 10)
    with c2:
        random_seed = st.number_input("Random seed", min_value=0, value=42, step=1)

    if st.button("Generate and Score Random Sample"):
        try:
            sampled_df = sample_random_customers(raw_df, n=sample_size, random_state=int(random_seed))
            scored_df = score_and_enrich(sampled_df)

            selected_segments = st.multiselect(
                "Filter by risk segment",
                options=["low", "medium", "high"],
                default=["low", "medium", "high"],
                key="random_sample_filter",
            )
            filtered_df = apply_segment_filter(scored_df, selected_segments)

            show_summary_metrics(filtered_df)
            show_segment_distribution(filtered_df)
            show_top_risky_customers(filtered_df)
            show_scored_table(filtered_df, "Random Sample Results")
            show_download_button(filtered_df, "random_sample_scored.csv")

        except Exception as e:
            st.error(f"Hata oluştu: {e}")

# =========================================================
# PAGE: RETENTION RECOMMENDATIONS
# =========================================================
elif page == "Retention Recommendations":
    st.subheader("Retention Recommendations")

    sample_size = st.slider("Sample size for recommendation analysis", 1, 100, 15)

    if st.button("Generate Recommendations"):
        try:
            sampled_df = sample_random_customers(raw_df, n=sample_size, random_state=42)
            scored_df = score_and_enrich(sampled_df)

            selected_segments = st.multiselect(
                "Filter by risk segment",
                options=["medium", "high"],
                default=["high", "medium"],
                key="recommendation_filter",
            )
            filtered_df = apply_segment_filter(scored_df, selected_segments)

            high_risk_df = filtered_df[filtered_df["churn_risk_segment"] == "high"].copy()
            medium_risk_df = filtered_df[filtered_df["churn_risk_segment"] == "medium"].copy()

            st.markdown("### High Risk Customers")
            if high_risk_df.empty:
                st.info("Bu örneklemde high risk müşteri bulunmadı.")
            else:
                high_cols = [
                    "gender",
                    "partner",
                    "dependents",
                    "tenure_months",
                    "contract",
                    "payment_method",
                    "internet_service",
                    "monthly_charges",
                    "churn_probability",
                    "churn_risk_segment",
                    "risk_drivers",
                    "primary_action",
                    "recommendation_priority",
                    "retention_recommendation",
                ]
                high_cols = [col for col in high_cols if col in high_risk_df.columns]
                st.dataframe(
                    high_risk_df[high_cols].style.map(highlight_risk, subset=["churn_risk_segment"]),
                    use_container_width=True,
                )

            st.markdown("### Medium Risk Customers")
            if medium_risk_df.empty:
                st.info("Bu örneklemde medium risk müşteri bulunmadı.")
            else:
                medium_cols = [
                    "gender",
                    "partner",
                    "dependents",
                    "tenure_months",
                    "contract",
                    "payment_method",
                    "internet_service",
                    "monthly_charges",
                    "churn_probability",
                    "churn_risk_segment",
                    "risk_drivers",
                    "primary_action",
                    "recommendation_priority",
                    "retention_recommendation",
                ]
                medium_cols = [col for col in medium_cols if col in medium_risk_df.columns]
                st.dataframe(
                    medium_risk_df[medium_cols].style.map(highlight_risk, subset=["churn_risk_segment"]),
                    use_container_width=True,
                )

            if not filtered_df.empty:
                st.subheader("Recommendation Summary")
                summary_df = (
                    filtered_df["primary_action"]
                    .value_counts()
                    .rename_axis("primary_action")
                    .reset_index(name="count")
                )
                st.dataframe(summary_df, use_container_width=True)
                st.bar_chart(summary_df.set_index("primary_action"))

                show_recommendation_cards(filtered_df, max_cards=5)
                show_explanation_panel(filtered_df, filtered_df)

        except Exception as e:
            st.error(f"Hata oluştu: {e}")

# =========================================================
# PAGE: MODEL INSIGHTS
# =========================================================
elif page == "Model Insights":
    st.subheader("Model Insights")

    st.markdown("### Metadata")
    st.json(metadata)

    if not feature_importance_df.empty:
        st.markdown("### Top Feature Importances")
        st.dataframe(feature_importance_df.head(20), use_container_width=True)
        st.bar_chart(feature_importance_df.head(15).set_index("feature")["importance"])
    else:
        st.info("Feature importance file not found.")

    st.markdown("### Risk Segmentation Logic")
    st.write(
        f"""
        - Low Risk: churn_probability < {metadata["risk_bounds"]["low_max"]}
        - Medium Risk: {metadata["risk_bounds"]["low_max"]} ≤ churn_probability < {metadata["risk_bounds"]["medium_max"]}
        - High Risk: churn_probability ≥ {metadata["risk_bounds"]["medium_max"]}
        """
    )