
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Lagos State Malaria Analytics",
    page_icon="🦟",
    layout="wide"
)

BASE_DIR = Path(__file__).parent

MODEL_PATH = (
    BASE_DIR / "SRC" / "data" / "MODELS"
    / "random_forest_malaria_model.pkl"
)

DATA_PATH = (
    BASE_DIR / "SRC" / "data" / "PROCESSED DATA"
    / "lagos_malaria_climate_master.csv"
)

# Classification thresholds from the training data
LOW_THRESHOLD = 30.315
HIGH_THRESHOLD = 37.695


# ==========================================
# 2. LOAD MODEL AND DATA
# ==========================================

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_data():
    df = pd.read_csv(DATA_PATH)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)
    return df


try:
    model = load_model()
    df = load_data()

except Exception as error:
    st.error(f"Unable to load project resources: {error}")
    st.stop()


required_columns = [
    "date",
    "rainfall_mm",
    "temperature_c",
    "malaria_tests",
    "confirmed_malaria_cases",
    "malaria_positivity_rate"
]

missing_columns = [
    col for col in required_columns if col not in df.columns
]

if missing_columns:
    st.error(f"Dataset is missing columns: {missing_columns}")
    st.stop()


# ==========================================
# 3. HELPER FUNCTIONS
# ==========================================

def classify_prediction(value):

    if value < LOW_THRESHOLD:
        return "LOW"

    elif value <= HIGH_THRESHOLD:
        return "NORMAL"

    else:
        return "HIGH"


def prediction_explanation(category):

    explanations = {
        "LOW": (
            "The estimated malaria test positivity rate is "
            "below the lower quartile of the model's training "
            "reference data."
        ),

        "NORMAL": (
            "The estimated malaria test positivity rate falls "
            "within the middle 50% of the model's training "
            "reference data."
        ),

        "HIGH": (
            "The estimated malaria test positivity rate is "
            "above the upper quartile of the model's training "
            "reference data."
        )
    }

    return explanations[category]


MONTH_ORDER = [
    "January", "February", "March", "April",
    "May", "June", "July", "August",
    "September", "October", "November", "December"
]

df["year"] = df["date"].dt.year
df["month"] = df["date"].dt.month
df["month_name"] = df["date"].dt.month_name()



# ==========================================
# 4. APPLICATION HEADER
# ==========================================

LOGO_PATH = BASE_DIR / "image.png"

header_col1, header_col2 = st.columns([5, 1])

with header_col1:

    st.title("🦟 Lagos State Malaria Analytics Platform")

    st.subheader(
        "Climate-Based Malaria Positivity Prediction "
        "and Historical Analysis"
    )

with header_col2:

    if LOGO_PATH.exists():
        st.image(
            str(LOGO_PATH),
            width=125
        )

st.write("""
Explore historical climate and malaria indicators,
examine seasonal patterns, and generate machine-learning
estimates using rainfall and temperature information.
""")

st.divider()


# ==========================================
# 5. PROJECT SUMMARY
# ==========================================

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric("Study Area", "Lagos State")

with col2:
    st.metric("Study Period", "2015–2024")

with col3:
    st.metric("Observations", f"{len(df):,}")

with col4:
    st.metric("ML Algorithm", "Random Forest")

st.divider()


# ==========================================
# 6. APPLICATION NAVIGATION
# ==========================================

overview_tab, prediction_tab, seasonal_tab, about_tab = st.tabs([
    "📊 Overview Dashboard",
    "🔮 Make a Prediction",
    "🌦️ Seasonal Analysis",
    "ℹ️ About the Model"
])


# ==========================================
# 7. OVERVIEW DASHBOARD
# ==========================================

with overview_tab:

    st.header("Historical Malaria and Climate Dashboard")

    st.write(
        "Explore the historical dataset using the interactive "
        "year filter below."
    )

    available_years = sorted(df["year"].unique().tolist())

    selected_years = st.multiselect(
        "Select year(s) to analyse",
        options=available_years,
        default=available_years
    )

    if not selected_years:

        st.info("Select at least one year to display dashboard results.")

    else:

        filtered_df = df[
            df["year"].isin(selected_years)
        ].copy()

        average_positivity = (
            filtered_df["malaria_positivity_rate"].mean()
        )

        average_rainfall = filtered_df["rainfall_mm"].mean()

        average_temperature = (
            filtered_df["temperature_c"].mean()
        )

        total_tests = filtered_df["malaria_tests"].sum()

        st.subheader("Key Performance Indicators")

        k1, k2, k3, k4 = st.columns(4)

        k1.metric(
            "Average Positivity",
            f"{average_positivity:.2f}%"
        )

        k2.metric(
            "Average Rainfall",
            f"{average_rainfall:.2f} mm"
        )

        k3.metric(
            "Average Temperature",
            f"{average_temperature:.2f} °C"
        )

        k4.metric(
            "Total Malaria Tests",
            f"{total_tests:,.0f}"
        )

        st.divider()

        st.subheader("Monthly Malaria Positivity Trend")

        monthly_trend = (
            filtered_df.groupby("date")[
                "malaria_positivity_rate"
            ].mean().reset_index()
        )

        st.line_chart(
            monthly_trend,
            x="date",
            y="malaria_positivity_rate",
            y_label="Positivity Rate (%)"
        )

        st.subheader("Climate Trends")

        climate_col1, climate_col2 = st.columns(2)

        with climate_col1:

            st.write("Monthly Rainfall")

            rainfall_trend = (
                filtered_df.groupby("date")[
                    "rainfall_mm"
                ].mean().reset_index()
            )

            st.line_chart(
                rainfall_trend,
                x="date",
                y="rainfall_mm",
                y_label="Rainfall (mm)"
            )

        with climate_col2:

            st.write("Monthly Temperature")

            temperature_trend = (
                filtered_df.groupby("date")[
                    "temperature_c"
                ].mean().reset_index()
            )

            st.line_chart(
                temperature_trend,
                x="date",
                y="temperature_c",
                y_label="Temperature (°C)"
            )


# ==========================================
# 8. MALARIA PREDICTION
# ==========================================

with prediction_tab:

    st.header("Generate a Malaria Positivity Estimate")

    st.write("""
    Enter the previous month's rainfall and current month's
    mean temperature. The trained Random Forest model will
    estimate the malaria test positivity rate.
    """)

    with st.form("prediction_form"):

        rainfall = st.number_input(
            "Previous Month Rainfall (mm)",
            min_value=0.0,
            max_value=1000.0,
            value=150.0,
            step=1.0,
            help="Rainfall recorded during the previous month."
        )

        temperature = st.number_input(
            "Current Mean Temperature (°C)",
            min_value=0.0,
            max_value=50.0,
            value=27.0,
            step=0.1,
            help="Mean temperature recorded during the current month."
        )

        submitted = st.form_submit_button(
            "Generate Prediction",
            use_container_width=True
        )

    if submitted:

        input_data = pd.DataFrame(
            [[rainfall, temperature]],
            columns=["rainfall_lag1", "temperature_c"]
        )

        try:

            prediction = float(
                model.predict(input_data)[0]
            )

            category = classify_prediction(prediction)

            st.divider()

            st.subheader("Prediction Results")

            result_col1, result_col2 = st.columns(2)

            with result_col1:

                st.metric(
                    "Estimated Malaria Positivity Rate",
                    f"{prediction:.2f}%"
                )

            with result_col2:

                st.metric(
                    "Model Classification",
                    category
                )

            if category == "LOW":

                st.success(
                    f"LOW: {prediction_explanation(category)}"
                )

            elif category == "NORMAL":

                st.info(
                    f"NORMAL: {prediction_explanation(category)}"
                )

            else:

                st.warning(
                    f"HIGH: {prediction_explanation(category)}"
                )

            st.subheader("Climate Information Used")

            input_col1, input_col2 = st.columns(2)

            with input_col1:

                st.metric(
                    "Previous Month Rainfall",
                    f"{rainfall:.1f} mm"
                )

            with input_col2:

                st.metric(
                    "Current Temperature",
                    f"{temperature:.1f} °C"
                )

            st.caption(
                "The classification boundaries are based on "
                "the 25th and 75th percentiles of the 95-record "
                "training dataset: 30.315% and 37.695%."
            )

            st.info(
                "This estimate represents the predicted percentage "
                "of malaria tests that may be positive. It does not "
                "represent the percentage of the general population "
                "infected with malaria."
            )

        except Exception as error:

            st.error(f"Prediction failed: {error}")


# ==========================================
# 9. SEASONAL ANALYSIS
# ==========================================

with seasonal_tab:

    st.header("Historical Seasonal Malaria Analysis")

    st.write("""
    Examine how malaria test positivity varies across calendar
    months in the historical dataset.
    """)

    seasonal_data = (
        df.groupby("month_name").agg(
            mean_positivity=(
                "malaria_positivity_rate", "mean"
            ),
            mean_rainfall=("rainfall_mm", "mean"),
            mean_temperature=("temperature_c", "mean")
        ).reindex(MONTH_ORDER).reset_index()
    )

    seasonal_data = seasonal_data.rename(
        columns={"index": "month_name"}
    )

    highest_month = seasonal_data.loc[
        seasonal_data["mean_positivity"].idxmax()
    ]

    lowest_month = seasonal_data.loc[
        seasonal_data["mean_positivity"].idxmin()
    ]

    peak_col1, peak_col2 = st.columns(2)

    with peak_col1:

        st.metric(
            "Highest Historical Monthly Average",
            f"{highest_month['mean_positivity']:.2f}%",
            highest_month["month_name"]
        )

    with peak_col2:

        st.metric(
            "Lowest Historical Monthly Average",
            f"{lowest_month['mean_positivity']:.2f}%",
            lowest_month["month_name"]
        )

    st.divider()

    st.subheader("Average Malaria Positivity by Month")

    st.bar_chart(
        seasonal_data,
        x="month_name",
        y="mean_positivity",
        y_label="Mean Positivity (%)"
    )

    st.subheader("Average Monthly Rainfall")

    st.bar_chart(
        seasonal_data,
        x="month_name",
        y="mean_rainfall",
        y_label="Rainfall (mm)"
    )

    st.subheader("Average Monthly Temperature")

    st.line_chart(
        seasonal_data,
        x="month_name",
        y="mean_temperature",
        y_label="Temperature (°C)"
    )

    st.subheader("Seasonal Data Table")

    display_seasonal = seasonal_data.rename(
        columns={
            "month_name": "Month",
            "mean_positivity": "Mean Positivity (%)",
            "mean_rainfall": "Mean Rainfall (mm)",
            "mean_temperature": "Mean Temperature (°C)"
        }
    ).round(2)

    st.dataframe(
        display_seasonal,
        use_container_width=True,
        hide_index=True
    )

    st.warning("""
    Seasonal patterns shown here are calculated from the
    synthetic demonstration malaria dataset. They should not
    be interpreted as verified seasonal transmission peaks
    or real-world malaria outbreak alerts in Lagos State.
    """)


# ==========================================
# 10. ABOUT THE MODEL
# ==========================================

with about_tab:

    st.header("About This Machine Learning Project")

    st.subheader("Project Objective")

    st.write("""
    This project explores the relationship between climate
    variables and malaria test positivity in Lagos State.

    A Random Forest Regression model was developed to estimate
    malaria positivity using two climate predictors.
    """)

    st.subheader("Model Inputs")

    st.markdown("""
    - Previous month's rainfall (`rainfall_lag1`)
    - Current month's mean temperature (`temperature_c`)
    """)

    st.subheader("Prediction Target")

    st.write("""
    The model predicts malaria test positivity rate, calculated
    as the percentage of malaria tests that return positive.

    It does not predict the number of malaria cases, the number
    of malaria tests, or an individual's probability of infection.
    """)

    st.subheader("Classification Method")

    st.write("""
    The LOW, NORMAL and HIGH categories use quartiles from
    the model's 95 training observations (February 2015 to
    December 2022).
    """)

    st.markdown("""
    - LOW: below 30.315%
    - NORMAL: 30.315% to 37.695%
    - HIGH: above 37.695%
    """)

    st.subheader("Data Sources and Limitations")

    st.write("""
    - Rainfall data: CHIRPS.
    - Temperature data: NASA POWER.
    - Malaria outcome data: synthetic demonstration dataset.
    - Study period: January 2015 to December 2024.
    """)

    st.warning("""
    IMPORTANT SCIENTIFIC DISCLAIMER

    This application is a research and machine-learning
    demonstration. The malaria outcome data are synthetic,
    and the model has not been validated against real-world
    malaria surveillance data.

    Its outputs must not be used for clinical decisions,
    public-health interventions, or official outbreak alerts.
    """)

    st.caption(
        "Developed as a Data Science Project under Future Tech Fellowship."
    )


# ==========================================
# 11. FOOTER
# ==========================================

st.divider()

st.caption(
    "Lagos State Malaria Analytics Platform | "
    "Machine Learning Research | Future Tech Fellowship"
)
