import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Construction Delay Risk Checker", page_icon="🏗️")


@st.cache_resource
def load_model():
    return joblib.load("delay_model.pkl")


package = load_model()
model = package["model"]
columns = package["columns"]
threshold = package["threshold"]

FRIENDLY_NAMES = {
    "change_orders": "Number of change orders",
    "contractor_rating": "Contractor rating",
    "design_complete_pct": "Design completion at start",
    "manpower_shortage": "Manpower shortage",
    "material_import_pct": "Share of imported materials",
    "summer_start": "Starting in summer",
    "budget_m": "Project budget",
    "planned_months": "Planned duration",
}

# ---------- Page header ----------
st.title("🏗️ Construction Delay Risk Checker")
st.write("Enter the project details below to estimate the risk of delay before construction starts.")

# ---------- Input form ----------
col1, col2 = st.columns(2)

with col1:
    project_type = st.selectbox("Project type", ["Residential", "Commercial", "Hospital", "Industrial", "Infrastructure"])
    location = st.selectbox("Location", ["Riyadh", "Jeddah", "Dammam", "NEOM", "Dubai"])
    budget_m = st.number_input("Budget (million SAR)", min_value=1.0, max_value=1000.0, value=50.0, step=5.0)
    planned_months = st.number_input("Planned duration (months)", min_value=6, max_value=60, value=18)
    change_orders = st.number_input("Expected change orders", min_value=0, max_value=20, value=3)

with col2:
    contractor_rating = st.slider("Contractor rating (1 = poor, 5 = excellent)", 1, 5, 3)
    design_complete_pct = st.slider("Design completion at construction start (%)", 40, 100, 70)
    material_import_pct = st.slider("Imported materials (%)", 10, 90, 50)
    summer_start = st.checkbox("Construction starts in summer")
    manpower_shortage = st.checkbox("Manpower shortage expected")

# ---------- Prediction ----------
if st.button("🔍 Check delay risk", type="primary", use_container_width=True):
    project = {
        "project_type": project_type,
        "location": location,
        "budget_m": budget_m,
        "contractor_rating": contractor_rating,
        "design_complete_pct": design_complete_pct,
        "summer_start": int(summer_start),
        "material_import_pct": material_import_pct,
        "manpower_shortage": int(manpower_shortage),
        "planned_months": planned_months,
        "change_orders": change_orders,
    }

    project_df = pd.DataFrame([project])
    encoded = pd.get_dummies(project_df, dtype=int).reindex(columns=columns, fill_value=0)
    risk = model.predict_proba(encoded)[0, 1]

    st.divider()
    if risk >= 0.70:
        st.error(f"### 🔴 High delay risk: {risk:.0%}")
    elif risk >= threshold:
        st.warning(f"### 🟠 Moderate delay risk: {risk:.0%}")
    else:
        st.success(f"### 🟢 Low delay risk: {risk:.0%}")
    st.progress(float(risk))

    # Which factors push THIS project's risk up the most?
    scaled = model.named_steps["standardscaler"].transform(encoded)[0]
    weights = model.named_steps["logisticregression"].coef_[0]
    contributions = pd.Series(scaled * weights, index=columns)
    row = encoded.iloc[0]
    is_active = [not c.startswith(("project_type_", "location_")) or row[c] == 1 for c in columns]
    active = contributions[is_active]
    drivers = active[active > 0].sort_values(ascending=False).head(3)

    if len(drivers) > 0:
        st.subheader("Main risk drivers for this project")
        for name in drivers.index:
            label = FRIENDLY_NAMES.get(name, name.replace("project_type_", "Project type: ").replace("location_", "Location: "))
            st.write(f"• {label}")

    st.caption(
        f"Projects with a risk of {threshold:.0%} or more are flagged as likely to be delayed. "
        "This model was trained on synthetic data and is a learning prototype, not a decision tool."
    )