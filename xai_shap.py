import pandas as pd
import shap
import pickle
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ─────────────────────────────────────────────
# LOAD DATA + MODEL
# ─────────────────────────────────────────────
df = pd.read_csv("data/trips_processed.csv")

X = df.drop("risk_level", axis=1)
y = df["risk_level"]

model = pickle.load(open("models/trips_model.pkl", "rb"))

# SHAP EXPLAINER
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X)

# ─────────────────────────────────────────────
# GLOBAL EXPLANATION (RUNS ON IMPORT)
# ─────────────────────────────────────────────
plt.figure()
shap.summary_plot(shap_values, X, plot_type="bar", show=False)
plt.tight_layout()
plt.savefig("shap_global.png", dpi=100, bbox_inches="tight")
plt.close()

# ─────────────────────────────────────────────
# LOCAL EXPLANATION FUNCTION
# ─────────────────────────────────────────────
def explain_trip(user_input_df):
    sv = explainer.shap_values(user_input_df)

    plt.figure()

    shap.waterfall_plot(
        shap.Explanation(
            values=sv[0][0],
            base_values=explainer.expected_value[0],
            data=user_input_df.iloc[0],
            feature_names=user_input_df.columns.tolist()
        ),
        show=False
    )

    plt.tight_layout()
    plt.savefig("shap_local.png", dpi=100, bbox_inches="tight")
    plt.close()

# ─────────────────────────────────────────────
# COUNTERFACTUAL EXPLANATION
# ─────────────────────────────────────────────
def get_counterfactual(row):

    # NOTE: these thresholds are based on scaled features
    if row["avg_temp"] > 0.7:
        return "Travel in a cooler season (e.g., Autumn or Winter) to reduce temperature-related risk."

    if row["crime_index"] > 0.5:
        return "Choose a destination with a lower crime index to improve safety."

    if row.get("season_Summer", False):
        return "Avoid summer travel to reduce exposure to high-risk conditions."

    if row.get("travel_purpose_Business", False):
        return "Consider adjusting travel timing and stay duration for safer business trips."

    return "Your travel parameters are already relatively optimal. Maintain standard precautions."

