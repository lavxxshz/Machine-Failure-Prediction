import streamlit as st
import pandas as pd
import pickle
from pathlib import Path

try:
    from sklearn.ensemble import RandomForestClassifier
except ModuleNotFoundError:
    RandomForestClassifier = None


MODEL_PATH = Path(__file__).resolve().parent / "models" / "machine_failure_model.pkl"
DATA_PATH = Path(__file__).resolve().parent / "data" / "ai4i2020.csv"


@st.cache_resource(show_spinner=False)
def load_model():
    if RandomForestClassifier is None:
        st.error("scikit-learn is not installed in the deployment environment. Please install it before running the app.")
        st.stop()

    if MODEL_PATH.exists():
        try:
            with MODEL_PATH.open("rb") as file:
                return pickle.load(file)
        except Exception:
            st.warning("Saved model could not be loaded. Training a fresh model...")

    df = pd.read_csv(DATA_PATH)
    feature_columns = [
        "Type",
        "Air temperature [K]",
        "Process temperature [K]",
        "Rotational speed [rpm]",
        "Torque [Nm]",
        "Tool wear [min]",
    ]
    target_column = "Machine failure"

    model_df = df[feature_columns + [target_column]].copy()
    type_mapping = {"L": 0, "M": 1, "H": 2}
    model_df["Type"] = model_df["Type"].map(type_mapping)

    model_df = model_df.rename(columns={
        "Air temperature [K]": "Air_Temperature",
        "Process temperature [K]": "Process_Temperature",
        "Rotational speed [rpm]": "Rotational_Speed",
        "Torque [Nm]": "Torque",
        "Tool wear [min]": "Tool_Wear",
    })

    X = model_df.drop(columns=[target_column])
    y = model_df[target_column]

    model = RandomForestClassifier(n_estimators=200, random_state=42)
    model.fit(X, y)

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    with MODEL_PATH.open("wb") as file:
        pickle.dump(model, file)

    return model


model = load_model()


st.set_page_config(
    page_title="Machine Failure Detection",
    page_icon="⚙️",
    layout="centered"
)

st.title(" Machine Failure Detection")
st.write("Predict whether a machine is likely to fail based on sensor values.")

st.divider()
st.sidebar.header("Input Machine Details")

machine_type = st.sidebar.selectbox(
    "Machine Type",
    ["L", "M", "H"]
)

type_mapping = {
    "L": 0,
    "M": 1,
    "H": 2
}

machine_type = type_mapping[machine_type]

air_temp = st.sidebar.number_input(
    "Air Temperature (K)",
    value=300.0
)

process_temp = st.sidebar.number_input(
    "Process Temperature (K)",
    value=310.0
)

rotational_speed = st.sidebar.number_input(
    "Rotational Speed (RPM)",
    value=1500
)

torque = st.sidebar.number_input(
    "Torque (Nm)",
    value=40.0
)

tool_wear = st.sidebar.number_input(
    "Tool Wear (Minutes)",
    value=120
)

if st.button("Predict Machine Failure"):

    input_data = pd.DataFrame({
        "Type":[machine_type],
        "Air_Temperature":[air_temp],
        "Process_Temperature":[process_temp],
        "Rotational_Speed":[rotational_speed],
        "Torque":[torque],
        "Tool_Wear":[tool_wear]
    })

    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)
    confidence = probability.max() * 100
    st.divider()
    if prediction == 1:
        st.error("Machine Failure Predicted")
    else:
        st.success("Machine is Healthy")
    st.metric(
        "Prediction Confidence",
        f"{confidence:.2f}%"
    )
    st.write("Prediction Probabilities")
    st.write(
        pd.DataFrame({

            "Class":[
                "No Failure",
                "Failure"
            ],

            "Probability":[
                probability[0][0],
                probability[0][1]
            ]

        })
    )