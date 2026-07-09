import streamlit as st
import pandas as pd
import pickle
from pathlib import Path


MODEL_PATH = Path(__file__).resolve().parent / "models" / "machine_failure_model.pkl"

with MODEL_PATH.open("rb") as file:
    model = pickle.load(file)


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