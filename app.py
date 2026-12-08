import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from bayes_network import predict_diseases, DISEASES, SYMPTOMS, RISK_FACTORS, explain_model

st.set_page_config(page_title="Bayesian Disease Predictor", page_icon="🩺", layout="wide")

st.title("🩺 Disease Prediction Using a Bayesian Network")
st.caption("Artificial Intelligence — Group 5 Project")
st.info(
    "Educational prototype only. The probabilities are illustrative model outputs, "
    "not medically validated estimates or a diagnosis. Consult a qualified healthcare professional."
)

with st.sidebar:
    st.header("Patient information")
    age = st.number_input("Age", min_value=1, max_value=110, value=22)
    st.caption("Age is collected for the project interface; this demo model does not use it.")
    st.subheader("Risk factors")
    risks = {key: st.checkbox(label, key=f"risk_{key}") for key, label in RISK_FACTORS.items()}

st.subheader("Select observed symptoms")
st.write("Tick the symptoms currently observed. Leave unobserved symptoms unticked.")
cols = st.columns(3)
symptoms = {}
for i, (key, label) in enumerate(SYMPTOMS.items()):
    with cols[i % 3]:
        symptoms[key] = st.checkbox(label, key=f"symptom_{key}")

if st.button("Predict disease probabilities", type="primary", use_container_width=True):
    if not any(symptoms.values()) and not any(risks.values()):
        st.warning("Select at least one symptom or risk factor to run the prediction.")
    else:
        results = predict_diseases(symptoms, risks)
        st.subheader("Prediction results")
        top = results[0]
        st.metric("Most likely condition in this demo model", top["disease"], f'{top["probability"]:.1f}%')
        chart_df = pd.DataFrame(results).sort_values("probability", ascending=True)
        fig, ax = plt.subplots(figsize=(9, 4))
        ax.barh(chart_df["disease"], chart_df["probability"])
        ax.set_xlabel("Posterior probability (%)")
        ax.set_xlim(0, 100)
        ax.set_title("Bayesian posterior probabilities")
        st.pyplot(fig, use_container_width=True)
        st.dataframe(
            pd.DataFrame(results).rename(columns={"disease": "Condition", "probability": "Probability (%)"}),
            hide_index=True, use_container_width=True
        )
        st.caption(
            "These scores are normalized across the conditions included in this small demonstration model. "
            "They are not real-world prevalence estimates."
        )
        with st.expander("How did the model reason?"):
            st.write(explain_model(symptoms, risks, results))
        st.warning(
            "If symptoms are severe, rapidly worsening, or include difficulty breathing, confusion, "
            "fainting, severe dehydration, or persistent high fever, seek urgent medical care."
        )

with st.expander("About the Bayesian Network"):
    st.markdown("""
    **Network structure:** Risk factors → Disease nodes → Symptom nodes.

    The model starts with illustrative prior probabilities for each condition. Selected risk factors
    adjust those priors. It then updates the odds using the likelihood of the selected symptoms
    under each disease and normalizes the scores to produce posterior probabilities.

    This is a compact teaching implementation of Bayesian reasoning. The conditional probabilities
    are hand-authored for demonstration and are not trained on patient records.
    """)
    st.code(explain_model({}, {}, []), language="text")

st.divider()
st.caption("Group 5 • Artificial Intelligence • Bayesian Network Demonstration")
