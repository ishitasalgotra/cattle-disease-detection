import streamlit as st
import pandas as pd
import joblib

from blockchain import Blockchain
from cv.cv_model import predict_image_disease

# Load trained ML model
model = joblib.load("models/symptom_model.pkl")

# Load dataset
df = pd.read_csv("dataset/Training.csv")

# Get symptom columns
symptom_columns = df.columns[:-1]

# Important farmer-friendly symptoms
important_symptoms = [
    "fever",
    "loss_of_appetite",
    "coughing",
    "diarrhoea",
    "salivation",
    "lameness",
    "swelling",
    "weight_loss",
    "ulcers",
    "drooling"
]

# Disease recommendations
disease_info = {

    "anthrax": {
        "recommendation": "Isolate infected cattle immediately and avoid contact.",
        "medicine": "Seek urgent veterinary treatment and disinfect surroundings."
    },

    "blackleg": {
        "recommendation": "Vaccinate nearby cattle and isolate affected animals.",
        "medicine": "Antibiotics under veterinary supervision recommended."
    },

    "bloat": {
        "recommendation": "Avoid overfeeding and monitor digestion carefully.",
        "medicine": "Consult veterinarian immediately for stomach pressure relief."
    },

    "brucellosis": {
        "recommendation": "Separate infected cattle and maintain sanitation.",
        "medicine": "Veterinary diagnosis and long-term management required."
    },

    "calf_scours": {
        "recommendation": "Provide clean water and maintain calf hygiene.",
        "medicine": "Electrolytes and veterinary treatment recommended."
    },

    "coccidiosis": {
        "recommendation": "Maintain dry and clean living conditions.",
        "medicine": "Anticoccidial medication may be required."
    },

    "foot-and-mouth": {
        "recommendation": "Isolate infected cattle and disinfect surrounding areas.",
        "medicine": "Consult veterinarian immediately and provide supportive treatment."
    },

    "lumpy": {
        "recommendation": "Keep infected cattle separated and maintain hygiene.",
        "medicine": "Anti-inflammatory medicines and veterinary supervision recommended."
    },

    "mastitis": {
        "recommendation": "Clean udder regularly and monitor milk quality.",
        "medicine": "Antibiotics may be required under veterinary guidance."
    },

    "rabies": {
        "recommendation": "Avoid handling infected cattle directly.",
        "medicine": "Immediately contact veterinary authorities."
    },

    "healthy": {
        "recommendation": "No major disease symptoms detected.",
        "medicine": "Maintain proper nutrition and regular health checkups."
    }
}

# Severity levels
severity = {
    "healthy": "Low",
    "mastitis": "Medium",
    "lumpy": "High",
    "foot-and-mouth": "Critical",
    "anthrax": "Critical",
    "rabies": "Critical"
}

# Critical diseases
critical_diseases = [
    "foot-and-mouth",
    "anthrax",
    "rabies"
]

# Prediction history
if "history" not in st.session_state:
    st.session_state.history = []

# Blockchain instance
bc = Blockchain()

# PAGE TITLE
st.title("🐄 Smart Cattle Disease Prediction System")

# Sidebar
st.sidebar.title("About Project")

st.sidebar.info("""
AI-powered cattle disease prediction system using:

- 🧠 Machine Learning
- 📸 Computer Vision
- 🔗 Blockchain
""")

st.markdown("""
AI-powered cattle disease prediction using:

- 🧠 Machine Learning
- 📸 Computer Vision
- 🔗 Blockchain
""")

st.subheader("Select Symptoms")

# Create default symptom dictionary
input_dict = {}

for col in symptom_columns:
    input_dict[col] = 0

# Farmer-friendly symptom selection
for symptom in important_symptoms:

    if symptom in symptom_columns:

        choice = st.selectbox(
            symptom.replace("_", " ").title(),
            ["No", "Yes"],
            key=symptom
        )

        value = 1 if choice == "Yes" else 0

        input_dict[symptom] = value

# Image uploader
uploaded_file = st.file_uploader(
    "Upload Cattle Image",
    type=["jpg", "png", "jpeg"]
)

# Image preview
if uploaded_file is not None:

    st.image(
        uploaded_file,
        caption="Uploaded Cattle Image",
        use_container_width=True
    )

# Predict button
if st.button("Predict Disease"):

    with st.spinner("Analyzing cattle health..."):

        # Convert to dataframe
        input_data = pd.DataFrame([input_dict])

        # ML prediction
        symptom_prediction = model.predict(input_data)[0]

        # Final prediction
        if uploaded_file is not None:

            predicted_class, confidence = predict_image_disease(uploaded_file)

            final_prediction = predicted_class

            st.success(
                f"🐄 Final Disease Prediction: {final_prediction}"
            )

            st.write(
                f"Confidence Score: {confidence:.2f}"
            )

            st.progress(float(confidence))

        else:

            final_prediction = symptom_prediction

            st.success(
                f"🐄 Final Disease Prediction: {final_prediction}"
            )

        # Severity
        if final_prediction in severity:

            st.error(
                f"⚠ Severity Level: {severity[final_prediction]}"
            )

        # Emergency alert
        if final_prediction in critical_diseases:

            st.error(
                "🚨 Emergency veterinary attention required!"
            )

        # Recommendations
        st.subheader("💡 Recommendations")

        if final_prediction in disease_info:

            st.write("### Precautions")

            st.info(
                disease_info[final_prediction]["recommendation"]
            )

            st.write("### Suggested Action")

            st.warning(
                disease_info[final_prediction]["medicine"]
            )

        else:

            st.write("### Precautions")

            st.info(
                "Keep the animal isolated and monitor symptoms carefully."
            )

            st.write("### Suggested Action")

            st.warning(
                "Consult a veterinarian for proper diagnosis and treatment."
            )

        # Prevention tips
        st.subheader("🛡 Prevention Tips")

        st.write("""
        - Maintain cattle hygiene
        - Vaccinate regularly
        - Isolate infected cattle
        - Ensure clean water supply
        - Schedule regular veterinary checkups
        """)

        # Store prediction history
        st.session_state.history.append(final_prediction)

        st.subheader("📜 Prediction History")

        st.write(st.session_state.history)

        # Blockchain record
        record = {
            "final_prediction": final_prediction
        }

        # Add to blockchain
        bc.add_block(record)

        st.success(
            "🔗 Prediction securely stored in blockchain"
        )

# Footer
st.markdown("---")

st.caption(
    "Developed using Machine Learning, Computer Vision and Blockchain"
)