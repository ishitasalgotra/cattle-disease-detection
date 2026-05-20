import streamlit as st
import pandas as pd
import joblib
from PIL import Image
import tempfile

from yolo.test_yolo import detect_disease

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

    "foot_and_mouth": {
        "recommendation": "Isolate infected cattle and disinfect surrounding areas.",
        "medicine": "Consult veterinarian immediately and provide supportive treatment."
    },

    "lumpy_skin": {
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
    "lumpy_skin": "High",
    "foot_and_mouth": "Critical",
    "anthrax": "Critical",
    "rabies": "Critical"
}

# Critical diseases
critical_diseases = [
    "foot_and_mouth",
    "anthrax",
    "rabies"
]

# Prediction history
if "history" not in st.session_state:
    st.session_state.history = []

# PAGE TITLE
st.title("🐄 Smart Cattle Disease Detection System")

# Sidebar
st.sidebar.title("About Project")

st.sidebar.info("""
AI-powered cattle disease detection system using:

- 🧠 Machine Learning
- 📸 YOLO Computer Vision
""")

st.markdown("""
AI-powered cattle disease detection using:

- 🧠 Machine Learning
- 📸 YOLO Object Detection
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

# # Image preview
# if uploaded_file is not None:

#     st.image(
#         uploaded_file,
#         caption="Uploaded Cattle Image",
#         use_container_width=True
#     )

# Predict button
if st.button("Predict Disease"):

    with st.spinner("Analyzing cattle health..."):

        # -----------------------------------
        # CASE 1 → IMAGE PROVIDED → YOLO CV
        # -----------------------------------
        if uploaded_file is not None:

            # Save uploaded image temporarily
            temp_file = tempfile.NamedTemporaryFile(delete=False,suffix=".jpg")
            temp_file.write(uploaded_file.read())
            temp_file.close()

            # YOLO prediction
            disease_name, confidence, detected_image = detect_disease(
                temp_file.name
            )

            final_prediction = disease_name.replace("_", " ").title()

            st.success(
                f"📸 CV Detected Disease: {final_prediction}"
            )

           
            

            # Show detected image
            st.image(
                detected_image,
                caption=f"Detected Disease: {final_prediction}",
                width=450
                )

        # -----------------------------------
        # CASE 2 → NO IMAGE → ML
        # -----------------------------------
        else:

            # Convert symptoms to dataframe
            input_data = pd.DataFrame([input_dict])

            # ML prediction
            final_prediction = model.predict(input_data)[0]

            st.success(
                f"🧠 ML Predicted Disease: {final_prediction}"
            )

        # -----------------------------------
        # SEVERITY
        # -----------------------------------
        if final_prediction in severity:

            st.error(
                f"⚠ Severity Level: {severity[final_prediction]}"
            )

        # -----------------------------------
        # EMERGENCY ALERT
        # -----------------------------------
        if final_prediction in critical_diseases:

            st.error(
                "🚨 Emergency veterinary attention required!"
            )

        # -----------------------------------
        # RECOMMENDATIONS
        # -----------------------------------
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

            st.info(
                "Consult a veterinarian for further diagnosis."
            )

        # -----------------------------------
        # PREVENTION TIPS
        # -----------------------------------
        st.subheader("🛡 Prevention Tips")

        st.write("""
        - Maintain cattle hygiene
        - Vaccinate regularly
        - Isolate infected cattle
        - Ensure clean water supply
        - Schedule regular veterinary checkups
        """)

        # -----------------------------------
        # HISTORY
        # -----------------------------------
        st.session_state.history.append(
            final_prediction
        )

        st.subheader("📜 Prediction History")

        st.write(
            st.session_state.history
        )

# Footer
st.markdown("---")

st.caption(
    "Developed using Machine Learning and YOLO Computer Vision"
)