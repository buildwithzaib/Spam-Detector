
import streamlit as st
import joblib
from datetime import datetime


# =================================
# 1. PAGE CONFIGURATION
# =================================

st.set_page_config(
    page_title="Spam Detector",
    page_icon="🛡️",
    layout="centered"
)


# =================================
# 2. CUSTOM PAGE STYLING
# =================================

st.markdown("""
<style>

.stApp {
    background-color: #F4F7FC;
}

.block-container {
    max-width: 850px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

h1, h2, h3 {
    color: #172554;
}

.stTextArea textarea {
    background-color: white;
    border-radius: 12px;
}

.stFormSubmitButton button {
    background-color: #2563EB;
    color: white;
    border-radius: 10px;
    border: none;
    height: 48px;
    font-weight: 600;
}

.stFormSubmitButton button:hover {
    background-color: #1D4ED8;
    color: white;
}

</style>
""", unsafe_allow_html=True)


# =================================
# 3. LOAD TRAINED MODEL
# =================================

@st.cache_resource
def load_model():

    model = joblib.load("models/spam_model.pkl")

    vectorizer = joblib.load("models/vectorizer.pkl")

    return model, vectorizer


model, vectorizer = load_model()


# =================================
# 4. SESSION STATE
# =================================

if "history" not in st.session_state:
    st.session_state.history = []

if "last_result" not in st.session_state:
    st.session_state.last_result = None


# =================================
# 5. HEADER
# =================================

st.title("🛡️ Spam Detector")

st.subheader("Intelligent SMS Classification")

st.caption(
    "An SMS classification application powered by Machine Learning."
)

st.divider()


# =================================
# 6. SMS ANALYSIS SECTION
# =================================

st.header("📩 Analyze Your SMS Message")

st.write(
    "Enter any SMS message below. "
    "Our Machine Learning model will identify "
    "whether it is Spam or Ham."
)


with st.form("sms_form"):

    user_message = st.text_area(
        "Your SMS Message",
        placeholder="Example: Congratulations! You have won a free prize...",
        height=150
    )

    check_button = st.form_submit_button(
        "🔍 Analyze Message",
        use_container_width=True
    )


# =================================
# 7. PREDICTION
# =================================

if check_button:

    if user_message.strip():

        # Convert message into numerical features
        message_vector = vectorizer.transform(
            [user_message]
        )

        # Predict Spam or Ham
        prediction = model.predict(
            message_vector
        )[0]

        # Get prediction probabilities
        probabilities = model.predict_proba(
            message_vector
        )[0]

        # Match probabilities with class labels
        probability_dict = dict(
            zip(model.classes_, probabilities)
        )

        spam_probability = (
            probability_dict["spam"] * 100
        )

        ham_probability = (
            probability_dict["ham"] * 100
        )

        confidence = (
            probability_dict[prediction] * 100
        )

        # Store result
        history_item = {
            "message": user_message,
            "prediction": prediction,
            "confidence": confidence,
            "spam_probability": spam_probability,
            "ham_probability": ham_probability,
            "time": datetime.now().strftime(
                "%d-%m-%Y %I:%M:%S %p"
            )
        }

        # Save latest result
        st.session_state.last_result = history_item

        # Save in history
        st.session_state.history.insert(
            0, history_item
        )

    else:

        st.warning(
            "Please enter an SMS message before analyzing."
        )


# =================================
# 8. DISPLAY PREDICTION RESULT
# =================================

if st.session_state.last_result:

    result = st.session_state.last_result

    st.divider()

    st.header("📊 Analysis Result")

    if result["prediction"] == "spam":

        st.error(
            "⚠️ Spam Message Detected! "
            "Be careful before responding or clicking links."
        )

    else:

        st.success(
            "✅ This Message is Ham (Not Spam)."
        )

    st.write("**Analyzed SMS:**")

    st.info(result["message"])

    # Confidence score
    st.subheader("🎯 Model Confidence")

    st.metric(
        label="Prediction Confidence",
        value=f"{result['confidence']:.2f}%"
    )

    # Spam and Ham probabilities
    st.subheader("Probability Breakdown")

    col1, col2 = st.columns(2)

    with col1:

        st.write("🚨 **Spam Probability**")

        st.progress(
            result["spam_probability"] / 100
        )

        st.write(
            f"{result['spam_probability']:.2f}%"
        )

    with col2:

        st.write("✅ **Ham Probability**")

        st.progress(
            result["ham_probability"] / 100
        )

        st.write(
            f"{result['ham_probability']:.2f}%"
        )


# =================================
# 9. PREDICTION HISTORY
# =================================

st.divider()

st.header("🕘 Prediction History")

total_messages = len(st.session_state.history)

st.write(
    f"Total Messages Analyzed: **{total_messages}**"
)


if st.session_state.history:

    if st.button(
        "🗑️ Clear History",
        use_container_width=True
    ):

        st.session_state.history = []

        st.session_state.last_result = None

        st.rerun()

    for index, item in enumerate(
        st.session_state.history
    ):

        if item["prediction"] == "spam":

            history_label = "🚨 SPAM"

        else:

            history_label = "✅ HAM"

        with st.expander(
            f"{history_label} | {item['time']} | "
            f"{item['confidence']:.2f}%"
        ):

            st.write("**SMS Message:**")

            st.write(item["message"])

            st.write(
                f"**Prediction:** "
                f"{item['prediction'].upper()}"
            )

            st.write(
                f"**Confidence:** "
                f"{item['confidence']:.2f}%"
            )

            st.write(
                f"**Spam Probability:** "
                f"{item['spam_probability']:.2f}%"
            )

            st.write(
                f"**Ham Probability:** "
                f"{item['ham_probability']:.2f}%"
            )

else:

    st.info(
        "No prediction history yet. "
        "Analyze your first SMS message!"
    )


# =================================
# 10. FOOTER
# =================================

st.divider()

st.caption(
    "🛡️ Spam Detector | Built with Python, "
    "Streamlit and Machine Learning"
)

st.caption(
    "SMS Spam Detection Project"
)
