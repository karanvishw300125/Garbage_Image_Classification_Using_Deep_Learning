import streamlit as st
from PIL import Image
from pathlib import Path

from src.predict import predict_image, load_class_names

# Page configuration
st.set_page_config(
    page_title="RecycleVision",
    page_icon="♻️",
    layout="wide"
)

# Custom styling
st.markdown("""
<style>
.main-title {
    font-size: 42px;
    font-weight: 700;
    text-align: center;
    color: #16A34A;
}
.subtitle {
    text-align: center;
    font-size: 17px;
    color: #888888;
}
.result-card {
    padding: 20px;
    border-radius: 12px;
    background-color: rgba(22, 163, 74, 0.10);
    text-align: center;
}
</style>
""", unsafe_allow_html=True)

# Header
st.markdown(
    '<div class="main-title">♻️ RecycleVision</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">AI-Powered Garbage Image Classification</div>',
    unsafe_allow_html=True
)

st.write("")
st.write("Upload a garbage image and let AI identify its category.")

# Sidebar
st.sidebar.title("About RecycleVision")
st.sidebar.write(
    "RecycleVision uses Deep Learning and Transfer Learning "
    "to classify waste images into six categories."
)

st.sidebar.markdown("""
**Technology Used**
- Python
- TensorFlow / Keras
- CNN
- MobileNetV2
- Streamlit
""")

st.sidebar.markdown("---")
st.sidebar.write("Best Model: MobileNetV2 Fine-Tuned")
st.sidebar.write("Test Accuracy: 86.84%")

# Image upload
uploaded_file = st.file_uploader(
    "Upload Garbage Image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Uploaded Image")
        st.image(image, use_container_width=True)

    with col2:
        st.subheader("Prediction Result")

        if st.button("Classify Waste", type="primary"):

            with st.spinner("Analyzing image..."):

                try:
                    results = predict_image(uploaded_file)

                    if results:
                        best_result = results[0]

                        st.success("Classification Completed!")

                        st.markdown(
                            f"""
                            <div class="result-card">
                                <h2>{best_result['class'].title()}</h2>
                                <h3>{best_result['confidence']:.2f}% Confidence</h3>
                            </div>
                            """,
                            unsafe_allow_html=True
                        )

                        st.write("")
                        st.subheader("Top 3 Predictions")

                        for result in results:
                            st.write(
                                f"**{result['class'].title()}**"
                            )
                            st.progress(
                                min(result["confidence"] / 100, 1.0)
                            )
                            st.caption(
                                f"{result['confidence']:.2f}%"
                            )

                except Exception as e:
                    st.error(f"Prediction failed: {e}")

else:
    st.info("Please upload an image to get started.")

# Footer
st.markdown("---")
st.markdown(
    "<center>RecycleVision | Garbage Classification Using Deep Learning</center>",
    unsafe_allow_html=True
)