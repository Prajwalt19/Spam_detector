import streamlit as st
import requests

# 1. Page Configuration
st.set_page_config(page_title="AI Spam Detector", page_icon="📧")

st.title("📧 Spam Detector")
st.markdown("""
This tool uses a **Multinomial Naive Bayes** model to analyze emails for potential spam. 
Enter the email content below to get an instant classification.
""")

# 2. Input Area
email_text = st.text_area("Email Content:", placeholder="Paste the email body here...", height=200)

# 3. Prediction Logic
if st.button("Analyze Email"):
    if email_text.strip():
        with st.spinner("Analyzing..."):
            try:
                # We send the data to the FastAPI backend we built earlier
                response = requests.post(
                    "http://127.0.0.1:8000/predict", 
                    json={"content": email_text}
                )
                
                if response.status_code == 200:
                    data = response.json()
                    label = data["prediction"]
                    confidence = data["confidence"]
                    
                    # 4. Display Results
                    if label.lower() == "spam":
                        st.error(f"🚨 **Result: SPAM** (Confidence: {confidence})")
                    else:
                        st.success(f"✅ **Result: HAM (Safe)** (Confidence: {confidence})")
                else:
                    st.error("Error: Could not connect to the Prediction API.")
            
            except Exception as e:
                st.error(f"Connection Error: Is the FastAPI server running? ({e})")
    else:
        st.warning("Please enter some text to analyze.")

# Footer info
st.sidebar.info("Model: Naive Bayes + TF-IDF Vectorization")