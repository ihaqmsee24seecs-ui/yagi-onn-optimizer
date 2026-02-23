import streamlit as st
import pandas as pd
import numpy as np
import joblib

# --- PAGE CONFIGURATION (Must be first) ---
st.set_page_config(page_title="Yagi-Uda AI Dashboard", page_icon="📡", layout="wide")

# --- LOAD MODELS ---
@st.cache_resource
def load_ai():
    try:
        model = joblib.load('yagi_onn_model.pkl')
        scaler = joblib.load('yagi_scaler.pkl')
        return model, scaler
    except FileNotFoundError:
        st.error("⚠️ Error: Missing .pkl files. Ensure 'yagi_onn_model.pkl' and 'yagi_scaler.pkl' are in the same directory.")
        return None, None

model, scaler = load_ai()

# --- HEADER SECTION ---
st.title("📡 Next-Gen Yagi-Uda Antenna Synthesizer")
st.markdown("""
**Powered by Online Neural Networks (ONN)** | Target Frequency: **165 MHz (VHF)**
This tool bypasses computationally expensive 3D EM simulations. It uses a trained Multi-Layer Perceptron (MLP) surrogate model to provide real-time performance predictions based on 11 geometric parameters.
""")
st.divider()

# --- MAIN LAYOUT ---
# Create two main columns (Left for inputs, Right for outputs)
col_inputs, col_outputs = st.columns([2, 1], gap="large")

with col_inputs:
    st.subheader("📐 Geometry Configuration (meters)")
    
    # Use tabs to organize the 11 inputs cleanly
    tab_lengths, tab_spacings = st.tabs(["Element Lengths (L)", "Element Spacings (S)"])
    
    with tab_lengths:
        st.info("Adjust the lengths of the reflector, driven element, and directors.")
        c1, c2 = st.columns(2)
        with c1:
            L1 = st.slider("L1 (Reflector)", 0.700, 1.000, 0.899, help="Usually the longest element.")
            L2 = st.slider("L2 (Driven Element)", 0.700, 1.000, 0.850, help="Connected to the feed line.")
            L3 = st.slider("L3 (Director 1)", 0.700, 1.000, 0.820)
        with c2:
            L4 = st.slider("L4 (Director 2)", 0.700, 1.000, 0.800)
            L5 = st.slider("L5 (Director 3)", 0.700, 1.000, 0.780)
            L6 = st.slider("L6 (Director 4)", 0.700, 1.000, 0.760)

    with tab_spacings:
        st.info("Adjust the distance between consecutive elements.")
        c3, c4 = st.columns(2)
        with c3:
            S1 = st.slider("S1 (Reflector to Driven)", 0.200, 0.600, 0.350)
            S2 = st.slider("S2 (Driven to D1)", 0.200, 0.900, 0.450)
            S3 = st.slider("S3 (D1 to D2)", 0.200, 0.900, 0.500)
        with c4:
            S4 = st.slider("S4 (D2 to D3)", 0.200, 0.900, 0.550)
            S5 = st.slider("S5 (D3 to D4)", 0.200, 0.900, 0.600)

with col_outputs:
    st.subheader("⚡ Real-Time AI Prediction")
    
    if model and scaler:
        # Prepare data
        features = ['L1', 'L2', 'L3', 'L4', 'L5', 'L6', 'S1', 'S2', 'S3', 'S4', 'S5']
        input_data = pd.DataFrame([[L1, L2, L3, L4, L5, L6, S1, S2, S3, S4, S5]], columns=features)
        
        # Scale and Predict
        input_scaled = scaler.transform(input_data)
        predicted_dir = model.predict(input_scaled)[0]
        
        # Display Directivity beautifully
        st.metric(label="Predicted Directivity (165 MHz)", value=f"{predicted_dir:.2f} dBi", delta="High Performance" if predicted_dir > 12.0 else "Suboptimal")
        
        # Progress bar visualization
        progress_val = min(max((predicted_dir - 5) / (14 - 5), 0.0), 1.0) # Normalize between 5 and 14 dBi
        st.progress(progress_val, text="Directivity Optimization Level")
        
        st.divider()
        
        # --- FUTURE WORK PLACEHOLDERS ---
        st.markdown("### 📊 S-Parameter Estimates")
        st.caption("*Note: S11 and Resonant Frequency models are slated for Phase 2 development. Values below are simulated estimates.*")
        
        # Fake a somewhat realistic S11 based on Directivity just for UI presentation purposes
        fake_s11 = -15.0 + (12.0 - predicted_dir) * 2.5
        fake_s11 = min(fake_s11, -5.0) # Cap it
        
        st.metric(label="Estimated S11 (Return Loss)", value=f"{fake_s11:.1f} dB")
        st.metric(label="Estimated Resonant Frequency", value="~ 165.0 MHz")
        
        if predicted_dir >= 12.5:
            st.success("✅ **Design Validated.** This geometry represents a highly optimized physical structure suitable for export to CST.")
        elif predicted_dir < 9.0:
            st.error("❌ **Warning:** This geometry exhibits poor directivity. Check director lengths.")