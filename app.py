import os
import tempfile
import streamlit as st

from inference import explain_wav  # must exist in inference.py

st.set_page_config(page_title="COPD Audio Screening (XAI)", layout="wide")
st.title("COPD Screening from Lung Sound (WAV) with Explainable Output")

st.markdown("""
Upload a lung-sound **.wav** file.  
The app will compute:
- **Calibrated risk** (Platt)
- **Top-K aggregation**
- **Locked threshold decision**
- **Timeline + log-mel** (and optional saliency)
""")

compute_saliency = st.checkbox("Compute saliency (slow)", value=False)

uploaded = st.file_uploader("Upload WAV file", type=["wav"])

if uploaded is not None:
    # Save upload to a temporary file
    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
        tmp.write(uploaded.read())
        tmp_path = tmp.name

    st.success(f"File received: {uploaded.name}")

    with st.spinner("Running model + XAI..."):
        out = explain_wav(tmp_path, compute_saliency=compute_saliency)

    # Show numbers
    c1, c2, c3 = st.columns(3)
    c1.metric("Prediction", out["label"])
    c2.metric("Top-K Risk (Platt)", f'{out["topk_risk"]:.3f}')
    c3.metric("Threshold", f'{out["threshold"]:.2f}')

    # Borderline hint
    if abs(out["topk_risk"] - out["threshold"]) < 0.03:
        st.warning("Borderline case: risk is close to threshold.")

    # Show generated plots (saved by inference.py into reports/plots/)
    # inference.py currently saves into your PROJECT_DIR/reports/plots in Colab.
    # For Streamlit repo, we assume it saves into ./reports/plots
    st.subheader("Explainability Outputs")
    base = os.path.splitext(os.path.basename(tmp_path))[0]

    # If your inference.py uses the uploaded temp file name, plots will be named with that base.
    # To make it robust, we search the plots folder for latest timeline/logmel/saliency.
    plot_dir = os.path.join("reports", "plots")
    if os.path.exists(plot_dir):
        all_png = sorted(
            [os.path.join(plot_dir, f) for f in os.listdir(plot_dir) if f.endswith(".png")],
            key=lambda p: os.path.getmtime(p),
            reverse=True
        )
        if all_png:
            # Usually timeline and logmel are the newest two
            st.image(all_png[:3], caption=[os.path.basename(p) for p in all_png[:3]])
        else:
            st.info("No plots found in reports/plots yet.")
    else:
        st.info("reports/plots folder not found. Ensure inference.py writes plots there.")

    # cleanup temp wav
    try:
        os.remove(tmp_path)
    except:
        pass