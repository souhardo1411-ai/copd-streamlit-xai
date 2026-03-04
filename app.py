import os
import tempfile
import streamlit as st

from inference import explain_wav_file  # ✅ wrapper that loads cfg+platt+model internally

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

    try:
        with st.spinner("Running model + XAI..."):
            out = explain_wav_file(tmp_path, compute_saliency=compute_saliency)

        # ---- Metrics
        c1, c2, c3 = st.columns(3)
        c1.metric("Prediction", out["label"])
        c2.metric("Top-K Risk (Platt)", f'{out["topk_risk"]:.3f}')
        c3.metric("Threshold", f'{out["threshold"]:.2f}')

        if out.get("borderline", False):
            st.warning("Borderline case: risk is close to threshold.")

        # ---- Extra details (doctor-friendly)
        st.write(
            f"**Windows:** {out['n_windows']} | "
            f"**Top-K used:** {out['k']} | "
            f"**Most suspicious window:** {out['top_window']['start_sec']:.1f}s–{out['top_window']['end_sec']:.1f}s "
            f"(p={out['top_window']['prob']:.3f})"
        )

        # ---- Show explainability images (directly from bytes)
        st.subheader("Explainability Outputs")

        st.image(out["timeline_png"], caption="Risk timeline (Platt-calibrated) — TopK highlighted", use_container_width=True)
        st.image(out["logmel_png"], caption="Top suspicious window — log-mel spectrogram", use_container_width=True)

        if compute_saliency and out["saliency_png"] is not None:
            st.image(out["saliency_png"], caption="Saliency heatmap (gradient)", use_container_width=True)

    except Exception as e:
        st.error("App failed while running inference.")
        st.exception(e)

    finally:
        # cleanup temp wav
        try:
            os.remove(tmp_path)
        except:
            pass
