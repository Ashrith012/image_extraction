import os
os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

st.set_page_config(page_title="Smart Image Data Extractor", layout="wide")

# ---------- UI STYLES ----------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;700;900&display=swap');

.mas-title {
    font-family: 'Poppins', sans-serif;
    font-weight: 900;
    font-size: 3.2em;
    background: linear-gradient(90deg, #1E88E5, #00D4FF);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin: 0;
    text-align: center;
}

[data-testid="stSidebar"] {
    border-right: 1px solid rgba(0,0,0,0.08);
}

.ocr-section-title {
    font-family: 'Poppins', sans-serif;
    font-weight: 700;
    font-size: 1.1rem;
    color: #1E88E5;
    margin-bottom: 8px;
}

.ocr-preview-container {
    border: 2px dashed #d1e3ff;
    border-radius: 12px;
    padding: 10px;
    text-align: center;
    margin-bottom: 12px;
}

.ocr-no-text {
    color: #e74c3c;
    font-weight: 600;
    padding: 12px;
    background: #fdf0ed;
    border-radius: 8px;
    text-align: center;
}
</style>
""", unsafe_allow_html=True)

# ---------- SESSION STATE ----------
if "ocr_status" not in st.session_state:
    st.session_state.ocr_status = None
if "ocr_confidences" not in st.session_state:
    st.session_state.ocr_confidences = None
if "ocr_titles" not in st.session_state:
    st.session_state.ocr_titles = []
if "ocr_per_image" not in st.session_state:
    st.session_state.ocr_per_image = None

# ---------- SIDEBAR ----------
with st.sidebar:
    st.markdown("""
        <div style="line-height: 1.1; margin-bottom: 10px;">
            <div style="font-size: 1.6em; font-weight: 800; color: #1E88E5; font-family: 'Poppins', sans-serif;">
                Smart Image Data Extractor
            </div>
        </div>
    """, unsafe_allow_html=True)

    st.divider()

    # ---------- OCR IMAGE EXTRACTION ----------
    st.markdown('<div class="ocr-section-title">🔍 Image OCR Extraction</div>', unsafe_allow_html=True)
    st.caption("Upload one or more images to extract text and display it in a table.")

    ocr_uploaded = st.file_uploader(
        "Upload images for OCR",
        type=["png", "jpg", "jpeg"],
        accept_multiple_files=True,
        key=f"ocr_uploader_{st.session_state.get('ocr_uploader_key', 0)}",
    )

    if ocr_uploaded:
        from ocr_agent import extract_tables_from_image

        per_image_data = []
        all_confidences = []
        all_titles = {}
        any_results = False

        for img_file in ocr_uploaded:
            img_name = img_file.name

            # Show thumbnail preview
            st.markdown('<div class="ocr-preview-container">', unsafe_allow_html=True)
            st.image(img_file, caption=img_name, use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)

            # Extract using PaddleOCR
            with st.spinner(f"🔄 Extracting data from {img_name}…"):
                try:
                    img_file.seek(0)
                    result = extract_tables_from_image(img_file)
                except Exception as e:
                    st.error(f"❌ {img_name}: Extraction failed — {e}")
                    result = {"title": None, "rows": [], "confidences": []}

            title = result.get("title") or img_name
            rows = result.get("rows", [])
            confs = result.get("confidences", [])

            any_results = True
            all_titles[img_name] = title

            if rows:
                # Build DataFrame
                df = pd.DataFrame(rows)
                df.columns = ["Field", "Value"]

                # Build confidence data
                img_confs = [
                    {"text": c["text"], "confidence": c["confidence"], "source": img_name}
                    for c in confs
                ]
                all_confidences.extend(img_confs)

                per_image_data.append({
                    "title": title,
                    "source": img_name,
                    "df": df,
                    "confidences": img_confs,
                })
                st.success(f"✅ {img_name}: {len(rows)} field(s) extracted!")
            else:
                st.warning(f"⚠️ {img_name}: No structured data found.")

        if per_image_data:
            st.session_state.ocr_per_image = per_image_data
            st.session_state.ocr_confidences = all_confidences
            st.session_state.ocr_titles = list(all_titles.values())
            st.session_state.ocr_status = "success"
        elif any_results:
            st.session_state.ocr_status = "no_text"
            st.markdown(
                '<div class="ocr-no-text">No text detected in any image.</div>',
                unsafe_allow_html=True,
            )
        st.session_state.ocr_per_image = per_image_data if per_image_data else None

    # ---------- EXTRACTION CONFIDENCE DISPLAY ----------
    if st.session_state.get("ocr_per_image"):
        st.divider()
        st.markdown('<div class="ocr-section-title">🎯 Extraction Confidence</div>', unsafe_allow_html=True)

        # Confidence legend
        st.markdown(
            '<div style="font-size:0.8rem; margin-bottom:10px; padding:8px 10px; '
            'border-radius:8px; background:rgba(255,255,255,0.05); border:1px solid rgba(255,255,255,0.1);">'
            '<span style="color:#f44336;">🔴 0–50%  Low</span> &nbsp;&nbsp; '
            '<span style="color:#ff9800;">🟡 50–75%  Medium</span> &nbsp;&nbsp; '
            '<span style="color:#4caf50;">🟢 75–100%  High</span>'
            '</div>',
            unsafe_allow_html=True,
        )

        # Overall average across all images
        all_confs = st.session_state.ocr_confidences or []
        if all_confs:
            overall_avg = sum(c["confidence"] for c in all_confs) / len(all_confs)
            st.metric("Overall Average Confidence", f"{overall_avg:.1f}%")

        # Per-image confidence tables
        for img_idx, img_data in enumerate(st.session_state.ocr_per_image, start=1):
            title = img_data["title"]
            confs = img_data["confidences"]
            if not confs:
                continue

            avg_conf = sum(c["confidence"] for c in confs) / len(confs)
            multi = len(st.session_state.ocr_per_image) > 1
            label = f"📄 Image {img_idx}: {title}" if multi else f"📄 {title}"

            st.markdown(
                f'<div style="font-size:0.85rem; font-weight:700; color:#1E88E5; '
                f'margin-top:12px; margin-bottom:4px;">{label}</div>',
                unsafe_allow_html=True,
            )
            st.caption(f"Avg: {avg_conf:.1f}%  •  {len(confs)} fields")

            conf_df = pd.DataFrame([
                {"Field": c["text"], "Confidence (%)": round(c["confidence"], 1)}
                for c in confs
            ])
            st.dataframe(
                conf_df,
                use_container_width=True,
                hide_index=True,
                column_config={
                    "Field": st.column_config.TextColumn(width="large"),
                    "Confidence (%)": st.column_config.ProgressColumn(
                        min_value=0, max_value=100, format="%.1f%%",
                    ),
                },
            )

    if st.sidebar.button("🔄 Clear All"):
        st.session_state.ocr_per_image = None
        st.session_state.ocr_status = None
        st.session_state.ocr_confidences = None
        st.session_state.ocr_titles = []
        st.session_state["ocr_uploader_key"] = st.session_state.get("ocr_uploader_key", 0) + 1
        st.rerun()

# ---------- MAIN CONTENT AREA ----------
st.markdown('<div class="mas-title">Smart Image Data Extractor</div>', unsafe_allow_html=True)

st.markdown("""
<div style="text-align: center; margin: 10px 0 25px 0;">
    <span style="font-family: 'Poppins', sans-serif; font-size: 1.2rem; font-weight: 600; color: #555;">
        📋 Extracted Data Overview
    </span>
</div>
""", unsafe_allow_html=True)

_, col_center, _ = st.columns([1, 4, 1])

with col_center:
    if st.session_state.get("ocr_per_image"):
        per_image = st.session_state.ocr_per_image
        multi = len(per_image) > 1

        # ── Download All button (shown only when multiple images are loaded) ──
        if multi:
            all_dfs = []
            for img_data in per_image:
                df_copy = img_data["df"].copy()
                df_copy.insert(0, "Document", img_data["title"])
                all_dfs.append(df_copy)
            combined_df = pd.concat(all_dfs, ignore_index=True)
            combined_csv = combined_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                "⬇ Download All Tables as CSV",
                data=combined_csv,
                file_name="all_extracted_data.csv",
                mime="text/csv",
                key="csv_dl_all",
                type="primary",
            )
            st.markdown("<div style='margin-bottom:10px;'></div>", unsafe_allow_html=True)

        for img_idx, img_data in enumerate(per_image, start=1):
            title = img_data["title"]
            df = img_data["df"]

            label = f"📄 Title {img_idx}: {title}" if multi else f"📄 {title}"
            st.markdown(
                f'<div style="text-align:center; margin-bottom:18px; margin-top:20px;">'
                f'<span style="font-family:\'Poppins\',sans-serif; font-size:1.3rem; font-weight:700; '
                f'color:#1E88E5; border-bottom:2px solid #00D4FF; padding-bottom:4px;">'
                f'{label}</span></div>',
                unsafe_allow_html=True,
            )

            st.dataframe(
                df,
                use_container_width=True,
                hide_index=True,
                column_config={
                    "Field": st.column_config.TextColumn(width="medium"),
                    "Value": st.column_config.TextColumn(width="large"),
                },
            )

            csv_data = df.to_csv(index=False).encode("utf-8")
            fname = f"extraction_{img_idx}.csv" if multi else "ocr_extracted_text.csv"
            btn_label = f"⬇ Download Table {img_idx} as CSV" if multi else "⬇ Download as CSV"
            st.download_button(
                btn_label,
                data=csv_data,
                file_name=fname,
                mime="text/csv",
                key=f"csv_dl_{img_idx}",
            )

            if multi and img_idx < len(per_image):
                st.divider()

    elif st.session_state.ocr_status == "no_text":
        st.markdown(
            '<div class="ocr-no-text">No text detected in this image.</div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown("""
        <div style="text-align: center; padding: 60px 20px; color: #9e9e9e;">
            <div style="font-size: 3rem; margin-bottom: 12px;">📷</div>
            <div style="font-family: 'Poppins', sans-serif; font-size: 1.05rem;">
                Upload an image in the sidebar to extract and view data here.
            </div>
        </div>
        """, unsafe_allow_html=True)