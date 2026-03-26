"""
PaddleOCR-based OCR agent.

Pipeline:  Image → PaddleOCR (text detection + recognition) → Spatial Table Structuring → JSON
No LLM required.
"""

import os
import cv2
import numpy as np
from PIL import Image

# Suppress paddle model-source check and excessive logging
os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")

# ---------------------------------------------------------------------------
# Lazy-loaded PaddleOCR engine
# ---------------------------------------------------------------------------

_ocr_engine = None


def _get_ocr_engine():
    """Lazy-load the PaddleOCR engine once and cache it."""
    global _ocr_engine
    if _ocr_engine is not None:
        return _ocr_engine

    from paddleocr import PaddleOCR

    _ocr_engine = PaddleOCR(
        lang="en",
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False,
        text_det_box_thresh=0.3,       # Lower threshold → detect more text boxes
        text_det_unclip_ratio=1.2,     # Tighter boxes → less merging of adjacent cells
        text_det_thresh=0.2,           # Lower pixel threshold → catch faint text
    )
    print("[OCR] PaddleOCR engine loaded successfully.")
    return _ocr_engine


# ---------------------------------------------------------------------------
# Image Preprocessing
# ---------------------------------------------------------------------------


def _upscale_if_small(img: np.ndarray, min_width: int = 1500) -> np.ndarray:
    """Upscale small images so OCR detects text more reliably."""
    h, w = img.shape[:2]
    if w < min_width:
        scale = min_width / w
        new_w, new_h = int(w * scale), int(h * scale)
        img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
        print(f"[OCR] Upscaled image from {w}x{h} to {new_w}x{new_h}")
    return img


def _preprocess(img_array: np.ndarray) -> np.ndarray:
    """Enhance image for better OCR results."""
    img = _upscale_if_small(img_array.copy())
    # CLAHE on luminance for better contrast
    if len(img.shape) == 3:
        lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        l_ch = clahe.apply(l_ch)
        lab = cv2.merge([l_ch, a_ch, b_ch])
        img = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    return img


# ---------------------------------------------------------------------------
# Spatial Table Structuring
def _structure_rows_from_detections(texts, scores, polys):
    """
    Use bounding-box spatial analysis to structure OCR detections
    into table rows (field/value pairs).

    Strategy:
    1. Build detections with position info
    2. Group detections into rows by Y-coordinate proximity
    3. For EACH row, find the largest horizontal gap to split field | value
    4. Rows with no significant gap are full-width entries (headers etc.)
    """
    if not texts:
        return [], []

    # Build detection objects with position info
    detections = []
    for i, (text, score, poly) in enumerate(zip(texts, scores, polys)):
        poly_arr = np.array(poly)
        y_min = float(poly_arr[:, 1].min())
        y_max = float(poly_arr[:, 1].max())
        x_min = float(poly_arr[:, 0].min())
        x_max = float(poly_arr[:, 0].max())
        y_center = (y_min + y_max) / 2
        height = y_max - y_min
        width = x_max - x_min

        detections.append({
            "text": text.strip(),
            "score": float(score),
            "x_min": x_min,
            "x_max": x_max,
            "y_min": y_min,
            "y_center": y_center,
            "height": height,
            "width": width,
        })

    # Sort by y_center (top to bottom)
    detections.sort(key=lambda d: d["y_center"])

    # Calculate image dimensions
    img_x_min = min(d["x_min"] for d in detections)
    img_x_max = max(d["x_max"] for d in detections)
    img_width = img_x_max - img_x_min if img_x_max > img_x_min else 1

    # Calculate median height for row grouping threshold
    heights = sorted(d["height"] for d in detections)
    median_height = heights[len(heights) // 2] if heights else 20

    # Group into rows: items within Y-tolerance belong to the same row
    rows = []
    current_row = [detections[0]]

    for det in detections[1:]:
        threshold = median_height * 0.6
        row_avg_y = sum(d["y_center"] for d in current_row) / len(current_row)
        if abs(det["y_center"] - row_avg_y) <= threshold:
            current_row.append(det)
        else:
            rows.append(current_row)
            current_row = [det]
    rows.append(current_row)

    # Sort each row left-to-right
    for row in rows:
        row.sort(key=lambda d: d["x_min"])

    # Debug: print row structure
    for i, row in enumerate(rows):
        items = [(d["text"][:25], round(d["x_min"]), round(d["x_max"])) for d in row]
        print(f"[OCR] Row {i}: {items}")

    # Convert rows into field/value pairs using per-row gap analysis
    structured = []
    confidences = []

    for row in rows:
        if len(row) == 1:
            det = row[0]
            structured.append({"field": det["text"], "value": ""})
            confidences.append({
                "text": det["text"],
                "confidence": round(det["score"] * 100, 2),
            })
            continue

        # Find the largest horizontal gap WITHIN this row
        best_gap_size = 0
        best_gap_idx = -1

        for j in range(len(row) - 1):
            gap = row[j + 1]["x_min"] - row[j]["x_max"]
            if gap > best_gap_size:
                best_gap_size = gap
                best_gap_idx = j

        # Only split if the gap is significant (> 10% of image width)
        min_gap = img_width * 0.10

        if best_gap_size >= min_gap and best_gap_idx >= 0:
            # Split at the largest gap: left = field, right = value
            left_items = row[:best_gap_idx + 1]
            right_items = row[best_gap_idx + 1:]

            field = " ".join(d["text"] for d in left_items)
            value = " ".join(d["text"] for d in right_items)
            avg_score = sum(d["score"] for d in row) / len(row)
            structured.append({"field": field, "value": value})
            confidences.append({
                "text": field,
                "confidence": round(avg_score * 100, 2),
            })
        else:
            # No significant gap — treat all items as a single entry
            full_text = " ".join(d["text"] for d in row)
            avg_score = sum(d["score"] for d in row) / len(row)
            structured.append({"field": full_text, "value": ""})
            confidences.append({
                "text": full_text,
                "confidence": round(avg_score * 100, 2),
            })

    return structured, confidences


# ---------------------------------------------------------------------------
# Title extraction
# ---------------------------------------------------------------------------


def _extract_title(texts, polys):
    """
    Extract document title from OCR detections.
    Usually the first prominent text near the top of the image.
    """
    if not texts:
        return None

    # Pair texts with their Y position and height
    items = []
    for text, poly in zip(texts, polys):
        poly_arr = np.array(poly)
        y_min = float(poly_arr[:, 1].min())
        height = float(poly_arr[:, 1].max() - y_min)
        items.append({"text": text.strip(), "y_min": y_min, "height": height})

    items.sort(key=lambda x: x["y_min"])

    # Pick from top items — prefer longer text that looks like a title
    for item in items[:5]:
        t = item["text"]
        if len(t) > 3 and not t.replace("-", "").replace("_", "").replace(".", "").isdigit():
            return t

    return None


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def extract_tables_from_image(image_input) -> dict:
    """
    Extract structured table data from an image using PaddleOCR.

    Uses spatial bounding-box analysis to structure detected text
    into field/value pairs — no LLM required.

    Parameters
    ----------
    image_input : str | PIL.Image.Image | file-like
        A file path, PIL Image, or file-like object.

    Returns
    -------
    dict with keys:
        title       : str | None — detected document title
        rows        : list[dict] — [{field, value}, ...]
        confidences : list[dict] — [{text, confidence}, ...]
    """
    engine = _get_ocr_engine()

    # Normalise input to PIL Image, then save to temp file for PaddleOCR 3.x
    if isinstance(image_input, str):
        img = Image.open(image_input).convert("RGB")
    elif isinstance(image_input, Image.Image):
        img = image_input.convert("RGB")
    else:
        img = Image.open(image_input).convert("RGB")

    img_array = np.array(img)
    img_array = _preprocess(img_array)

    # PaddleOCR 3.x .predict() needs a file path — save preprocessed image
    import tempfile
    tmp_path = os.path.join(tempfile.gettempdir(), "_paddle_ocr_tmp.png")
    Image.fromarray(img_array).save(tmp_path)

    # Run PaddleOCR
    results = engine.predict(tmp_path)

    all_rows = []
    all_confidences = []
    title = None

    for result in results:
        # PaddleOCR 3.x OCRResult is dict-like; .json['res'] gives clean Python lists
        res = result.json.get("res", {}) if hasattr(result, "json") else {}
        texts = res.get("rec_texts", [])
        scores = res.get("rec_scores", [])
        polys = res.get("dt_polys", [])

        if not texts:
            continue

        # Ensure scores are plain Python floats
        if hasattr(scores, "tolist"):
            scores = scores.tolist()

        print(f"[OCR] Detected {len(texts)} text regions")

        # Extract title
        if title is None:
            title = _extract_title(texts, polys)

        # Structure into field/value pairs
        structured, confs = _structure_rows_from_detections(texts, scores, polys)
        all_rows.extend(structured)
        all_confidences.extend(confs)

    # Clean up temp file
    try:
        os.remove(tmp_path)
    except OSError:
        pass

    return {
        "title": title,
        "rows": all_rows,
        "confidences": all_confidences,
    }


def extract_text_from_image(image_input) -> list[dict]:
    """
    Plain text extraction using PaddleOCR.
    Returns list of {line_no, detected_text, confidence}.
    """
    engine = _get_ocr_engine()

    if isinstance(image_input, str):
        img = Image.open(image_input).convert("RGB")
    elif isinstance(image_input, Image.Image):
        img = image_input.convert("RGB")
    else:
        img = Image.open(image_input).convert("RGB")

    img_array = np.array(img)
    img_array = _preprocess(img_array)

    import tempfile
    tmp_path = os.path.join(tempfile.gettempdir(), "_paddle_ocr_tmp2.png")
    Image.fromarray(img_array).save(tmp_path)

    results = engine.predict(tmp_path)

    rows = []
    for result in results:
        res = result.json.get("res", {}) if hasattr(result, "json") else {}
        texts = res.get("rec_texts", [])
        scores = res.get("rec_scores", [])
        polys = res.get("dt_polys", [])

        if hasattr(scores, "tolist"):
            scores = scores.tolist()

        for text, score, poly in zip(texts, scores, polys):
            poly_arr = np.array(poly)
            y_min = float(poly_arr[:, 1].min())
            rows.append({
                "_y": y_min,
                "detected_text": text.strip(),
                "confidence": round(float(score) * 100, 2),
            })

    rows.sort(key=lambda r: r["_y"])

    for idx, row in enumerate(rows, start=1):
        row["line_no"] = idx
        del row["_y"]

    try:
        os.remove(tmp_path)
    except OSError:
        pass

    return rows