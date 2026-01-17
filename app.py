import io
import json
from typing import List, Dict, Any, Optional, Tuple


def _read_image(file_bytes: bytes):
    import numpy as np
    import cv2
    image_array = np.frombuffer(file_bytes, dtype=np.uint8)
    img = cv2.imdecode(image_array, cv2.IMREAD_COLOR)
    return img


def _to_grayscale(img):
    import cv2
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def _denoise(gray):
    import cv2
    g = cv2.GaussianBlur(gray, (3, 3), 0)
    m = cv2.medianBlur(g, 3)
    return m


def _sharpen(gray):
    import cv2
    import numpy as np
    blur = cv2.GaussianBlur(gray, (0, 0), 1.0)
    usm = cv2.addWeighted(gray, 1.5, blur, -0.5, 0)
    return np.clip(usm, 0, 255).astype("uint8")


def _clahe(gray):
    import cv2
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(gray)


def _adaptive_threshold(gray):
    import cv2
    th = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 31, 10)
    return th


def _deskew(gray):
    import cv2
    import numpy as np
    th = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
    th_inv = cv2.bitwise_not(th)
    coords = np.column_stack(np.where(th_inv > 0))
    if coords.size == 0:
        return gray, 0.0
    angle = cv2.minAreaRect(coords)[-1]
    if angle < -45:
        angle = -(90 + angle)
    else:
        angle = -angle
    (h, w) = gray.shape[:2]
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    rotated = cv2.warpAffine(gray, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return rotated, angle


def _resize_for_model(img, max_side: int = 1280):
    import cv2
    import numpy as np
    h, w = img.shape[:2]
    scale = 1.0
    if max(h, w) > max_side:
        scale = max_side / float(max(h, w))
    if scale != 1.0:
        img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    return img, scale


def _annotate_boxes(img, boxes: List[Tuple[int, int, int, int]], color=(0, 255, 0)):
    import cv2
    out = img.copy()
    for (x, y, w, h) in boxes:
        cv2.rectangle(out, (x, y), (x + w, y + h), color, 2)
    return out


def _ocr_easyocr(img, languages: List[str], use_gpu: bool):
    try:
        import easyocr
    except Exception:
        return None
    try:
        reader = easyocr.Reader(languages or ["en"], gpu=use_gpu)
        result = reader.readtext(img)
    except Exception:
        return None
    items = []
    boxes = []
    for r in result:
        bbox = r[0]
        text = r[1]
        conf = float(r[2])
        xs = [int(p[0]) for p in bbox]
        ys = [int(p[1]) for p in bbox]
        x0, y0, x1, y1 = min(xs), min(ys), max(xs), max(ys)
        items.append({"text": text, "confidence": conf, "bbox": [x0, y0, x1 - x0, y1 - y0]})
        boxes.append((x0, y0, x1 - x0, y1 - y0))
    return {"engine": "easyocr", "items": items, "boxes": boxes}


def _ocr_crnn(img, weights_path: str):
    try:
        from crnn_model import crnn_infer_bgr
    except Exception:
        return None
    if not weights_path:
        return None
    charset = "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
    text = crnn_infer_bgr(img, weights_path, charset)
    if text is None:
        return None
    return {"engine": "crnn", "items": [{"text": text, "confidence": -1, "bbox": [0, 0, img.shape[1], img.shape[0]]}], "boxes": [(0, 0, img.shape[1], img.shape[0])]}


def _ocr_tesseract(img, lang: str = "eng"):
    try:
        import pytesseract
    except Exception:
        return None
    import cv2
    try:
        d = pytesseract.image_to_data(img, lang=lang, output_type=pytesseract.Output.DICT)
    except Exception:
        return None
    items = []
    boxes = []
    n = len(d["text"])
    for i in range(n):
        text = d["text"][i]
        conf = d["conf"][i]
        x, y, w, h = d["left"][i], d["top"][i], d["width"][i], d["height"][i]
        if text.strip() == "":
            continue
        try:
            c = float(conf)
        except Exception:
            c = -1.0
        items.append({"text": text, "confidence": c, "bbox": [x, y, w, h]})
        boxes.append((x, y, w, h))
    return {"engine": "tesseract", "items": items, "boxes": boxes}


def _detect_language(text: str) -> Optional[str]:
    try:
        from langdetect import detect
        return detect(text)
    except Exception:
        return None


def _correct_text(text: str, lang_code: Optional[str]) -> str:
    try:
        from textblob import TextBlob
        return str(TextBlob(text).correct())
    except Exception:
        return text


def _map_lang_tesseract(lang: str) -> str:
    m = {
        "en": "eng",
        "hi": "hin",
        "mr": "mar",
        "ar": "ara",
        "zh": "chi_sim",
        "eng": "eng",
    }
    return m.get(lang, "eng")


def _encode_png_bytes(img) -> bytes:
    import cv2
    ok, buf = cv2.imencode(".png", img)
    return buf.tobytes() if ok else b""


def _rotate_bgr(img, angle_deg: float):
    import cv2
    (h, w) = img.shape[:2]
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
    return cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def _crop_bgr(img, x: int, y: int, w: int, h: int):
    import numpy as np
    H, W = img.shape[:2]
    x0 = max(0, min(W - 1, x))
    y0 = max(0, min(H - 1, y))
    x1 = max(x0 + 1, min(W, x0 + max(1, w)))
    y1 = max(y0 + 1, min(H, y0 + max(1, h)))
    return img[y0:y1, x0:x1].copy()


def process_image_pipeline(file_bytes: bytes, languages: List[str], use_gpu: bool = False) -> Dict[str, Any]:
    import cv2
    import numpy as np
    img_bgr = _read_image(file_bytes)
    if img_bgr is None:
        return {"error": "invalid_image"}
    img_bgr, _ = _resize_for_model(img_bgr)
    gray = _to_grayscale(img_bgr)
    gray = _denoise(gray)
    gray = _sharpen(gray)
    gray = _clahe(gray)
    gray, angle = _deskew(gray)
    _ = _adaptive_threshold(gray)
    ocr_easy = _ocr_easyocr(img_bgr, languages, use_gpu=use_gpu)
    t_lang = _map_lang_tesseract((languages or ["en"])[0])
    ocr_tess = _ocr_tesseract(img_bgr, lang=t_lang)
    ocr_res = ocr_easy if ocr_easy is not None else ocr_tess
    if ocr_res is None:
        ocr_res = {"engine": "none", "items": [], "boxes": []}
    annotated = _annotate_boxes(img_bgr, ocr_res["boxes"])
    all_text = " ".join([it["text"] for it in ocr_res["items"]]).strip()
    lang_detected = _detect_language(all_text) if all_text else None
    corrected_text = _correct_text(all_text, lang_detected) if all_text else ""
    data = {
        "engine": ocr_res["engine"],
        "skew_angle": angle,
        "items": ocr_res["items"],
        "text": all_text,
        "text_corrected": corrected_text,
        "language_detected": lang_detected,
        "low_confidence_items": [it for it in ocr_res["items"] if it.get("confidence", 0) != -1 and it.get("confidence", 0) < 0.5],
    }
    _, png_bytes = cv2.imencode(".png", annotated)
    return {"data": data, "annotated_png": png_bytes.tobytes()}


def _to_downloadable_json(obj: Dict[str, Any]) -> bytes:
    return json.dumps(obj, ensure_ascii=False, indent=2).encode("utf-8")


def _bytes_to_image_display(png_bytes: bytes):
    from PIL import Image
    return Image.open(io.BytesIO(png_bytes))


def _streamlit_app():
    import streamlit as st
    import cv2
    st.set_page_config(page_title="Accurate Text Detection OCR", layout="wide")
    st.markdown(
        """
        <style>
        a[href*="deploy"], button[title*="Deploy"], div[title*="Deploy"] { display: none !important; }
        </style>
        """,
        unsafe_allow_html=True,
    )
    st.title("AI-Powered OCR for Accurate Text Detection")
    input_mode = st.radio("Input", ["Upload", "Camera"])
    lang_selection = st.multiselect("Languages", ["en", "hi", "mr", "ar", "zh", "eng"], default=["en"])
    use_gpu = st.checkbox("Use GPU (if available)", value=False)
    engine = st.selectbox("OCR Engine", ["Auto", "CRNN"])
    crnn_weights = ""
    if engine == "CRNN":
        crnn_weights = st.text_input("CRNN weights path (.pth)", "")
    files = []
    if input_mode == "Upload":
        uploaded = st.file_uploader("Images", type=["jpg", "jpeg", "png"], accept_multiple_files=True)
        if uploaded:
            files = uploaded
    else:
        photo = st.camera_input("Capture")
        if photo:
            files = [photo]
    if not files:
        st.stop()
    cols = st.columns(2)
    for f in files:
        bytes_data = f.getvalue()
        size_mb = len(bytes_data) / (1024 * 1024)
        if size_mb > 10:
            st.warning(f"Large image ({size_mb:.1f} MB). Processing may be slow.")
        img_bgr = _read_image(bytes_data)
        if img_bgr is None:
            st.error("Invalid image data")
            continue
        H, W = img_bgr.shape[:2]
        with cols[0]:
            st.subheader("Preview & Editing")
            zoom = st.slider("Zoom", 50, 200, 100, help="Display zoom percentage")
            angle = st.slider("Rotate (deg)", -30, 30, 0)
            crop_x = st.slider("Crop X", 0, max(1, W - 1), 0)
            crop_y = st.slider("Crop Y", 0, max(1, H - 1), 0)
            crop_w = st.slider("Crop Width", 1, W, W)
            crop_h = st.slider("Crop Height", 1, H, H)
            edited = _rotate_bgr(img_bgr, angle) if angle != 0 else img_bgr
            edited = _crop_bgr(edited, crop_x, crop_y, crop_w, crop_h)
            disp = cv2.resize(edited, (int(edited.shape[1] * (zoom / 100.0)), int(edited.shape[0] * (zoom / 100.0))), interpolation=cv2.INTER_AREA)
            st.image(disp, caption="Edited Preview", use_column_width=True)
        edited_bytes = _encode_png_bytes(edited)
        if engine == "CRNN":
            ocr = _ocr_crnn(edited, crnn_weights)
            if ocr is None:
                st.error("CRNN inference unavailable. Ensure torch installed and weights path valid.")
                continue
            annotated = _annotate_boxes(edited, ocr["boxes"])
            data = {
                "engine": ocr["engine"],
                "skew_angle": 0.0,
                "items": ocr["items"],
                "text": " ".join([it["text"] for it in ocr["items"]]).strip(),
                "text_corrected": "",
                "language_detected": None,
                "low_confidence_items": [],
            }
            img_disp = _bytes_to_image_display(_encode_png_bytes(annotated))
        else:
            result = process_image_pipeline(edited_bytes, lang_selection or ["en"], use_gpu=use_gpu)
            if "error" in result:
                st.error("Invalid image")
                continue
            data = result["data"]
            img_disp = _bytes_to_image_display(result["annotated_png"])
        with cols[0]:
            st.image(img_disp, caption="Detected", use_column_width=True)
        with cols[1]:
            st.subheader("Extracted Text")
            st.text_area("Raw", data["text"], height=200)
            st.text_area("Corrected", data["text_corrected"], height=200)
            st.json({"engine": data["engine"], "language_detected": data["language_detected"], "skew_angle": data["skew_angle"]})
            jbytes = _to_downloadable_json(data)
            st.download_button("Download JSON", data=jbytes, file_name="ocr_result.json", mime="application/json")
            st.download_button("Download TXT", data=(data["text"] or "").encode("utf-8"), file_name="ocr_result.txt", mime="text/plain")
            if data["low_confidence_items"]:
                st.warning(f"Low confidence items: {len(data['low_confidence_items'])}")


if __name__ == "__main__":
    try:
        _streamlit_app()
    except Exception as e:
        print(str(e))

def get_fastapi_app():
    try:
        from fastapi import FastAPI, UploadFile, File
        from fastapi.responses import JSONResponse
    except Exception:
        return None
    app = FastAPI(title="OCR Backend")
    @app.post("/ocr")
    async def ocr_endpoint(image: UploadFile = File(...), languages: Optional[str] = None, use_gpu: bool = False):
        bytes_data = await image.read()
        langs = (languages.split(",")) if languages else ["en"]
        res = process_image_pipeline(bytes_data, langs, use_gpu=use_gpu)
        return JSONResponse(res["data"])
    return app

