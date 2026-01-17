# AI-Powered OCR for Accurate Text Detection

An end-to-end OCR application in Python with a Streamlit UI. It supports image upload or camera capture, robust preprocessing (grayscale, denoise, sharpen, CLAHE, deskew), multiple OCR engines (EasyOCR, Tesseract, optional CRNN), language detection/correction, bounding-box visualization, and JSON/TXT export. An optional FastAPI backend provides a REST `/ocr` endpoint.

## Features
- Upload multiple images or capture via camera
- Preview tools: zoom, rotate, crop
- Preprocessing pipeline to boost OCR accuracy
- OCR engines: Auto (EasyOCR → Tesseract fallback), or CRNN
- Language detection and simple spell correction
- Bounding boxes and annotated preview
- Download results as JSON and TXT
- Optional FastAPI backend for API integration

## Requirements
- Python 3.10+ (tested on 3.13)
- Optional: Tesseract binary (Windows installer), CUDA GPU for EasyOCR/torch

## Install
```bash
python -m pip install streamlit opencv-python pillow numpy easyocr pytesseract langdetect textblob fastapi uvicorn torch torchvision
```

If you see PATH warnings, you can add the Python `Scripts` directory to your PATH (Windows):
`%LOCALAPPDATA%\Packages\PythonSoftwareFoundation.Python.3.13_qbz5n2kfra8p0\LocalCache\local-packages\Python313\Scripts`

### Tesseract (optional)
- Download and install: https://github.com/UB-Mannheim/tesseract/wiki
- Add install path (e.g., `C:\Program Files\Tesseract-OCR`) to your system `PATH`
- Install language packs as needed (eng, hin, mar, ara, chi_sim)

## Run the App
```bash
python -m streamlit run app.py
```
Open `http://localhost:8501` in your browser.

## Usage
- Input: Choose Upload or Camera
- OCR Engine:
  - `Auto`: Uses EasyOCR when available, otherwise Tesseract
  - `CRNN`: Use a custom deep-learning model (provide `.pth` weights)
- GPU: Toggle on/off for EasyOCR (if CUDA available)
- Preview: Adjust `Zoom`, `Rotate`, and `Crop` before processing
- Results: View raw and corrected text, boxes, confidence; download as `JSON` or `TXT`

## CRNN (Deep Learning Model)
- File: `crnn_model.py`
- Provide weights via the UI text input when selecting `CRNN`
- Dependencies: `torch`, `torchvision`
- Charset: `0-9`, `a-z`, `A-Z` (adjustable in code)

## Optional FastAPI Backend
Start backend:
```bash
uvicorn app:get_fastapi_app --reload
```
Call API:
```bash
curl -X POST "http://127.0.0.1:8000/ocr" \
  -F "image=@path/to/image.png" \
  -F "languages=en,hi" \
  -F "use_gpu=false"
```
Response:
```json
{
  "engine": "easyocr",
  "skew_angle": 0.0,
  "items": [
    {"text": "Hello", "confidence": 0.98, "bbox": [x,y,w,h]}
  ],
  "text": "Hello",
  "text_corrected": "Hello",
  "language_detected": "en",
  "low_confidence_items": []
}
```

## Troubleshooting
- `No module named 'cv2'`: Install OpenCV `python -m pip install opencv-python`
- EasyOCR model download errors: Re-run; ensure internet access or pre-download models
- Tesseract not found: Install Tesseract and add to `PATH`
- GPU issues: Uncheck `Use GPU` if CUDA or drivers are not available
- Large images slow: App warns for images >10MB; consider resizing

## Security & Privacy
- Images are processed in-memory and not stored
- No external upload except for optional model downloads in OCR libraries

## Project Structure
- `app.py`: Streamlit UI, preprocessing pipeline, OCR engines, FastAPI app factory
- `crnn_model.py`: CRNN network, tokenizer, and inference helper

