import os
import cv2
import numpy as np
import pytesseract
from pathlib import Path
from pdf2image import convert_from_path
from ultralytics import YOLO
from typing import List

# === 1. Configuration ===
class Config:
    POPPLER_PATH = r"C:\poppler-24.08.0\Library\bin"
    MODEL_PATH = Path("runs/detect/train6/weights/best.pt")
    INPUT_PDF = Path(r"C:\Users\sahar\Downloads\Sanction letter\Sanction letter\Sanction letter LN.pdf")
    OUTPUT_DIR = Path("output_with_prompt_extraction")

    APPLY_PREPROCESSING = True

    CONFIDENCE_THRESHOLD = 0.10  # Slightly lower for sensitivity
    IOU_THRESHOLD = 0.4
    IMAGE_SIZE = 1024  # Boosted resolution for YOLO

    PDF_DPI = 400

    ENABLE_OCR_PROMPT = True
    TESSERACT_CMD_PATH = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

    SIGNATURE_ANCHOR_PHRASES = [
        "authorised signatory",
        "authorized signatory",
        "applicant signature",
        "signature of applicant",
        "signature",
        "for and on behalf of"
    ]

    SIGNATURE_ROI_OFFSET = {
        'x': -50,
        'y': -150,
        'width': 400,
        'height': 140
    }

# Configure Pytesseract if enabled
if Config.ENABLE_OCR_PROMPT:
    pytesseract.pytesseract.tesseract_cmd = Config.TESSERACT_CMD_PATH

# === 2. Preprocessing ===

def preprocess_image(image: np.ndarray) -> np.ndarray:
    """Improved preprocessing for OCR."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    thresh = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY, 11, 2
    )
    kernel = np.ones((1, 1), np.uint8)
    cleaned = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)
    return cv2.cvtColor(cleaned, cv2.COLOR_GRAY2BGR)

# === 3. OCR Prompt Signature Extraction ===

def extract_signatures_via_prompt(image: np.ndarray, original_image: np.ndarray, page_num: int, cfg: Config):
    print("   🔍 Searching for signature prompts using OCR...")
    try:
        ocr_data = pytesseract.image_to_data(
            image,
            output_type=pytesseract.Output.DICT,
            config='--psm 6'
        )
    except pytesseract.TesseractNotFoundError:
        print("   ❌ Tesseract not found! Check the path in Config.")
        return

    found_count = 0
    for i, text in enumerate(ocr_data['text']):
        text_lower = text.lower()
        for phrase in cfg.SIGNATURE_ANCHOR_PHRASES:
            if text_lower in phrase and len(text_lower) > 3:
                found_count += 1
                x, y = ocr_data['left'][i], ocr_data['top'][i]

                roi = cfg.SIGNATURE_ROI_OFFSET
                sig_x = x + roi['x']
                sig_y = y + roi['y']
                sig_w = roi['width']
                sig_h = roi['height']

                img_h, img_w, _ = original_image.shape
                sig_x1, sig_y1 = max(0, sig_x), max(0, sig_y)
                sig_x2, sig_y2 = min(img_w, sig_x + sig_w), min(img_h, sig_y + sig_h)

                signature_crop = original_image[sig_y1:sig_y2, sig_x1:sig_x2]

                if signature_crop.size > 0:
                    sig_path = cfg.OUTPUT_DIR / f"page_{page_num}_prompt_extracted_sig_{found_count}.jpg"
                    cv2.imwrite(str(sig_path), signature_crop)
                    print(f"   ✍️ Found '{text}' -> Saved to: {sig_path}")
                break
    if found_count == 0:
        print("   ❌ No anchor phrases found.")

# === 4. Main Processing ===

def process_pdf(cfg: Config):
    print(f"📦 Loading YOLOv8 model from: {cfg.MODEL_PATH}")
    if not cfg.MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {cfg.MODEL_PATH}")
    model = YOLO(cfg.MODEL_PATH)

    cfg.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"📁 Output directory: {cfg.OUTPUT_DIR}")

    print(f"\n📄 Converting PDF: {cfg.INPUT_PDF.name}")
    try:
        pil_images: List = convert_from_path(
            cfg.INPUT_PDF, dpi=cfg.PDF_DPI, poppler_path=cfg.POPPLER_PATH
        )
    except Exception as e:
        print(f"❌ PDF conversion failed: {e}")
        return

    for i, pil_image in enumerate(pil_images):
        page_num = i + 1
        print(f"\n📄 --- Processing Page {page_num} ---")

        original_cv_image = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)
        processed_image = preprocess_image(original_cv_image)

        if cfg.ENABLE_OCR_PROMPT:
            extract_signatures_via_prompt(processed_image, original_cv_image, page_num, cfg)

        print("🤖 Running YOLOv8 detection...")
        results = model(
            processed_image,
            conf=cfg.CONFIDENCE_THRESHOLD,
            iou=cfg.IOU_THRESHOLD,
            imgsz=cfg.IMAGE_SIZE
        )

        result = results[0]
        detected_image = result.plot()
        result_path = cfg.OUTPUT_DIR / f"page_{page_num}_yolo_detected.jpg"
        cv2.imwrite(str(result_path), detected_image)
        print(f"✅ YOLO output saved: {result_path}")

        if len(result.boxes) > 0:
            for box in result.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                width, height = x2 - x1, y2 - y1
                aspect_ratio = width / (height + 1e-6)
                confidence = float(box.conf[0])
                class_name = model.names[int(box.cls[0])]

                # Optional post-filtering
                if width < 40 or height < 20 or aspect_ratio < 1.0:
                    continue

                print(f"  📌 {class_name} detected with {confidence:.2f} confidence.")
                # Optional: crop and save
                crop = original_cv_image[y1:y2, x1:x2]
                crop_path = cfg.OUTPUT_DIR / f"page_{page_num}_yolo_sig_{class_name}_{confidence:.2f}.jpg"
                cv2.imwrite(str(crop_path), crop)
        else:
            print("  🚫 YOLO found nothing.")

# === 5. Run the Script ===
if __name__ == '__main__':
    config = Config()
    process_pdf(config)
    print("\n✅ All pages processed successfully.")
