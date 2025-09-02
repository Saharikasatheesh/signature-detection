import os
import cv2
import numpy as np
import pytesseract
from pathlib import Path
from pdf2image import convert_from_path
from ultralytics import YOLO
from typing import List
from PIL import Image as PILImage
import torch
from transformers import TrOCRProcessor, VisionEncoderDecoderModel

# === 1. Configuration ===
class Config:
    POPPLER_PATH = r"C:\poppler-24.08.0\Library\bin"
    MODEL_PATH = Path("runs/detect/train6/weights/best.pt")
    INPUT_PDF = Path(r"C:\Users\sahar\Downloads\Sanction letter\Sanction letter\Sanction letter LN.pdf")
    OUTPUT_DIR = Path("output_sign_handwritten")

    APPLY_PREPROCESSING = True
    CONFIDENCE_THRESHOLD = 0.05
    IOU_THRESHOLD = 0.4
    IMAGE_SIZE = 768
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

# Configure pytesseract if OCR prompt is enabled
if Config.ENABLE_OCR_PROMPT:
    pytesseract.pytesseract.tesseract_cmd = Config.TESSERACT_CMD_PATH

# === Load TrOCR ===
print("🔠 Loading TrOCR model for handwriting recognition...")
trocr_processor = TrOCRProcessor.from_pretrained("microsoft/trocr-base-handwritten")
trocr_model = VisionEncoderDecoderModel.from_pretrained("microsoft/trocr-base-handwritten")
trocr_model.eval()

# === 2. Core Functions ===

def preprocess_image(image: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(blurred)
    return cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)

def extract_signatures_via_prompt(image: np.ndarray, original_image: np.ndarray, page_num: int, cfg: Config):
    print("   🔍 Searching for signature prompts using OCR...")
    try:
        ocr_data = pytesseract.image_to_data(image, output_type=pytesseract.Output.DICT)
    except pytesseract.TesseractNotFoundError:
        print("   ❌ TESSERACT NOT FOUND. Check the TESSERACT_CMD_PATH in the Config.")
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
                    print(f"   ✍️ Found prompt '{text}' -> Signature extracted to: {sig_path}")
                break

    if found_count == 0:
        print("   -> No signature anchor phrases found on this page.")

def extract_handwriting_from_page(image: np.ndarray, page_num: int, cfg: Config):
    print("📝 Running handwriting recognition (TrOCR)...")
    pil_img = PILImage.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    pixel_values = trocr_processor(images=pil_img, return_tensors="pt").pixel_values

    with torch.no_grad():
        generated_ids = trocr_model.generate(pixel_values)
    generated_text = trocr_processor.batch_decode(generated_ids, skip_special_tokens=True)[0]

    txt_path = cfg.OUTPUT_DIR / f"page_{page_num}_handwriting.txt"
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(generated_text)

    print(f"🧾 Handwritten text saved to: {txt_path}")
    print(f"🪶 Detected text: {generated_text}")

def process_pdf(cfg: Config):
    print(f"Loading YOLOv8 model from: {cfg.MODEL_PATH}")
    if not cfg.MODEL_PATH.exists():
        raise FileNotFoundError(f"Model file not found at: {cfg.MODEL_PATH}")
    model = YOLO(cfg.MODEL_PATH)
    
    cfg.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Output will be saved to: {cfg.OUTPUT_DIR}")

    print(f"\n📄 Converting PDF to images: {cfg.INPUT_PDF.name}")
    try:
        pil_images: List = convert_from_path(
            cfg.INPUT_PDF, dpi=cfg.PDF_DPI, poppler_path=cfg.POPPLER_PATH
        )
    except Exception as e:
        print(f"❌ PDF Conversion Error: {e}")
        return

    for i, pil_image in enumerate(pil_images):
        page_num = i + 1
        print(f"\n--- Processing Page {page_num} ---")

        original_cv_image = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)
        processed_image = preprocess_image(original_cv_image)

        # === 1. OCR Prompt Signature Detection
        if cfg.ENABLE_OCR_PROMPT:
            extract_signatures_via_prompt(processed_image, original_cv_image, page_num, cfg)

        # === 2. Handwriting Recognition
        extract_handwriting_from_page(original_cv_image, page_num, cfg)

        # === 3. YOLO Detection
        print("🧠 Running YOLOv8 detection for any visually similar objects...")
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
        print(f"📦 YOLO detection image saved: {result_path}")

        if len(result.boxes) > 0:
            for box in result.boxes:
                class_name = model.names[int(box.cls[0])]
                confidence = float(box.conf[0])
                print(f"  -> YOLO found '{class_name}' (Confidence: {confidence:.2f})")
        else:
            print("  -> YOLO found no objects on this page.")

# === 3. Run the Script ===
if __name__ == '__main__':
    config = Config()
    process_pdf(config)
    print("\n✅ Processing complete.")
