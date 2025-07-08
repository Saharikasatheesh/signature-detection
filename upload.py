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
    # --- Paths ---
    POPPLER_PATH = r"C:\poppler-24.08.0\Library\bin"
    MODEL_PATH = Path("runs/detect/train6/weights/best.pt")
    INPUT_PDF = Path(r"C:\Users\sahar\Downloads\Sanction letter\Sanction letter\Sanction letter BL.pdf")
    OUTPUT_DIR = Path("output_with_prompt_extraction") # New output folder

    # --- Preprocessing Settings ---
    APPLY_PREPROCESSING = True

    # --- YOLOv8 Detection Settings ---
    CONFIDENCE_THRESHOLD = 0.05 # A more reasonable starting point
    IOU_THRESHOLD = 0.4
    IMAGE_SIZE = 768
    
    # --- PDF Conversion Settings ---
    PDF_DPI = 400

    # ====================================================================
    # === NEW: OCR PROMPT FOR CONTEXT-AWARE SIGNATURE EXTRACTION ===
    # ====================================================================
    ENABLE_OCR_PROMPT = True  # Set to True to enable this intelligent extraction

    # IMPORTANT: Update this path to where you installed Tesseract OCR
    TESSERACT_CMD_PATH = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

    # The "PROMPT": A list of official phrases to search for. Case-insensitive.
    SIGNATURE_ANCHOR_PHRASES = [
        "authorised signatory",
        "authorized signatory",
        "applicant signature",
        "signature of applicant",
        "signature",
        "for and on behalf of"
    ]

    # The "RULE": Defines the area for the signature relative to the anchor text.
    # A negative 'y' value means we look ABOVE the anchor text.
    SIGNATURE_ROI_OFFSET = {
        'x': -50,       # Start 50 pixels to the LEFT of the anchor text
        'y': -150,      # The top of the box is 150 pixels ABOVE the anchor text
        'width': 400,   # Capture a 400-pixel wide area
        'height': 140   # Capture a 140-pixel high area
    }
    # ====================================================================

# Configure Pytesseract if the feature is enabled
if Config.ENABLE_OCR_PROMPT:
    pytesseract.pytesseract.tesseract_cmd = Config.TESSERACT_CMD_PATH

# === 2. Core Functions ===

def preprocess_image(image: np.ndarray) -> np.ndarray:
    """Applies preprocessing steps to an image array."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(blurred)
    return cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)

# NEW FUNCTION: The "Prompt" in action
def extract_signatures_via_prompt(image: np.ndarray, original_image: np.ndarray, page_num: int, cfg: Config):
    """
    This function acts on a 'prompt'. It uses OCR to find all specified anchor
    phrases and extracts the nearby area where a signature is expected.
    
    Args:
        image (np.ndarray): The preprocessed image for OCR.
        original_image (np.ndarray): The original image to crop from.
        page_num (int): The current page number for naming the output file.
        cfg (Config): The configuration object.
    """
    print("   🔍 Searching for signature prompts using OCR...")
    try:
        # Get detailed OCR data, including the position of every word
        ocr_data = pytesseract.image_to_data(image, output_type=pytesseract.Output.DICT)
    except pytesseract.TesseractNotFoundError:
        print("   ❌ TESSERACT NOT FOUND. Check the TESSERACT_CMD_PATH in the Config.")
        return

    found_count = 0
    # Search for each anchor phrase
    for i, text in enumerate(ocr_data['text']):
        text_lower = text.lower()
        for phrase in cfg.SIGNATURE_ANCHOR_PHRASES:
            if text_lower in phrase and len(text_lower) > 3: # Check if the word is part of a phrase
                
                # We've found a potential anchor word, let's use its location
                found_count += 1
                x, y = ocr_data['left'][i], ocr_data['top'][i]
                
                # Define the Signature ROI using the configured rule/offset
                roi = cfg.SIGNATURE_ROI_OFFSET
                sig_x = x + roi['x']
                sig_y = y + roi['y']
                sig_w = roi['width']
                sig_h = roi['height']
                
                # Ensure the ROI is within image boundaries
                img_h, img_w, _ = original_image.shape
                sig_x1, sig_y1 = max(0, sig_x), max(0, sig_y)
                sig_x2, sig_y2 = min(img_w, sig_x + sig_w), min(img_h, sig_y + sig_h)
                
                # Crop the signature from the ORIGINAL, clean image
                signature_crop = original_image[sig_y1:sig_y2, sig_x1:sig_x2]

                if signature_crop.size > 0:
                    # Save the extracted signature with a unique name
                    sig_path = cfg.OUTPUT_DIR / f"page_{page_num}_prompt_extracted_sig_{found_count}.jpg"
                    cv2.imwrite(str(sig_path), signature_crop)
                    print(f"   ✍️ Found prompt '{text}' -> Signature extracted to: {sig_path}")
                break # Move to the next word once we've matched this one
    
    if found_count == 0:
        print("   -> No signature anchor phrases found on this page.")

def process_pdf(cfg: Config):
    """Main function to process a PDF using both YOLO and OCR prompts."""
    # --- Setup ---
    print(f"Loading YOLOv8 model from: {cfg.MODEL_PATH}")
    if not cfg.MODEL_PATH.exists():
        raise FileNotFoundError(f"Model file not found at: {cfg.MODEL_PATH}")
    model = YOLO(cfg.MODEL_PATH)
    
    cfg.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Output will be saved to: {cfg.OUTPUT_DIR}")

    # --- PDF Conversion ---
    print(f"\n📄 Converting PDF to images: {cfg.INPUT_PDF.name}")
    try:
        pil_images: List = convert_from_path(
            cfg.INPUT_PDF, dpi=cfg.PDF_DPI, poppler_path=cfg.POPPLER_PATH
        )
    except Exception as e:
        print(f"❌ PDF Conversion Error: {e}")
        return

    # --- Process Each Page ---
    for i, pil_image in enumerate(pil_images):
        page_num = i + 1
        print(f"\n--- Processing Page {page_num} ---")

        original_cv_image = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)
        processed_image = preprocess_image(original_cv_image)

        # --- 1. Run OCR Signature Extraction ("The Prompt") ---
        if cfg.ENABLE_OCR_PROMPT:
            extract_signatures_via_prompt(processed_image, original_cv_image, page_num, cfg)

        # --- 2. Run YOLOv8 Detection on the Full Page (as before) ---
        print("🧠 Running YOLOv8 detection for any visually similar objects...")
        results = model(
            processed_image,
            conf=cfg.CONFIDENCE_THRESHOLD,
            iou=cfg.IOU_THRESHOLD,
            imgsz=cfg.IMAGE_SIZE
        )

        # --- Save YOLO Results ---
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