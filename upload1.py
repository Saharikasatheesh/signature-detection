import cv2
import numpy as np
from pathlib import Path

try:
    from pdf2image import convert_from_path
except ImportError:
    print("="*80)
    print(">>> DEPENDENCY MISSING: 'pdf2image' library not found.")
    print(">>> Please install it by running: pip install pdf2image")
    print(">>> For Windows, you also need to install Poppler and provide its path.")
    print("="*80)
    convert_from_path = None


# === 1. Configuration ===
# --- IMPORTANT: UPDATE THE SETTINGS BELOW ---
class Config:
    # --- Input File Paths (CAN BE PDF, JPG, PNG, etc.) ---
    SIGNED_DOCUMENT_PATH = Path(r"C:\Users\sahar\Downloads\Sign.v1i.yolov12\test\edited.pdf")
    UNSIGNED_DOCUMENT_PATH = Path(r"C:\Users\sahar\Downloads\Sign.v1i.yolov12\cc50a240-5bda-11f0-a022-b5748733283f.pdf")

    # --- Output Path ---
    OUTPUT_DIR = Path("output_annotated_differences")

    # --- PDF Conversion Settings (only used if inputs are PDFs) ---
    PDF_DPI = 300
    POPPLER_PATH = r"C:\poppler-24.08.0\Library\bin"

    # --- Algorithm Tuning ---
    DIFFERENCE_THRESHOLD = 25
    MIN_SIGNATURE_AREA = 500
    ALIGNMENT_MATCH_PERCENT = 0.15

    # --- NEW: Annotation Settings ---
    # Color is in (Blue, Green, Red) format
    ANNOTATION_COLOR = (0, 0, 255)  # Red
    ANNOTATION_THICKNESS = 4         # Thickness of the bounding box in pixels


# ----------------------------------------------------


def annotate_differences(
    signed_image: np.ndarray,
    unsigned_image: np.ndarray,
    page_num: int,
    cfg: Config
):
    """
    Finds differences between two images and draws bounding boxes around them
    on the signed image.
    """
    print(f"--- Analyzing Page {page_num} for annotation ---")

    # 1. Convert to Grayscale and Align
    gray_signed = cv2.cvtColor(signed_image, cv2.COLOR_BGR2GRAY)
    gray_unsigned = cv2.cvtColor(unsigned_image, cv2.COLOR_BGR2GRAY)

    print("   Aligning images...")
    try:
        orb = cv2.ORB_create(nfeatures=2000)
        kp1, des1 = orb.detectAndCompute(gray_unsigned, None)
        kp2, des2 = orb.detectAndCompute(gray_signed, None)

        if des1 is None or des2 is None:
            print("   [!] Warning: Could not find features to align. Skipping page.")
            return

        bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        matches = sorted(bf.match(des1, des2), key=lambda x: x.distance)
        good_matches = matches[:int(len(matches) * cfg.ALIGNMENT_MATCH_PERCENT)]

        if len(good_matches) < 4:
            print("   [!] Warning: Not enough good matches to align. Skipping page.")
            return

        src_pts = np.float32([kp1[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
        dst_pts = np.float32([kp2[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)
        h_matrix, _ = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
        h, w = gray_signed.shape
        aligned_unsigned = cv2.warpPerspective(gray_unsigned, h_matrix, (w, h))
    except cv2.error as e:
        print(f"   [!] Error during alignment: {e}. Skipping page.")
        return

    # 2. Difference, Threshold, and Clean
    print("   Calculating difference and finding contours...")
    diff = cv2.absdiff(gray_signed, aligned_unsigned)
    _, thresh = cv2.threshold(diff, cfg.DIFFERENCE_THRESHOLD, 255, cv2.THRESH_BINARY)
    kernel = np.ones((5, 5), np.uint8)
    dilated = cv2.dilate(thresh, kernel, iterations=2)
    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # 3. *** ANNOTATION LOGIC ***
    # Create a copy of the original signed image to draw on
    annotated_image = signed_image.copy()
    found_count = 0

    for cnt in contours:
        # Filter out small noise contours
        if cv2.contourArea(cnt) > cfg.MIN_SIGNATURE_AREA:
            found_count += 1
            # Get the bounding box for the contour
            x, y, w, h = cv2.boundingRect(cnt)

            # Draw the rectangle on the copied image
            cv2.rectangle(
                img=annotated_image,
                pt1=(x, y),  # Top-left corner
                pt2=(x + w, y + h),  # Bottom-right corner
                color=cfg.ANNOTATION_COLOR,
                thickness=cfg.ANNOTATION_THICKNESS
            )
            print(f"      -> Found and annotated a difference (Area: {cv2.contourArea(cnt):.0f}px)")

    # 4. Save the final annotated image
    if found_count > 0:
        output_path = cfg.OUTPUT_DIR / f"page_{page_num}_ANNOTATED.jpg"
        cv2.imwrite(str(output_path), annotated_image)
        print(f"   >>> Annotated image saved to: {output_path}")
    else:
        print("   -> No significant differences found to annotate on this page.")


def main():
    """Main execution function."""
    cfg = Config()

    print("Starting Difference Annotation Process...")
    if not cfg.SIGNED_DOCUMENT_PATH.exists() or not cfg.UNSIGNED_DOCUMENT_PATH.exists():
        print("[X] ERROR: One or both document paths are invalid. Please check the Config.")
        return
    cfg.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Output will be saved to: {cfg.OUTPUT_DIR}")

    signed_images, unsigned_images = [], []

    # Load signed document
    if cfg.SIGNED_DOCUMENT_PATH.suffix.lower() == '.pdf':
        print(f"Converting signed PDF: {cfg.SIGNED_DOCUMENT_PATH.name}...")
        if not convert_from_path: return
        pil_images = convert_from_path(cfg.SIGNED_DOCUMENT_PATH, dpi=cfg.PDF_DPI, poppler_path=cfg.POPPLER_PATH)
        signed_images = [cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR) for img in pil_images]
    else:
        signed_images = [cv2.imread(str(cfg.SIGNED_DOCUMENT_PATH))]

    # Load unsigned document
    if cfg.UNSIGNED_DOCUMENT_PATH.suffix.lower() == '.pdf':
        print(f"Converting unsigned PDF: {cfg.UNSIGNED_DOCUMENT_PATH.name}...")
        if not convert_from_path: return
        pil_images = convert_from_path(cfg.UNSIGNED_DOCUMENT_PATH, dpi=cfg.PDF_DPI, poppler_path=cfg.POPPLER_PATH)
        unsigned_images = [cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR) for img in pil_images]
    else:
        unsigned_images = [cv2.imread(str(cfg.UNSIGNED_DOCUMENT_PATH))]

    if len(signed_images) != len(unsigned_images):
        print("\n[!] FATAL WARNING: Page counts of documents do not match.")
        return

    # Process each page
    for i, (signed_img, unsigned_img) in enumerate(zip(signed_images, unsigned_images)):
        annotate_differences(signed_img, unsigned_img, page_num=i + 1, cfg=cfg)

    print("\n✅ Processing complete.")


if __name__ == "__main__":
    main()