import os
import cv2
import pytesseract
from PIL import Image
import numpy as np

# Path to Tesseract-OCR executable
pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'

# Sensitivity levels
HIGH_SENSITIVITY_KEYWORDS = ["credit card", "national id", "PII", "passport", "SSN", "bank account", "national identifier", "identity number"]
MODERATE_SENSITIVITY_KEYWORDS = ["email", "phone", "address", "location", "salary", "contact"]

def preprocess_image(image_path):
    """Preprocess the image to enhance text visibility."""
    try:
        img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(f"Cannot load image: {image_path}")

        # CLAHE for contrast enhancement
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        img = clahe.apply(img)

        # Gaussian Blur to reduce noise
        img = cv2.GaussianBlur(img, (5, 5), 0)

        # Adaptive thresholding
        img = cv2.adaptiveThreshold(img, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2)

        return img
    except Exception as e:
        print(f"[Preprocessing Error] {e}")
        return None

def detect_text_regions(image):
    """Detect potential text regions using contours."""
    edged = cv2.Canny(image, 50, 150)
    contours, _ = cv2.findContours(edged, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    regions = []
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        # Filter regions by size
        if 30 < w < 800 and 10 < h < 200:  # Adjust thresholds as needed
            regions.append((x, y, w, h))
    return regions

def extract_text_from_regions(image, regions):
    """Extract text from detected regions."""
    extracted_texts = []
    for x, y, w, h in regions:
        cropped = image[y:y+h, x:x+w]
        cropped_pil = Image.fromarray(cropped)
        text = pytesseract.image_to_string(cropped_pil, config='--oem 3 --psm 6')
        if text.strip():  # Filter empty or whitespace strings
            extracted_texts.append(text.strip())
    return extracted_texts

def clean_ocr_output(texts):
    """Clean and filter OCR output to remove nonsensical characters."""
    cleaned_texts = []
    for text in texts:
        # Remove short or meaningless strings
        if len(text) > 3 and any(c.isalnum() for c in text):
            cleaned_texts.append(text)
    return cleaned_texts

def classify_sensitivity(texts):
    """Classify sensitivity based on cleaned OCR output."""
    for text in texts:
        # High sensitivity keywords
        if any(keyword.lower() in text.lower() for keyword in HIGH_SENSITIVITY_KEYWORDS):
            return "High"
        # Moderate sensitivity keywords
        if any(keyword.lower() in text.lower() for keyword in MODERATE_SENSITIVITY_KEYWORDS):
            return "Moderate"
    return "Low"

def process_image(image_path):
    """Process the image and classify sensitivity."""
    print(f"Processing image: {image_path}")

    # Preprocess the image
    preprocessed_img = preprocess_image(image_path)
    if preprocessed_img is None:
        print("[Error] Preprocessing failed.")
        return "Low"

    # Detect text regions
    text_regions = detect_text_regions(preprocessed_img)
    if not text_regions:
        print("[Warning] No text regions detected.")
        return "Low"

    # Extract text from regions
    extracted_texts = extract_text_from_regions(preprocessed_img, text_regions)
    cleaned_texts = clean_ocr_output(extracted_texts)

    if not cleaned_texts:
        print("[Warning] No meaningful text extracted.")
        return "Low"

    print(f"Cleaned OCR Texts: {cleaned_texts}")

    # Classify sensitivity
    sensitivity = classify_sensitivity(cleaned_texts)
    print(f"Final Sensitivity Classification: {sensitivity}")
    return sensitivity

# Test with one image
test_image_path = r"C:\Users\zira\fed_rdt\data\test_2\images\train_178_png.rf.a213864f8b7cc926f5470fdfdcd8ce56.jpg"
if os.path.exists(test_image_path):
    result = process_image(test_image_path)
    print(f"Result for {test_image_path}: {result}")
else:
    print(f"[Error] File not found: {test_image_path}")
