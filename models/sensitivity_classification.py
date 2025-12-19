import os
import numpy as np
import cv2
import torch
import matplotlib.pyplot as plt
from ultralytics import YOLO  # YOLO for object detection

# Define sensitivity levels
SENSITIVITY_LEVELS = {
    'High': 3,
    'Moderate': 2,
    'Low': 1
}

# Pre-trained YOLO model for dental feature detection
model_path = "/workspace/fed_rdt/yolo_dental_caries/yolo_dental_caries9/weights/best.pt"
model = YOLO(model_path)

### 1. Preprocessing for X-ray Images ###
def preprocess_xray(image_path):
    """Preprocess X-ray images for feature detection."""
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Cannot load image: {image_path}")
    
    # Enhance contrast
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    img = clahe.apply(img)
    
    # Gaussian blur to reduce noise
    img = cv2.GaussianBlur(img, (5, 5), 0)
    
    return img

### 2. Analyze Label Content ###
def analyze_labels(label_path):
    """
    Analyze the content of the label file to assess sensitivity and count unique classes.
    """
    if not os.path.exists(label_path):
        return 0, [], set()  # No labels if the file doesn't exist

    with open(label_path, 'r') as file:
        lines = file.readlines()

    labels = []
    class_ids = set()
    for line in lines:
        parts = line.strip().split()
        if len(parts) >= 5:  # Ensure the label contains class and 4 coordinates
            class_id = int(parts[0])
            class_ids.add(class_id)
            labels.append([class_id] + [float(coord) for coord in parts[1:5]])
    
    return len(labels), labels, class_ids

### 3. Feature Detection ###
def detect_structural_features(image):
    """Detect structural features such as teeth arrangements or anomalies."""
    edges = cv2.Canny(image, 50, 150)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    features = []
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        if 30 < w < 150 and 30 < h < 150:
            features.append((x, y, w, h))
    return features

def detect_dental_features(image_path):
    """Use YOLO model to detect features in the X-ray."""
    results = model(image_path)
    detections = []
    for result in results:
        for box in result.boxes:
            coords = box.xyxy[0].tolist()  # Extract bounding box coordinates
            detections.append(tuple(map(int, coords)))  # Convert to integers
    return detections

### 4. Updated Sensitivity Classification with Class Contribution ###
def classify_sensitivity_with_reason(image_path, label_path):
    """Classify sensitivity and provide the reason."""
    # Preprocess the image
    preprocessed_img = preprocess_xray(image_path)

    # Detect structural features
    structural_features = detect_structural_features(preprocessed_img)

    # Detect YOLO features
    yolo_detections = detect_dental_features(image_path)

    # Analyze label content
    num_labels, _, class_ids = analyze_labels(label_path)
    num_classes = len(class_ids)

    # Weighted contribution from classes
    class_weights = {0: 1, 1: 2, 2: 3, 3: 4}  # Adjust weights based on priority
    weighted_class_contribution = sum(class_weights.get(class_id, 0) for class_id in class_ids)

    # Count detections
    num_yolo_detections = len(yolo_detections)
    num_structural_features = len(structural_features)

    # Classify based on thresholds
    if num_labels > 5 or num_yolo_detections > 5 or num_structural_features > 8 or weighted_class_contribution > 6:
        sensitivity = "High"
        reason = (
            f"Labels: {num_labels}, Classes: {num_classes} ({weighted_class_contribution} weighted), "
            f"YOLO detections: {num_yolo_detections}, Structural features: {num_structural_features}. "
            "Many unique biometric features detected."
        )
    elif 1 <= num_labels <= 5 or 1 <= num_yolo_detections <= 5 or 3 <= num_structural_features <= 8:
        sensitivity = "Moderate"
        reason = (
            f"Labels: {num_labels}, Classes: {num_classes} ({weighted_class_contribution} weighted), "
            f"YOLO detections: {num_yolo_detections}, Structural features: {num_structural_features}. "
            "General structures detected, no unique patterns."
        )
    else:
        sensitivity = "Low"
        reason = (
            f"Labels: {num_labels}, Classes: {num_classes} ({weighted_class_contribution} weighted), "
            f"YOLO detections: {num_yolo_detections}, Structural features: {num_structural_features}. "
            "Minimal or no identifiable features detected."
        )

    return sensitivity, reason

### 5. Graph Visualization ###
def plot_sensitivity_distribution(sensitivity_counts):
    """Plot the distribution of image sensitivities."""
    labels = list(sensitivity_counts.keys())
    values = list(sensitivity_counts.values())

    plt.figure(figsize=(8, 6))
    plt.bar(labels, values, color=['red', 'orange', 'green'])
    plt.title("Sensitivity Distribution")
    plt.xlabel("Sensitivity Level")
    plt.ylabel("Number of Images")
    plt.show()

### 6. Main Logic ###
if __name__ == "__main__":
    # Example image and label directories
    image_dir = r'C:\Users\zira\fed_rdt\data\client_1\images'  
    label_dir = r'C:\Users\zira\fed_rdt\data\client_1\labels'

    # List all images and corresponding labels
    image_paths = [os.path.join(image_dir, img) for img in os.listdir(image_dir) if img.endswith(".jpg")]
    label_paths = [
        os.path.join(label_dir, os.path.splitext(os.path.basename(img))[0] + ".txt") for img in image_paths
    ]

    # Classify sensitivity for all images
    sensitivity_counts = {"High": 0, "Moderate": 0, "Low": 0}
    reasons = []  # To store all reasons for plotting
    class_set = set()

    for image_path, label_path in zip(image_paths, label_paths):
        sensitivity, reason = classify_sensitivity_with_reason(image_path, label_path)
        _, _, class_ids = analyze_labels(label_path)
        class_set.update(class_ids)

        sensitivity_counts[sensitivity] += 1
        reasons.append(reason)  # Collect reasons

        # Print sensitivity reason for debugging
        print(f"Image: {os.path.basename(image_path)}")
        print(f"Sensitivity: {sensitivity}")
        print(f"Reason: {reason}\n")

    # Display sensitivity counts
    print("Sensitivity Counts:", sensitivity_counts)
    print(f"Unique Classes Found: {len(class_set)}")
    print(f"Class IDs: {sorted(class_set)}")

    # Plot sensitivity distribution
    plot_sensitivity_distribution(sensitivity_counts)
