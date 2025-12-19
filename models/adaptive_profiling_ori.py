import numpy as np 
import cv2
from scipy.optimize import minimize
import os
from PIL import Image, ImageEnhance
import pytesseract
import re
import torch
from models.compute_l2_sensitivity import compute_l2_sensitivity
import wandb
from rapidfuzz import fuzz

pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'

# Alpha parameter controlling the privacy-utility trade-off
alpha = 0.5  # Adjust based on the importance of privacy vs utility

# Define sensitivity levels
SENSITIVITY_LEVELS = {
    'High': 3,
    'Moderate': 2,
    'Low': 1
}
def fuzzy_match(text, keywords, threshold=80):
    """
    Perform fuzzy matching on a list of keywords against the given text.
    
    Args:
        text (str): The text to be analyzed.
        keywords (list): List of keywords to match against.
        threshold (int): The similarity threshold for a match (0-100).
    
    Returns:
        bool: True if any keyword matches above the threshold, otherwise False.
    """
    for keyword in keywords:
        if fuzz.partial_ratio(keyword.lower(), text.lower()) >= threshold:
            return True
    return False

def preprocess_image(image_path):
    """Preprocess the image for better OCR results."""
    try:
        # Read the image using OpenCV
        img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        
        # Apply Gaussian Blur to reduce noise
        img = cv2.GaussianBlur(img, (5, 5), 0)
        
        # Apply adaptive thresholding for binarization
        img = cv2.adaptiveThreshold(img, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                    cv2.THRESH_BINARY, 11, 2)
        
        # Detect and correct skew
        coords = np.column_stack(np.where(img > 0))
        angle = cv2.minAreaRect(coords)[-1]
        if angle < -45:
            angle = -(90 + angle)
        else:
            angle = -angle
        (h, w) = img.shape[:2]
        center = (w // 2, h // 2)
        rotation_matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
        img = cv2.warpAffine(img, rotation_matrix, (w, h),
                             flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)

        # Convert back to PIL format for compatibility with Pytesseract
        img = Image.fromarray(img)
        return img
    except Exception as e:
        print(f"[Preprocessing Error] Failed to preprocess image {image_path}: {e}")
        return None

def detect_text_from_image(image_path):
    """Extract text from an image using OCR with robust error handling and preprocessing."""
    try:
        # Preprocess the image
        preprocessed_img = preprocess_image(image_path)
        if preprocessed_img is None:
            print(f"[OCR Warning] Preprocessing failed for {image_path}. Defaulting to 'Low'.")
            return ""
        
        # Perform OCR with custom configuration
        custom_config = r'--oem 3 --psm 6'  # OEM 3: Default OCR Engine Mode, PSM 6: Assume a single uniform block of text
        text = pytesseract.image_to_string(preprocessed_img, config=custom_config)
        
        # Check if OCR result is empty
        if not text.strip():
            print(f"[OCR Warning] Detected empty text for {image_path}. Defaulting to 'Low'.")
            return ""
        
        # Log detected text
        print(f"[OCR Output] Detected Text: {text}")
        return text.strip()
    
    except Exception as e:
        print(f"[OCR Error] Error processing image {image_path}: {e}")
        return ""  # Return empty string on error


def analyze_text_for_sensitivity(text):
    """Analyze text for sensitivity level with fuzzy matching."""
    # Keywords for different sensitivity levels
    high_sensitivity_keywords = [
        "credit card", "national id", "PII", "passport", "SSN", 
        "bank account", "national identifier", "identity number"
    ]
    moderate_sensitivity_keywords = [
        "email", "phone", "address", "location", "salary", "contact"
    ]
    low_sensitivity_keywords = [
        "general", "non-sensitive", "public", "info"
    ]

    # Perform fuzzy matching for high sensitivity
    if fuzzy_match(text, high_sensitivity_keywords, threshold=85):  # Higher threshold for stricter match
        print(f"[High Sensitivity] Detected in text: {text}")
        return 'High'
    elif fuzzy_match(text, moderate_sensitivity_keywords, threshold=80):
        print(f"[Moderate Sensitivity] Detected in text: {text}")
        return 'Moderate'
    elif fuzzy_match(text, low_sensitivity_keywords, threshold=75):  # Lower threshold for broader match
        print(f"[Low Sensitivity] Detected in text: {text}")
        return 'Low'
    else:
        print(f"[Low Sensitivity] No specific match found in text: {text}")
        return 'Low'

    
def classify_data(image_path):
    """Classify image based on sensitivity."""
    # Detect text from image
    text_from_image = detect_text_from_image(image_path)
    
    # If OCR text is empty, directly return 'Low' sensitivity
    if not text_from_image.strip():
        print(f"OCR returned empty text for {image_path}. Defaulting to 'Low'.")
        return "Low"

    # Determine sensitivity from image text
    sensitivity_image = analyze_text_for_sensitivity(text_from_image)
    
    return sensitivity_image


def select_sensitive_clients(client_dataloaders, num_clients_to_select, data_dir):
    sensitivity_scores = []

    for client_id, data_loader in enumerate(client_dataloaders):
        sensitivities = []
        for _, _, image_paths in data_loader:
            if not image_paths:
                print(f"No image paths found for client {client_id}. Skipping...")
                continue

            for image_path in image_paths:
                print(f"Processing Image: {image_path}")
                
                # Classify sensitivity based only on the image
                try:
                    sensitivity = SENSITIVITY_LEVELS[classify_data(image_path)]
                    sensitivities.append(sensitivity)
                except Exception as e:
                    print(f"Error during sensitivity classification for {image_path}: {e}")
                    sensitivities.append(SENSITIVITY_LEVELS['Low'])

        if sensitivities:
            avg_sensitivity = np.mean(sensitivities)
            sensitivity_scores.append((client_id, avg_sensitivity))
        else:
            print(f"No valid sensitivities found for client {client_id}. Defaulting to 'Low'.")
            sensitivity_scores.append((client_id, SENSITIVITY_LEVELS['Low']))

    # Sort by average sensitivity and select the top clients
    sensitivity_scores.sort(key=lambda x: x[1], reverse=True)
    selected_clients = [client_id for client_id, _ in sensitivity_scores[:num_clients_to_select]]

    return selected_clients


def optimize_epsilon(utility_no_noise, noise_level, D, sensitivity):
    def objective_function(epsilon):
        privacy_loss = epsilon
        utility_with_noise_value = utility_no_noise - (noise_level * epsilon)
        distortion_value = utility_no_noise - utility_with_noise_value
        return privacy_loss + alpha * max(0, distortion_value - D)

    bounds = [(0.01, 1.0)]  # Configurable bounds
    initial_guess = [0.1]

    try:
        result = minimize(objective_function, x0=initial_guess, bounds=bounds, method='L-BFGS-B')
        return max(min(result.x[0], 1.0), 0.01) if result.success else 0.1
    except Exception as e:
        print(f"Error optimizing epsilon: {e}. Using default value 0.1.")
        return 0.1



def calculate_noise_level(sensitivity_level, epoch=None, total_epochs=None):
    """Calculate noise level based on sensitivity level with validation and optional decay."""
    
    # Ensure valid sensitivity levels
    valid_sensitivity_levels = {'High', 'Moderate', 'Low'}
    
    # Handle numeric sensitivity level inputs
    if isinstance(sensitivity_level, int):
        try:
            sensitivity_level = next(
                key for key, value in SENSITIVITY_LEVELS.items() if value == sensitivity_level
            )
        except StopIteration:
            raise ValueError(f"Invalid numeric sensitivity level: {sensitivity_level}")
    
    # Validate string sensitivity level
    if sensitivity_level not in valid_sensitivity_levels:
        raise ValueError(f"Invalid sensitivity level: {sensitivity_level}. Must be one of {valid_sensitivity_levels}")

    # Map sensitivity level to base noise
    base_noise = {'High': 0.3, 'Moderate': 0.2, 'Low': 0.1}[sensitivity_level]

    # Optional decay mechanism
    if epoch is not None and total_epochs is not None:
        if total_epochs <= 0:
            raise ValueError("total_epochs must be greater than 0.")
        decay_factor = (total_epochs - epoch) / total_epochs
        base_noise *= max(decay_factor, 0)  # Ensure decay factor is not negative

    return base_noise


def apply_dp_to_gradient(gradient, sensitivity_level, epsilon, l2_sensitivity, noise_level):
    """Apply differential privacy noise to the gradient."""
    # Ensure gradient is not None
    if gradient is None:
        raise ValueError("Gradient is None. Ensure backward pass has been computed.")
    
    # Calculate adaptive sigma
    adaptive_sigma = min(noise_level * epsilon / (l2_sensitivity + 1e-6), 10.0)

    # Generate noise with the same shape as the gradient
    noise = torch.normal(mean=0, std=adaptive_sigma, size=gradient.size(), device=gradient.device)
    
    # Add noise to gradient
    dp_gradient = gradient + noise

    # Clip gradients
    max_norm = 10.0  # Example clipping threshold
    gradient_norm = torch.norm(dp_gradient)
    if gradient_norm > max_norm:
        dp_gradient = dp_gradient * (max_norm / gradient_norm)

    # Log information
    print(f"Gradient Shape: {gradient.shape}")
    print(f"DP Gradient Shape: {dp_gradient.shape}")
    
    return dp_gradient


def log_sensitivity_and_epsilon(image_path, label_path, epsilon, sensitivity_level):
    """Log sensitivity and privacy budget for debugging."""
    wandb.log({
        "image_path": os.path.basename(image_path),
        "label_path": os.path.basename(label_path),
        "epsilon": epsilon,
        "sensitivity_level": sensitivity_level
    })