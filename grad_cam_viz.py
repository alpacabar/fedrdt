import os
import torch
import torch.nn.functional as F
import numpy as np
import cv2
from torchvision import transforms 
from PIL import Image
import torch.nn as nn # Needed for Classifier definition
# Assuming FeatureExtractor and Classifier are defined/imported correctly (as in your code)
from fed_rdt import FeatureExtractor, Classifier 

# --- CONFIGURATION (Adjust these paths locally) ---
# NOTE: Using FedAvg weights for the first comparison
G_WEIGHTS_PATH = '/workspace/fed_rdt/G_model.pth' # 💥 CHANGED TO FEDRDT WEIGHTS
FG_HEAD_WEIGHTS_PATH = '/workspace/fed_rdt/Fg_head_mandible.pth' 
IMAGE_PATH = '/workspace/fed_rdt/data/Images/1.png' 
OUTPUT_NAME = 'grad_cam_fedrdt_CLEAN.jpg' # 💥 New Name: CLEARED CORRUPTION
FIXED_SIZE = 256
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
NUM_CLASSES_NEW = 2

# 🚨 CRUCIAL: The final convolutional layer before flattening
TARGET_LAYER = 'bn3' 


# --- DEFINE BINARY CLASSIFIER HEAD (Copied from transfer_mandible.py) ---
class BinaryClassifierHead(nn.Module):
    def __init__(self, input_size):
        super(BinaryClassifierHead, self).__init__()
        self.fc = nn.Sequential(
            nn.Linear(input_size, 128),
            nn.ReLU(),
            nn.Linear(128, NUM_CLASSES_NEW) 
        )
    def forward(self, x):
        return self.fc(x)


def get_grad_cam(g_model, fg_head, input_tensor, input_size):
    # Hook storage
    feature_maps = []
    gradients = []
    
    # 1. Register Hooks (on the GroupNorm layer after conv3)
    def forward_hook(module, input, output):
        feature_maps.append(output)
    def backward_hook(module, grad_in, grad_out):
        gradients.append(grad_out[0])

    target_layer = None
    for name, module in g_model.named_modules():
        if name == TARGET_LAYER:
            target_layer = module
            target_layer.register_forward_hook(forward_hook)
            target_layer.register_backward_hook(backward_hook)
            break
            
    if target_layer is None:
        print(f"ERROR: Target layer '{TARGET_LAYER}' not found in the model.")
        return None, None

    # 2. Forward pass through G and Fg
    g_model.eval()
    fg_head.eval()
    
    features = g_model(input_tensor) # Output features before flattening (for visualization)
    
    # Manually flatten features for the classifier head
    features_flattened = features.view(features.size(0), -1) 
    logits = fg_head(features_flattened)

    # 3. Target Class Score Selection
    # Select the maximum logit (the predicted class) to backpropagate
    target_class_idx = logits.argmax(dim=1).item()
    target_class_score = logits[0, target_class_idx]

    # 4. Backward pass
    g_model.zero_grad()
    fg_head.zero_grad()
    
    target_class_score.backward() 

    # 5. Compute Grad-CAM
    if not features_flattened.requires_grad:
        # If the features were frozen, we must use the layer's output from the hook
        features_from_hook = feature_maps[0].squeeze(0).cpu().data.numpy()
    else:
        # Otherwise, use the last saved features
        features_from_hook = features.squeeze(0).cpu().data.numpy()

    grads = gradients[0].squeeze(0).cpu().data.numpy()

    weights = np.mean(grads, axis=(1, 2)) 
    
    # 💥 CRITICAL FIX: Use broadcasting for weighted sum
    # 1. Reshape weights from (C,) to (C, 1, 1)
    weights_broadcasted = weights[:, np.newaxis, np.newaxis]

    # 2. Element-wise multiplication of features (C, H, W) by weights (C, 1, 1)
    cam_summed = features_from_hook * weights_broadcasted

    # 3. Sum across the channel dimension (axis=0) to get the final H x W map
    cam = np.sum(cam_summed, axis=0) # Final shape (32, 32)
    
    # Apply ReLU and Normalize
    cam = np.maximum(cam, 0)
    cam = cam / cam.max() if cam.max() > 0 else cam
    
    return cam, target_class_idx

def visualize_grad_cam():
    # --- Load Models (Rest of the loading code remains the same) ---
    g_extractor = FeatureExtractor().to(DEVICE)
    input_size = g_extractor.get_output_size((1, 1, FIXED_SIZE, FIXED_SIZE), DEVICE)
    
    # Load feature extractor weights (FedAvg or FedRDT)
    g_extractor.load_state_dict(torch.load(G_WEIGHTS_PATH))

    # Load trained classifier head weights
    fg_head = BinaryClassifierHead(input_size).to(DEVICE)
    fg_head.load_state_dict(torch.load(FG_HEAD_WEIGHTS_PATH))

    # --- Load Image ---
    img_pil = Image.open(IMAGE_PATH).convert('L')
    transform = transforms.Compose([
        transforms.Resize((FIXED_SIZE, FIXED_SIZE)),
        transforms.ToTensor()
    ])
    input_tensor = transform(img_pil).unsqueeze(0).to(DEVICE)
    
    # Generate Grad-CAM
    cam_array, predicted_class = get_grad_cam(g_extractor, fg_head, input_tensor, input_size)
    
    if cam_array is None:
        return

    # --- Visualization Code (FIXED OVERLAY LOGIC) ---
    
    # 1. Prepare original image 
    img_np = np.array(img_pil.resize((FIXED_SIZE, FIXED_SIZE)))
    img_color = cv2.cvtColor(img_np, cv2.COLOR_GRAY2BGR) # Convert to BGR color space for cv2

    # 2. Resize and normalize the CAM array
    # cam_array is float (32, 32). Resize using linear interpolation.
    cam_resized = cv2.resize(cam_array, (FIXED_SIZE, FIXED_SIZE), 
                             interpolation=cv2.INTER_LINEAR)
    
    # 3. Apply Colormap (Crucial step: scaling float [0, 1] to uint8 [0, 255])
    heatmap = cv2.applyColorMap(np.uint8(255 * cam_resized), cv2.COLORMAP_JET)
    
    # 4. Overlay heatmap onto original image
    # The result is the weighted sum of the original image and the heatmap
    result = cv2.addWeighted(img_color, 0.6, heatmap, 0.4, 0) # Use 60% original image, 40% heatmap
    
    # Save the image
    cv2.imwrite(OUTPUT_NAME, result)
    print(f"✅ Successfully generated Grad-CAM (Predicted Class: {predicted_class}) and saved to {OUTPUT_NAME}")

if __name__ == '__main__':
    # 💥 UNCOMMENT AND CALL THE MAIN FUNCTION
    visualize_grad_cam()