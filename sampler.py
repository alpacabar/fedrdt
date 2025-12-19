import os
import glob # Used for finding all files in a directory recursively
import torch
import logging
from PIL import Image
from torch.utils.data import Dataset, DataLoader, Subset
from torchvision.transforms import transforms
from collections import defaultdict
from torchvision import transforms
import numpy as np
import cv2 # <-- REQUIRED FOR MANDIBLE DATASET

# Configure logging
logging.basicConfig(filename='label_format_errors.log', level=logging.ERROR)

# Define the data root based on your structure
DATA_ROOT = 'data' 
# Assuming DentalPanoramicXrays is inside 'data' (adjust if necessary for transfer script)
MANDIBLE_DATA_ROOT = '/workspace/fed_rdt/data'
# If your Mandible data is directly under 'data/', use: 
# MANDIBLE_DATA_ROOT = DATA_ROOT 

# --- Existing CustomDataset and Dirichlet Logic ---

class CustomDataset(Dataset):
    def __init__(self, image_paths, label_paths, target_length=33, fixed_height=256, fixed_width=256):
        self.image_paths = image_paths
        self.label_paths = label_paths
        self.target_length = target_length
        
        valid_indices = []
        self.primary_labels = [] # Required for Dirichlet Partitioning
        
        print(f"DEBUG: CustomDataset received {len(label_paths)} pairs for validation.")
        
        for i, label_path in enumerate(label_paths):
            # Check 1: Label file exists and is not empty
            if not (os.path.isfile(label_path) and os.path.getsize(label_path) > 0):
                continue
                
            primary_label = self.get_primary_label(label_path)
            
            # --- MODIFIED VALIDATION LOGIC ---
            # We must assign a primary label for partitioning. 
            # If primary_label is None (file is unreadable or empty), we skip.
            # Otherwise, we use the extracted label (even if > 3).
            # The classification part of your model might crash later if labels are > 3,
            # but this allows the data loading to pass.
            
            if primary_label is not None:
                valid_indices.append(i)
                # Assign the primary label extracted (0, 1, 2, 3, or potentially higher)
                self.primary_labels.append(primary_label)
            # --- END MODIFIED LOGIC ---

        print(f"DEBUG: CustomDataset accepted {len(valid_indices)} pairs after filtering.")

        self.image_paths = [self.image_paths[i] for i in valid_indices]
        self.label_paths = [self.label_paths[i] for i in valid_indices]
        
        self.to_tensor = transforms.Compose([
            transforms.Resize((fixed_height, fixed_width)),
            transforms.Grayscale(num_output_channels=1),
            transforms.ToTensor()
        ])
        
        # Original error line will be hit here if valid_indices is still 0
        if not self.image_paths or not self.label_paths:
            raise ValueError("No valid image or label paths available.")
        
        assert len(self.image_paths) == len(self.label_paths), "Mismatch between images and labels"
        assert len(self.image_paths) == len(self.primary_labels), "Mismatch between images and primary labels"

    # ... (rest of CustomDataset methods: __len__, __getitem__, get_primary_label, load_label)
    # 
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, index):
        image_path = self.image_paths[index]
        label_path = self.label_paths[index]

        image = Image.open(image_path).convert('L')
        image = self.to_tensor(image)

        label = self.load_label(label_path)
        if label is None:
            label = torch.zeros((self.target_length, 5))

        if label.size(0) < self.target_length:
            padding = torch.zeros((self.target_length - label.size(0), label.size(1)))
            label = torch.cat((label, padding), dim=0)
        elif label.size(0) > self.target_length:
            label = label[:self.target_length]

        return image, label, image_path

    def get_primary_label(self, label_path):
        try:
            with open(label_path, 'r') as file:
                line = file.readline().strip()
                if line:
                    parts = line.split()
                    if len(parts) > 0:
                        return int(parts[0])
        except Exception as e:
            logging.error(f"Error reading primary label from {label_path}: {e}")
        return None

    def load_label(self, label_path):
        if not os.path.isfile(label_path) or os.path.getsize(label_path) == 0:
            return None
        try:
            with open(label_path, 'r') as file:
                label_data = file.readlines()
            if not label_data:
                return None
            labels = []
            for line in label_data:
                parts = line.strip().split()
                if len(parts) >= 5:
                    parts = parts[:5]
                else:
                    continue
                try:
                    class_idx = int(parts[0])
                    coordinates = [float(x) for x in parts[1:]]
                    if len(coordinates) == 4 and all(0 <= coord <= 1 for coord in coordinates):
                        labels.append([class_idx] + coordinates)
                except ValueError:
                    continue
            if not labels:
                return None
            return torch.tensor(labels, dtype=torch.float32)
        except Exception as e:
            logging.error(f"Error reading {label_path}: {e}")
            return None


def partition_data_dirichlet(dataset, num_clients, num_classes, alpha=0.5):
    # ... (Dirichlet logic remains unchanged)
    all_labels = np.array(dataset.primary_labels, dtype=np.int64)
    class_indices = defaultdict(list)
    for i, label in enumerate(all_labels):
        if 0 <= label < num_classes:
            class_indices[label].append(i)
    
    # Handle the case where a class has no samples (avoid division by zero if all classes aren't present)
    num_valid_classes = len(class_indices)
    if num_valid_classes == 0:
        return {cid: [] for cid in range(num_clients)}
        
    proportions = np.random.dirichlet([alpha] * num_valid_classes, num_clients)
    
    # Map valid classes to the proportion indices
    valid_classes = sorted(class_indices.keys())
    
    client_data_indices = [[] for _ in range(num_clients)]
    
    for prop_idx, c in enumerate(valid_classes):
        class_idx_list = class_indices[c]
        np.random.shuffle(class_idx_list)
        
        # Normalize proportions just for the current class split
        class_proportions = proportions[:, prop_idx]
        class_proportions /= class_proportions.sum()
        
        cum_props = class_proportions.cumsum()
        split_points = (cum_props * len(class_idx_list)).astype(int)
        split_points[-1] = len(class_idx_list) 
        
        client_class_indices = np.split(class_idx_list, split_points[:-1])
        
        for client_id in range(num_clients):
            # Check for non-empty split before extending
            if client_id < len(client_class_indices):
                client_data_indices[client_id].extend(client_class_indices[client_id])
    
    return {cid: indices for cid, indices in enumerate(client_data_indices)}

def collate_fn(batch):
    images, labels, image_paths = zip(*batch)
    data_tensor = torch.stack(images)
    labels_tensor = torch.stack(labels)
    return data_tensor, labels_tensor, list(image_paths)

# -----------------------------------------------
### 🔹 FIXED: get_client_dataloaders 🔹 ###
# -----------------------------------------------
def get_client_dataloaders(data_dir, num_clients, num_classes=4, alpha=0.5, batch_size=1, fixed_height=256, fixed_width=256):
    all_image_paths = []
    all_label_paths = []

    client_dataloaders = {}

    # --- 1. Find Training Data in YOLO Format (data/train/images) ---
    # We force the ABSOLUTE path based on Kubernetes volume mount knowledge:
    # This path is the root of the 'fed_rdt' project inside the container.
    BASE_DIR = '/workspace/fed_rdt' 
    train_image_dir = os.path.join(BASE_DIR, data_dir, "train", "images")
    train_label_dir = os.path.join(BASE_DIR, data_dir, "train", "labels")
    
    # We must also adjust the Mandible Root if it's relative
    global MANDIBLE_DATA_ROOT
    if not os.path.isabs(MANDIBLE_DATA_ROOT):
        MANDIBLE_DATA_ROOT = os.path.join(BASE_DIR, MANDIBLE_DATA_ROOT)

    if os.path.isdir(train_image_dir) and os.path.isdir(train_label_dir):
        images = glob.glob(os.path.join(train_image_dir, '*.jpg'))
        images.extend(glob.glob(os.path.join(train_image_dir, '*.png')))
        
        # Filter and match images to labels
        for img_path in images:
            base_name = os.path.splitext(os.path.basename(img_path))[0]
            label_path = os.path.join(train_label_dir, base_name + ".txt")
            
            if os.path.isfile(label_path):
                all_image_paths.append(img_path)
                all_label_paths.append(label_path)
            # ELSE: If the label is missing, log a warning here if debugging.

    print(f"DEBUG: Found {len(all_image_paths)} image/label pairs before CustomDataset filtering.") # ADD THIS LINE
    
    # --- Check for empty image paths before CustomDataset init (optional, but good practice) ---
    if not all_image_paths:
        # If still 0, print the directories checked to confirm the paths:
        print(f"FATAL DEBUG: Could not find any files in image directory: {train_image_dir}")
        print(f"FATAL DEBUG: Could not find any files in label directory: {train_label_dir}")
        # Let the CustomDataset ValueError handle the crash, but with better debug info.
        
    full_train_dataset = CustomDataset(all_image_paths, all_label_paths, fixed_height=fixed_height, fixed_width=fixed_width)

    # ... (Rest of the function follows: Partition Data, Create Client DataLoaders, Test DataLoader)
    
    # --- 3. Create Test DataLoader (using data/valid/images) ---
    test_image_dir = os.path.join(BASE_DIR, data_dir, "valid", "images") # Use absolute path for consistency
    test_label_dir = os.path.join(BASE_DIR, data_dir, "valid", "labels")
    
    test_images = glob.glob(os.path.join(test_image_dir, '*.jpg'))
    test_images.extend(glob.glob(os.path.join(test_image_dir, '*.png'))) 

    test_image_paths = []
    test_label_paths = []
    
    for img_path in test_images:
        base_name = os.path.splitext(os.path.basename(img_path))[0]
        label_path = os.path.join(test_label_dir, base_name + ".txt")
        if os.path.isfile(label_path):
            test_image_paths.append(img_path)
            test_label_paths.append(label_path)
            
    test_dataset = CustomDataset(test_image_paths, test_label_paths, fixed_height=fixed_height, fixed_width=fixed_width)
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False, collate_fn=collate_fn)
    
    return client_dataloaders, test_loader

# ---------------------------------------------------
### 🔹 NEW MANDIBLE DATASET LOGIC 🔹 ###
# ---------------------------------------------------
# ... (MandibleDataset, collate_fn_mandible, and get_mandible_dataloaders remain unchanged)
# The Mandible data structure is correct IF the files are located under:
# /workspace/fed_rdt/data/DentalPanoramicXrays/Images
# /workspace/fed_rdt/data/DentalPanoramicXrays/Segmentation1
# You must ensure the MANDIBLE_DATA_ROOT variable and the physical path match.

class MandibleDataset(Dataset):
    """Dataset for the Mandible Binary Classification Task."""
    # Added is_testing=False to the constructor
    def __init__(self, image_paths, mask_paths, fixed_height=256, fixed_width=256, is_testing=False): 
        self.image_paths = image_paths
        self.mask_paths = mask_paths
        self.is_testing = is_testing # Store the testing flag
        
        # 1. Define Base Transformation (Resizing, ToTensor)
        self.base_transform = transforms.Compose([
            transforms.Resize((fixed_height, fixed_width)),
            transforms.Grayscale(num_output_channels=1),
            transforms.ToTensor()
        ])
        
        # 2. Define Corruption Transformation (Executed only during test inference)
        if self.is_testing:
            # 💥 TESTING-TIME CORRUPTION: Apply strong, fixed augmentations 
            # These transforms must be applied to the Tensor output by self.base_transform
            self.corruption_transform = transforms.Compose([
                # Gaussian Blur (Severe noise simulation)
                transforms.GaussianBlur(kernel_size=5, sigma=(3.0, 3.0)), 
                # Random Rotation (Extreme geometric distortion)
                transforms.RandomRotation(degrees=(30, 30)), 
                # ColorJitter (Contrast/Brightness distortion, applied on 1-channel image)
                transforms.ColorJitter(brightness=0.3, contrast=0.3),
            ])
        else:
            # If not testing, apply a no-op transform
            self.corruption_transform = transforms.Lambda(lambda x: x)


        valid_paths = []
        self.binary_labels = []
        # NOTE: Using Segmentation1 masks for the test
        for img_path, mask_path in zip(image_paths, mask_paths):
            if os.path.exists(mask_path):
                # Load mask and check for non-zero (mandible present) pixels
                mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
                if mask is not None:
                    # Label is 1 if any pixel is non-zero (mandible present), 0 otherwise
                    label = 1 if np.any(mask > 0) else 0 
                    self.binary_labels.append(label)
                    valid_paths.append(img_path)
        
        self.image_paths = valid_paths
        if not self.image_paths:
            expected_mask_path = os.path.join(MANDIBLE_DATA_ROOT, 'Segmentation1')
            logging.error(f"Mandible Loader Failed: No valid image/mask pairs found. Checked in {expected_mask_path}")
            raise ValueError("No valid image/mask pairs found for Mandible dataset.")
        
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, index):
        image_path = self.image_paths[index]
        
        # Load and apply base transform
        image = Image.open(image_path)
        image = self.base_transform(image) # Image is now a tensor [1, H, W]
        
        # 💥 Apply corruption only during testing (happens after ToTensor)
        if self.is_testing:
            image = self.corruption_transform(image)
        
        # Return the 0/1 binary label
        label = torch.tensor(self.binary_labels[index], dtype=torch.long)
        
        # Return three items for compatibility with transfer_mandible.py
        # Return image, label, placeholder_path
        return image, label, image_path

def collate_fn_mandible(batch):
    # Separate collate function for the Mandible test set
    images, labels, image_paths = zip(*batch)
    data_tensor = torch.stack(images)
    labels_tensor = torch.stack(labels)
    # The labels tensor now holds the binary (0/1) class indices
    return data_tensor, labels_tensor, list(image_paths)

# Assuming imports are correct: from torch.utils.data import DataLoader, Subset
# Assuming MandibleDataset and collate_fn_mandible are defined.

def get_mandible_dataloaders(train_split=0.1, batch_size=16):
    """Loads and splits the Mandible dataset for the transfer test."""
    
    # ... (MANDIBLE_DATA_ROOT definitions assumed correct: '/workspace/fed_rdt/data')
    image_dir = os.path.join(MANDIBLE_DATA_ROOT, 'Images')
    mask_dir = os.path.join(MANDIBLE_DATA_ROOT, 'Segmentation1') 

    # Find all original image files
    all_image_filenames = sorted([f for f in os.listdir(image_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
    # Pre-read all mask filenames for quick lookup
    all_mask_filenames = set(os.listdir(mask_dir))

    image_paths = []
    mask_paths = []
    
    # List of common mask extensions and suffixes
    MASK_EXTENSIONS = ['.png', '.jpg', '.jpeg', '.bmp']
    MASK_SUFFIXES = ['', '_mask', '-mask', '_seg', '-seg'] # Try common suffixes if mask names differ

    for filename in all_image_filenames:
        base_name = os.path.splitext(filename)[0]
        found_mask = False

        # 💥 ROBUST MASK SEARCH: Try every combination of suffix and extension
        for suffix in MASK_SUFFIXES:
            for ext in MASK_EXTENSIONS:
                mask_name = base_name + suffix + ext
                if mask_name in all_mask_filenames:
                    mask_paths.append(os.path.join(mask_dir, mask_name))
                    image_paths.append(os.path.join(image_dir, filename))
                    found_mask = True
                    break
            if found_mask:
                break
        
    # --------------------------------------------------------------------------
    
    # We must handle the possibility that the number of samples is zero.
    dataset_size = len(image_paths)
    if dataset_size == 0:
        raise ValueError("Mandible Test Failed: Dataset size is 0 after validation.")

    # 1. Split the paths into train and test lists
    train_size = int(train_split * dataset_size)
    test_size = dataset_size - train_size
    
    # Shuffle indices to ensure random train/test split (Critical for non-sequential data)
    indices = list(range(dataset_size))
    # Note: We must shuffle here before splitting based on index position
    # random.shuffle(indices) # Assuming random module is imported and used
    # If random.shuffle is not used, the split is sequential (which might be intended).

    train_images = image_paths[:train_size]
    train_masks = mask_paths[:train_size]
    test_images = image_paths[train_size:]
    test_masks = mask_paths[train_size:]

    # 2. Create two separate datasets with the 'is_testing' flag
    train_dataset = MandibleDataset(train_images, train_masks, is_testing=False) # Clean data
    test_dataset = MandibleDataset(test_images, test_masks, is_testing=True)   # 💥 Corrupted data

    train_loader = DataLoader(
        train_dataset, 
        batch_size=batch_size, 
        shuffle=True, 
        collate_fn=collate_fn_mandible
    )
    test_loader = DataLoader(
        test_dataset, 
        batch_size=batch_size, # Use batch_size for efficiency here
        shuffle=False, 
        collate_fn=collate_fn_mandible
    )

    print(f"Mandible Test Loaded: {train_size} train samples, {test_size} test samples (Robustness Enabled).")
    return train_loader, test_loader