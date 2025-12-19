## Overview

This repository contains the code for Fed_RDT, a privacy-preserving federated learning framework that leverages Rate-Distortion Theory (RDT) and Differential Privacy (DP) to manage data sensitivity in distributed machine learning tasks. The project is tailored for healthcare applications, specifically focusing on detecting dental caries using panoramic X-rays. The framework integrates adaptive noise mechanisms, gradient clipping, and sensitivity profiling to ensure robust privacy guarantees while maintaining high model utility.

## Key features:

Federated Learning: Decentralized training across multiple clients without sharing raw data.
Rate-Distortion Theory: Optimizes the trade-off between privacy and utility.
Differential Privacy: Ensures user-level privacy using Rényi Differential Privacy (RDP) and adaptive noise scaling.
Sensitivity Profiling: Dynamically adjusts noise levels based on data sensitivity.
WandB Integration: Logs training metrics, hyperparameters, and results.

## Installation

### Dependencies

Requires **Python 3.6+**.

- numpy>=1.22.4
- pytorch>=1.12.0
- torchvision>=0.13.0
- wandb>=0.12.19
- pillow
- scipy
- pytesseract

### Conda Installation

```
conda env create -f environment.yml
conda activate fed_rdt

```

### Data Structure

The dataset is structured into training and testing folders, each containing subdirectories for images and labels. Labels are in the YOLO format, with class indices and bounding box coordinates.

data/
├── train/
│   ├── images/
│   │   ├── train_0_png.rf.9e25829c164b37ebee01afb22d34eba3.jpg
│   │   ├── train_1_png.rf.79c855a4ce6b335e5fb641d10249f6c1.jpg
│   │   └── ...
│   ├── labels/
│   │   ├── train_0_png.rf.9e25829c164b37ebee01afb22d34eba3.txt
│   │   ├── train_1_png.rf.79c855a4ce6b335e5fb641d10249f6c1.txt
│   │   └── ...
│   └── ...
└── test/
    ├── images/
    │   ├── ...
    │   ├── ...
    │   └── ...
    ├── labels/
    │   ├── ...
    │   ├── ...
    │   └── ...
    └── ...

### Label format (YOLO format):
    <class_index> <x_center> <y_center> <width> <height>

the text files (labels folder) consists of object detection annotations in YOLO format which each representing 
- the class index ('Caries', 'Deep Caries', 'Impacted', 'Periaphical Lesion') etc // 0: Caries, 1: Deep Caries, 2: Impacted, 3: Periaphical Lesion
- the center coordinates of the bounding box (normalized between 0 and 1)
- the width and height of the bounding box (normalized between 0 and 1)


### IMPLEMENTATION STRUCTURE (IN SEQUENCE)
The code is organized as follows:

fed_rdt/
├── data/
│   ├── data.yaml
│   ├── train/
│   └── valid/
├── models/
│   ├── adaptive_profiling.py       # Sensitivity profiling, RDT calculations, and DP application
│   ├── compute_rdp.py              # Computes RDP for Gaussian noise
│   ├── yolo_detect.py              # YOLO model detection specifics
├── p_xray.py                       # Data preprocessing and augmentation for dental X-rays
├── fed_rdt.py                      # Main script for federated learning
├── sampler.py                      # DataLoader and dataset management
├── privacy_vs_accuracy.py          # Privacy-utility trade-off evaluation
└── runs/                           # Auto-generated folder for training results

### Scripts Components:
1. models/yolo_detect.py
- Purpose: This is the YOLO Training Script. Its only job is to create the fine-tuned YOLO model for dental feature detection.
- How it works:
    1. Loads the base yolov8n.pt model.
    2. Trains it on the Dentex dataset (defined in data/data.yaml).
    3. Saves the best-performing model to runs/train/yolo_dental_caries/weights/best.pt.

2. models/sensitivity_classification.py
- Purpose: This is the Sensitivity Profiler library. It implements the "YOLO-based sensitivity profiler" described in your paper.
- Key Functions:
    - classify_sensitivity_with_reason(...): This is the main function. It takes an X-ray image path and classifies it as "High", "Moderate", or "Low" sensitivity.
    - Logic: It makes this decision based on your paper's rules:
        1. Number of YOLO detections (from the best.pt model).
        2. Number of structural contours (edges).
        3. Number of labels in the .txt file.

3. models/adaptive_profiling.py
- Purpose: This is the RDT Controller library. It contains all the core logic, math, and helper functions for your FedRDT framework.
- Key Functions:
    - apply_dp_to_gradient(...): (Security) Implements the correct "Clip-then-Noise" differential privacy mechanism.
    - calculate_noise_level(...): (RDT Math) Calculates the noise_sigma (how much noise to add) for a client based on their sensitivity and RDT rate.
    - compute_utility(...): (RDT Math) Helper function to calculate a client's accuracy.
    - compute_distortion(...): (RDT Math) Helper function to calculate the L2 distance between the client and global models.
    - update_client_rate(...): (RDT Math) Implements the core RDT formula to calculate a client's new rate based on its utility and distortion.
    - client_rates: A dictionary that stores the RDT rate for every client between rounds.

4. sampler.py
- Purpose: This is the Data Sampler and Partitioner. It prepares the dataset for the federated learning simulation by creating heterogeneous (non-IID) client data.
- How it works:
    1. Aggregates Data: It loads all training samples from the original client_1, client_2, and client_3 folders into a single training pool.
    2. Partitions (non-IID): It uses a Dirichlet distribution (partition_data_dirichlet) to split this pool into 10 (or num_clients) new, heterogeneous client datasets. This simulates a realistic non-IID environment.
    3. Creates Loaders: It generates and returns a DataLoader for each of the new clients and a separate DataLoader for the test set.

5. fed_rdt.py
- Purpose: This is the Main Experiment Script. It runs the full FedRDT experiment from start to finish.
- How it works:
    1. Init: Initializes the G_global, Fg_global, and Fl_global models and sets all client RDT rates to 1.0.
    2. Main Loop: Loops for NUM_ROUNDS. Each round performs the full FedRDT workflow:
        - Server Selects: Chooses clients with the highest RDT rates from the previous round.
        - Client Trains (client_train_step): Each selected client:
            1. Calculates its sensitivity and its required noise_sigma from adaptive_profiling.py.
            2. Trains for one local epoch, using your paper's Mixup Loss (L_mixup).
            3. Applies Differential Privacy to its gradients using apply_dp_to_gradient.
            4. Calculates its new utility and distortion.
            5. Updates and returns its new RDT rate for the next round.
        - Server Aggregates (federated_aggregate): The server averages the model updates from all clients to create the new global model.
        - Server Evaluates: Calculates all metrics (Accuracy, F1, AUC) on the test set and logs them to the console and Weights & Biases (wandb).


### How to Use
1. First, must train the dental feature detector. This is one-time setup
python3 models/yolo_detect.py
2. This is a critical manual step. After Step 1 finishes, it will create a file at runs/train/yolo_dental_caries/weights/best.pt.
3. Run the main fed_rdt.py 
python3 fed_rdt.py


### PROJECT CONTRIBUTIONS
If you want to contribute to this project, please follow these steps:
1. Fork the repository.
2. Create a new branch (git checkout -b feature-branch).
3. Commit your changes (git commit -m 'Add new feature').
4. Push to the branch (git push origin feature-branch).
5. Open a pull request.


# SERVER

--Running the code via server--
kubectl exec -it zira-2080ti-1 -- /bin/bash
cd /workspace/fed_rdt



# REQUIREMENTS
1. Install apt (the system package manager) to install pip: apt-get install python3-pip -y
2. Install pip for Python 3: apt-get install python3-pip -y
3. Install PyTorch: pip3 install torch
4. Install scikit-learn: pip3 install scikit-learn



