import os
from ultralytics import YOLO

# Get the absolute path to the 'fed_rdt' directory
fed_rdt_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Paths to data and model directories
data_yaml_path = os.path.join(fed_rdt_dir, 'data', 'data.yaml')
runs_train_dir = os.path.join(fed_rdt_dir, 'runs', 'train')
runs_predict_dir = os.path.join(fed_rdt_dir, 'runs', 'predict')

# Load the pre-trained YOLOv8 model
model = YOLO('yolov8n.pt')

# Train the model
model.train(
    data=data_yaml_path,
    epochs=100,
    imgsz=640,
    project='yolo_dental_caries',  # Use a simple project name
    name='yolo_dental_caries'
)

# Path to the best model weights
best_model_path = os.path.join(runs_train_dir, 'yolo_dental_caries', 'weights', 'best.pt')

# Load the best model after training
model = YOLO(best_model_path)

# Path to test images
test_images_path = os.path.join(fed_rdt_dir, 'data', 'test', 'images')

# Run inference on test images
results = model.predict(
    source=test_images_path,
    save=True,
    project='yolo_dental_caries',  # Use a simple project name
    name='test_predictions'
)

# Evaluate model performance
metrics = model.val(data=data_yaml_path)
print(metrics)
