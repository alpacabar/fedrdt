import os
import cv2
import albumentations as A
import numpy as np

# Path to the original dataset
input_img_dir = r'C:\Users\zira\fed_rdt\data\train\images'
output_img_dir = r'C:\Users\zira\fed_rdt\data\train\aug_images'

# Create directories if they don't exist
os.makedirs(output_img_dir, exist_ok=True)
os.makedirs(r'C:\Users\zira\fed_rdt\data\train\aug_labels', exist_ok=True)

augmentation_pipeline_with_bboxes = A.Compose([
    A.HorizontalFlip(p=0.5),
    A.RandomRotate90(p=0.5),
    A.Rotate(limit=15, p=0.5),
    A.RandomBrightnessContrast(p=0.5),
    A.GaussianBlur(blur_limit=(3, 7), p=0.3),
    A.ShiftScaleRotate(shift_limit=0.05, scale_limit=0.05, rotate_limit=15, p=0.5),
    A.ElasticTransform(p=0.2)
], bbox_params=A.BboxParams(format='yolo', label_fields=['class_labels']))

def read_image_and_labels(image_path, label_path):
    image = cv2.imread(image_path)
    with open(label_path, 'r') as f:
        bboxes = []
        class_labels = []
        for line in f:
            class_id, x_center, y_center, width, height = map(float, line.strip().split())
            bboxes.append([x_center, y_center, width, height])
            class_labels.append(int(class_id))
    return image, bboxes, class_labels

def save_augmented_data(augmented_image, augmented_bboxes, class_labels, img_save_path, label_save_path):
    success = cv2.imwrite(img_save_path, augmented_image)
    if not success:
        print(f"Failed to save image: {img_save_path}")

    with open(label_save_path, 'w') as f:
        for i in range(len(augmented_bboxes)):
            class_id = class_labels[i]
            bbox = augmented_bboxes[i]
            f.write(f"{class_id} {bbox[0]} {bbox[1]} {bbox[2]} {bbox[3]}\n")

for img_file in os.listdir(input_img_dir):
    if img_file.endswith(".jpg"):
        image_path = os.path.join(input_img_dir, img_file)
        label_path = os.path.join(r'C:\Users\zira\fed_rdt\data\train\labels', os.path.splitext(img_file)[0] + '.txt')

        # Read image and bounding boxes
        image, bboxes, class_labels = read_image_and_labels(image_path, label_path)

        # Apply augmentation
        augmented = augmentation_pipeline_with_bboxes(image=image, bboxes=bboxes, class_labels=class_labels)
        augmented_image = augmented['image']
        augmented_bboxes = augmented['bboxes']

        # Print debug info
        print(f"Processing {img_file} with shape {augmented_image.shape} and {len(augmented_bboxes)} bboxes")

        # Save the augmented image and the updated label file
        img_save_path = os.path.join(output_img_dir, f"aug_{img_file}")
        label_save_path = os.path.join(r'C:\Users\zira\fed_rdt\data\train\aug_labels', f"aug_{os.path.splitext(img_file)[0]}.txt")
        save_augmented_data(augmented_image, augmented_bboxes, class_labels, img_save_path, label_save_path)
