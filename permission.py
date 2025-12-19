import os

label_dir = "C:\\Users\\zira\\fed_rdt\\data\\client_1\\labels"
for label_file in os.listdir(label_dir):
    label_path = os.path.join(label_dir, label_file)
    if os.path.isfile(label_path):
        print(f"Found file: {label_path}")
    else:
        print(f"Missing or inaccessible file: {label_path}")

