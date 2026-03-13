# Importing the Libraries Required
import os
import string

# Define the new main directory for landmark data
MAIN_DIR = "landmark_dataset_new"

# Define the sub-directories
TRAIN_DIR = os.path.join(MAIN_DIR, "trainingData")
TEST_DIR = os.path.join(MAIN_DIR, "testingData")

# Create the base directories
if not os.path.exists(MAIN_DIR):
    os.makedirs(MAIN_DIR)
    print(f"Created directory: {MAIN_DIR}")

if not os.path.exists(TRAIN_DIR):
    os.makedirs(TRAIN_DIR)
    print(f"Created directory: {TRAIN_DIR}")

if not os.path.exists(TEST_DIR):
    os.makedirs(TEST_DIR)
    print(f"Created directory: {TEST_DIR}")

# Define the classes (labels) we need
# '0' for blank/empty, plus A-Z
CLASSES = ['0'] + list(string.ascii_uppercase)

# Making Folders for each class in the training and testing data folders
for class_name in CLASSES:
    train_class_dir = os.path.join(TRAIN_DIR, class_name)
    test_class_dir = os.path.join(TEST_DIR, class_name)
    
    if not os.path.exists(train_class_dir):
        os.makedirs(train_class_dir)
    
    if not os.path.exists(test_class_dir):
        os.makedirs(test_class_dir)

print(f"\n✅ Landmark directory structure created successfully!")
print(f"Ready for data collection in: {TRAIN_DIR} and {TEST_DIR}")