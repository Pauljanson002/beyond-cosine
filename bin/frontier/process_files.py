import os
import shutil

# Define source and target directories
source_root = "/ccs/home/pauljanson002/bif151/data/places/train_256_places365standard/data_256"
target_root = "/ccs/home/pauljanson002/bif151/data/places/train_256_places365standard"

# Ensure the target directory exists
os.makedirs(target_root, exist_ok=True)

# Loop through all subdirectories (a/, b/, etc.)
for subdir in os.listdir(source_root):
    subdir_path = os.path.join(source_root, subdir)
    
    if os.path.isdir(subdir_path):  # Ensure it's a folder
        for category in os.listdir(subdir_path):
            category_path = os.path.join(subdir_path, category)
            
            if os.path.isdir(category_path):  # Ensure it's a category folder
                target_category_path = os.path.join(target_root, category)
                os.makedirs(target_category_path, exist_ok=True)
                
                # Move all files from category_path to target_category_path
                for item in os.listdir(category_path):
                    item_path = os.path.join(category_path, item)
                    shutil.move(item_path, os.path.join(target_category_path, item))
    print(f"Finished restructuring {subdir}!")

print("Dataset restructuring complete!")
