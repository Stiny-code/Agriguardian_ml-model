import os
import json
import shutil

# -----------------------------
# CONFIGURATION
# -----------------------------

DATASET_DIR = "dataset_1"      # root folder
MERGE_DISEASE = False          # True = Healthy vs Diseased only

# -----------------------------
# Helper Functions
# -----------------------------

def rename_folders(base_path):
    print("Renaming class folders...")

    folders = sorted(os.listdir(base_path))
    label_map = {}

    for i, folder in enumerate(folders):
        old_path = os.path.join(base_path, folder)
        new_folder = f"class_{i}"
        new_path = os.path.join(base_path, new_folder)

        os.rename(old_path, new_path)
        label_map[i] = folder
        print(f" {folder}  -->  {new_folder}")

    return label_map


def rename_images_in_folder(folder_path):
    print(f"Renaming images in {folder_path}...")

    files = os.listdir(folder_path)
    for idx, file in enumerate(files):
        ext = file.split('.')[-1]
        new_name = f"{idx:04d}.{ext}"

        old_path = os.path.join(folder_path, file)
        new_path = os.path.join(folder_path, new_name)

        os.rename(old_path, new_path)


def process_split(split_name):
    print(f"\n--- Processing {split_name} ---")
    split_path = os.path.join(DATASET_DIR, split_name)

    label_map = rename_folders(split_path)

    for class_folder in os.listdir(split_path):
        folder_path = os.path.join(split_path, class_folder)
        rename_images_in_folder(folder_path)

    with open(os.path.join(DATASET_DIR, f"{split_name}_label_map.json"), "w") as f:
        json.dump(label_map, f, indent=4)

    print(f"{split_name} label_map.json created.")
    return label_map


# -----------------------------
# MERGE FOR 2-CLASS OPTION
# -----------------------------
def merge_diseases_to_one(split_name):
    split_path = os.path.join(DATASET_DIR, split_name)

    print(f"Merging diseases in {split_name}...")

    healthy = None
    diseased = os.path.join(split_path, "class_1")

    # Step 1: Find healthy folder (only one folder with "Healthy" in original name)
    for folder in os.listdir(split_path):
        if "Healthy" in folder or "healthy" in folder:
            healthy = os.path.join(split_path, folder)

    if healthy is None:
        print("Error: No Healthy folder found!")
        return

    # Step 2: Create merged folder
    merged_diseased_path = os.path.join(split_path, "Diseased")
    os.makedirs(merged_diseased_path, exist_ok=True)

    # Step 3: Move all disease images
    for folder in os.listdir(split_path):
        if folder == os.path.basename(healthy):
            continue  # skip healthy

        folder_path = os.path.join(split_path, folder)
        for img in os.listdir(folder_path):
            shutil.move(os.path.join(folder_path, img),
                        os.path.join(merged_diseased_path, img))

    # Step 4: Rename Healthy folder
    os.rename(healthy, os.path.join(split_path, "Healthy"))

    # Step 5: Delete empty folders
    for folder in os.listdir(split_path):
        folder_path = os.path.join(split_path, folder)
        if os.path.isdir(folder_path) and folder not in ["Healthy", "Diseased"]:
            shutil.rmtree(folder_path)

    print(f"Completed merging diseases for {split_name}.")


# -----------------------------
# MAIN EXECUTION
# -----------------------------

print("==== CLEANING DATASET ====")

# Clean train, val, test
train_map = process_split("train")
val_map = process_split("val")
test_map = process_split("test")

# OPTIONAL: Convert dataset to only Healthy vs Diseased (binary)
if MERGE_DISEASE:
    merge_diseases_to_one("train")
    merge_diseases_to_one("val")
    merge_diseases_to_one("test")

print("\n✔ Dataset cleaning completed successfully!")