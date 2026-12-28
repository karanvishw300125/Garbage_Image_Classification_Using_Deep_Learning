import os

dataset_path = "Dataset/Garbage classification/Garbage classification"

total_images = 0

print("GARBAGE CLASSIFICATION DATASET")
print("-" * 40)

for category in sorted(os.listdir(dataset_path)):

    category_path = os.path.join(dataset_path, category)

    if os.path.isdir(category_path):

        images = [
            file for file in os.listdir(category_path)
            if file.lower().endswith((".jpg", ".jpeg", ".png"))
        ]

        count = len(images)
        total_images += count

        print(f"{category}: {count} images")

print("-" * 40)
print("Total Images:", total_images)