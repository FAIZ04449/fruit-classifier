import kagglehub
import shutil
import os

# Download dataset
path = kagglehub.dataset_download("moltean/fruits")
print("Dataset downloaded to:", path)

# 🔍 Automatically find the "Training" folder inside dataset
training_src = None

for root, dirs, files in os.walk(path):
    if os.path.basename(root).lower() == "training":
        training_src = root
        break

if training_src is None:
    raise Exception("❌ Could not find 'Training' folder inside dataset.")

print("Found Training folder at:", training_src)

# Destination inside project
dst = os.path.join(os.path.dirname(__file__), "fruits")

# Copy if not already present
if not os.path.exists(dst):
    shutil.copytree(training_src, dst)
    print("✅ Training data copied to:", dst)
else:
    print("ℹ️ Training data already exists at:", dst)
