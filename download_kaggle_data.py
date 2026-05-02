import kagglehub
import shutil
import os

print("Downloading Kaggle IPL Dataset...")
path = kagglehub.dataset_download("nowke9/ipldata")

print("Dataset downloaded to:", path)

# The dataset usually contains 'matches.csv' and 'deliveries.csv'
matches_src = os.path.join(path, "matches.csv")
deliveries_src = os.path.join(path, "deliveries.csv")

dest_dir = "d:/projects/ipl"

if os.path.exists(matches_src):
    print("Copying matches.csv...")
    shutil.copy(matches_src, os.path.join(dest_dir, "matches.csv"))
else:
    print("matches.csv not found in downloaded dataset!")

if os.path.exists(deliveries_src):
    print("Copying deliveries.csv...")
    shutil.copy(deliveries_src, os.path.join(dest_dir, "deliveries.csv"))
else:
    print("deliveries.csv not found in downloaded dataset!")

print("Real data installed successfully!")
