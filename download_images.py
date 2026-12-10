
import os
import gdown

# Google Drive folder link
DRIVE_FOLDER_URL = "PASTE_YOUR_GOOGLE_DRIVE_FOLDER_LINK_HERE"

# Destination folder
OUTPUT_DIR = os.path.join("frontend", "images")

os.makedirs(OUTPUT_DIR, exist_ok=True)

print("Downloading VERDE website images...")

gdown.download_folder(
    url=DRIVE_FOLDER_URL,
    output=OUTPUT_DIR,
    quiet=False,
    use_cookies=False
)

print("Images downloaded successfully!")
