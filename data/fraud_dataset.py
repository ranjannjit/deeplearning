from google.colab import files
import shutil
import os

project_path = '/content/drive/MyDrive/ColabNotebooks/fraud_detection_project/'
os.chdir(project_path)

print(f"Current working directory changed to: {os.getcwd()}")


# --- Configuration --- #
source_file_name = 'fraud_dataset.csv' # <--- IMPORTANT: Change this to your uploaded file's name
destination_path = '/content/drive/MyDrive/ColabNotebooks/fraud_detection_project/data/' # <--- IMPORTANT: Change this to your desired destination path


uploaded = files.upload()

for fn in uploaded.keys():
  print(f'User uploaded file "{fn}" with length {len(uploaded[fn])} bytes')

# The file is now available in the Colab environment, e.g., '/content/your_file_name.ext'


# Ensure the source file exists in the current working directory
source_file_path = os.path.join('/content/', source_file_name)

if not os.path.exists(source_file_path):
    print(f"Error: Source file '{source_file_path}' not found. Did you upload it correctly?")
else:
    # Create the destination directory if it doesn't exist
    os.makedirs(destination_path, exist_ok=True)

    # Construct the full destination file path
    destination_file_path = os.path.join(destination_path, source_file_name)

    # Copy the file
    try:
        shutil.copy(source_file_path, destination_file_path)
        print(f"Successfully copied '{source_file_path}' to '{destination_file_path}'")
    except Exception as e:
        print(f"Error copying file: {e}")