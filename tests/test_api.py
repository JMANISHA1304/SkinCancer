import requests
import os

# API Endpoint
URL = "http://localhost:8000/predict"

# Path to a sample image from the processed dataset
# We know this file exists from the previous list_dir
IMAGE_PATH = r"d:\Sem04\thesis_project\data\processed\resized_images\ISIC_0051817.jpg"

def test_prediction():
    if not os.path.exists(IMAGE_PATH):
        print(f"Error: Sample image not found at {IMAGE_PATH}")
        return

    # Payload matching the FastAPI Form fields
    # We use 'unknown' defaults as requested by the user
    data = {
        "age": 45.0,
        "sex": "male",
        "location": "torso",
        "skin_type": "unknown"
    }

    print(f"--- Sending request to {URL} ---")
    with open(IMAGE_PATH, "rb") as img_file:
        files = {"image": (os.path.basename(IMAGE_PATH), img_file, "image/jpeg")}
        try:
            response = requests.post(URL, data=data, files=files)
            if response.status_code == 200:
                print("✅ Prediction Successful!")
                import json
                print(json.dumps(response.json(), indent=4))
            else:
                print(f"❌ Error: {response.status_code}")
                print(response.text)
        except Exception as e:
            print(f"❌ Connection Error: {e}")

if __name__ == "__main__":
    test_prediction()
