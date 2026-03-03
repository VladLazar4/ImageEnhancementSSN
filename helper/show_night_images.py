import json
import os
import cv2
import matplotlib.pyplot as plt
import shutil
from tqdm import tqdm

LABELS_DIR = "../../BDD100k/bdd100k_labels/100k/train"
IMAGES_DIR = "../../BDD100k/bdd100k_images_100k/100k/train"

SAVE_DIR = "../night_images/train"

desired_attribute = "timeofday" # weather, timeofday or scene
desired_condition = "night" 
# timeofday - daytime, night, dawn/dusk
# weather - overcast, partly cloudy, rainy, snowy, foggy
# scene - city street, tunnel

json_files = [os.path.join(LABELS_DIR, f) for f in os.listdir(LABELS_DIR) if f.endswith(".json")]
print(f"Found {len(json_files)} files JSON in {LABELS_DIR}")

selected_files = []
conditions = set()

for json_path in tqdm(json_files):
    try:
        with open(json_path, 'r') as f:
            data = json.load(f)

        attrs = data.get("attributes", {})
        time_of_day = attrs.get("timeofday", "").lower()
        weather = attrs.get("weather", "").lower()
        scene = attrs.get("scene", "").lower()
        desired_condition = desired_condition.lower()


        if not time_of_day in conditions:
            print(json_path, time_of_day)
            conditions.add(time_of_day)

        if ((desired_attribute == "timeofday" and time_of_day == desired_condition) or
            (desired_attribute == "weather" and weather == desired_condition) or
            (desired_attribute == "scene" and scene == desired_condition)):
            selected_files.append(data["name"] + ".jpg")

        # if len(selected_files) > 3000:
        #     break

    except Exception as e:
        print(f"Error at file {json_path}: {e}")

print(f"\nFound {len(selected_files)} files {desired_condition}.")
print(f"Conditions: {conditions}")

selected_files = selected_files[:3000]

for img_name in selected_files:
    img_path = os.path.join(IMAGES_DIR, img_name)
    if not os.path.exists(img_path):
        print(f"Image {img_name} not found.")
        continue

    shutil.copy(img_path, SAVE_DIR)
    # img = cv2.imread(img_path)
    # if img is None:
    #     continue
    # img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    # plt.figure(figsize=(8, 5))
    # plt.imshow(img)
    # plt.axis("off")
    # plt.title(f"Night: {img_name}")
    # plt.show()