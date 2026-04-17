import os
import shutil
import re

base_path = "sounds"

# Check if base_path exists
if not os.path.exists(base_path):
    print(f"Error: The folder '{base_path}' does not exist. Please create it and add sound files.")
    exit(1)

categories = ["cough", "choking", "normal", "unknown"]

for category in categories:
    os.makedirs(os.path.join(base_path, category), exist_ok=True)

cough_keywords    = ["cough", "coughing"]
choking_keywords  = ["choke", "choking", "gasp"]
normal_keywords   = ["breath", "normal", "ambient"]

# Detects random UUID-style names
uuid_pattern = re.compile(r'^[a-f0-9\-]{20,}$', re.IGNORECASE)

for file in os.listdir(base_path):
    file_path = os.path.join(base_path, file)

    if os.path.isfile(file_path) and file.endswith((".wav", ".m4a")):
        file_lower = file.lower().replace(".wav", "").replace(".m4a", "")

        if any(word in file_lower for word in cough_keywords):
            category = "cough"
        elif any(word in file_lower for word in choking_keywords):
            category = "choking"
        elif any(word in file_lower for word in normal_keywords):
            category = "normal"
        elif uuid_pattern.match(file_lower):
            category = "unknown"  # UUID names go here for manual sorting
            print(f"WARNING: UUID file detected (manually sort this): {file}")
        else:
            print(f"Skipped (unknown): {file}")
            continue

        target_folder = os.path.join(base_path, category)
        count = len(os.listdir(target_folder)) + 1
        new_name = f"{category}_{count:02d}.wav"
        new_path = os.path.join(target_folder, new_name)

        shutil.move(file_path, new_path)
        print(f"Moved: {file} → {category}/{new_name}")

print("\n✓ ORGANIZATION COMPLETE")
print("-> Check sounds/unknown/ and manually move any files there into cough/, choking/, or normal/")
 