import cv2
import numpy as np
from pathlib import Path

# ================= CONFIG =================
BASE_DIR = Path(".")
TEST_IMG_DIR = BASE_DIR / "SynapseDrive_Dataset" / "test" / "images"

# ================= TERRAIN DETECTION =================
def detect_terrain_from_image(img, debug=True):
    """
    HSV-based terrain detection.
    Minimal fix to prevent low-res forest maps (like 0120)
    from being misclassified as lab.
    """

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)

    # Ignore dark pixels (walls / borders)
    mask = v > 40
    h = h[mask]
    s = s[mask]

    # Hue ranges (OpenCV HSV)
    desert_mask = ((h >= 15) & (h <= 40)) & (s > 60)
    forest_mask = ((h >= 35) & (h <= 85)) & (s > 40)
    lab_mask    = (s < 50)

    desert_score = np.sum(desert_mask)
    forest_score = np.sum(forest_mask)
    lab_score    = np.sum(lab_mask)

    if debug:
        print("\n=== TERRAIN COLOR SCORES ===")
        print(f"desert : {desert_score}")
        print(f"forest : {forest_score}")
        print(f"lab    : {lab_score}")

    # Original decision
    if desert_score >= forest_score and desert_score >= lab_score:
        terrain = "desert"
    elif forest_score >= desert_score and forest_score >= lab_score:
        terrain = "forest"
    else:
        terrain = "lab"

    # 🔧 FINAL SAFETY BIAS (critical)
    # Forest maps can appear brown, desert maps almost never appear green
    if terrain == "desert":
        ratio = forest_score / max(desert_score, 1)
        if ratio > 0.80 and lab_score < desert_score * 0.05:
            terrain = "forest"

    if debug:
        print(f"➡ Detected terrain: {terrain}")

    return terrain



# ================= TEST DRIVER =================
if __name__ == "__main__":
    # 🔽 CHANGE IMAGE HERE
    IMG_PATH = TEST_IMG_DIR / "0131.png"

    img = cv2.imread(str(IMG_PATH))
    assert img is not None, f"Image not found: {IMG_PATH}"

    print(f"\nTesting image: {IMG_PATH.name}")
    detect_terrain_from_image(img, debug=True)

   