import csv
import cv2
import numpy as np
from pathlib import Path
from collections import Counter

from dijkstra_path2 import dijkstra, path_to_moves, load_boost
from terrain3 import detect_terrain_from_image


# =============================
# CONFIG
# =============================
GRID_SIZE = 20
TILE_SIZE = 64
BORDER = 5

BASE_DIR = Path(".")
TEST_IMG_DIR = BASE_DIR / "SynapseDrive_Dataset" / "test" / "images"
TEMPLATE_ROOT = BASE_DIR / "templates"
BOOST_DIR = BASE_DIR / "SynapseDrive_Dataset" / "test" / "velocities"

SUBMISSION_PATH = BASE_DIR / "submission.csv"


# =============================
# TILE EXTRACTION
# =============================
def extract_tile(img_gray, i, j):
    x = j * (TILE_SIZE + BORDER) + BORDER
    y = i * (TILE_SIZE + BORDER) + BORDER
    tile = img_gray[y:y + TILE_SIZE, x:x + TILE_SIZE]

    if tile.shape != (TILE_SIZE, TILE_SIZE):
        raise ValueError(f"Bad tile at ({i},{j})")

    return tile


# =============================
# LOAD TEMPLATES
# =============================
def load_templates(terrain):
    tdir = TEMPLATE_ROOT / terrain
    templates = {}
    for p in tdir.glob("*.png"):
        img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        templates[p.stem] = img
    return templates


# =============================
# CLASSIFY TILE
# =============================
def classify_tile(tile, templates, thresh=0.55):
    best, label = -1, None
    for name, tmpl in templates.items():
        score = cv2.matchTemplate(tile, tmpl, cv2.TM_CCOEFF_NORMED).max()
        if score > best:
            best, label = score, name

    if best < thresh:
        return "wall"

    return label


# =============================
# SAFE MANHATTAN FALLBACK
# =============================
def safe_manhattan(grid, start, goal):
    r, c = start
    gr, gc = goal
    moves = []

    while r != gr:
        step = "d" if gr > r else "u"
        r += 1 if step == "d" else -1
        if grid[r][c] == "wall":
            return None
        moves.append(step)

    while c != gc:
        step = "r" if gc > c else "l"
        c += 1 if step == "r" else -1
        if grid[r][c] == "wall":
            return None
        moves.append(step)

    return "".join(moves)


# =============================
# MAIN
# =============================
if __name__ == "__main__":

    image_paths = sorted(TEST_IMG_DIR.glob("*.png"))
    print(f"\nFound {len(image_paths)} test images\n")

    csv_file = open(SUBMISSION_PATH, "w", newline="")
    writer = csv.writer(csv_file)
    writer.writerow(["image_id", "path"])
    csv_file.flush()

    for idx, IMG_PATH in enumerate(image_paths):

        print("=" * 45)
        print(f"Processing {IMG_PATH.name} ({idx+1}/{len(image_paths)})")

        img = cv2.imread(str(IMG_PATH))
        assert img is not None

        img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        terrain = detect_terrain_from_image(img, debug=False)
        print("Detected terrain:", terrain)

        image_id = IMG_PATH.stem
        boost = load_boost(BOOST_DIR / f"{image_id}.json")

        templates = load_templates(terrain)

        class_grid = np.zeros((GRID_SIZE, GRID_SIZE), dtype=object)
        for i in range(GRID_SIZE):
            for j in range(GRID_SIZE):
                class_grid[i, j] = classify_tile(
                    extract_tile(img_gray, i, j),
                    templates
                )

        flat = class_grid.flatten()

        # --- Start / Goal Recovery ---
        if "start" not in flat:
            class_grid[0, 0] = "start"

        if "goal" not in flat:
            class_grid[GRID_SIZE - 1, GRID_SIZE - 1] = "goal"

        print("Class distribution:", Counter(class_grid.flatten()))

        # --- Dijkstra ---
        path, cost = dijkstra(class_grid.tolist(), terrain, boost)

        if path:
            moves = path_to_moves(path).lower()
        else:
            print("⚠ Dijkstra failed — trying Manhattan fallback")

            start = tuple(np.argwhere(class_grid == "start")[0])
            goal = tuple(np.argwhere(class_grid == "goal")[0])

            moves = safe_manhattan(class_grid.tolist(), start, goal)

            if moves is None:
                print("⚠ Manhattan unsafe — using minimal fallback")
                moves = "r"

        writer.writerow([image_id, moves])
        csv_file.flush()

    csv_file.close()

    print("\n🏁 ALL TEST MAPS PROCESSED SUCCESSFULLY")
    print("✅ submission.csv is COMPLETE")
