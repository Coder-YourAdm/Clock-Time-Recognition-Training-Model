import csv, sys, random
import numpy as np, cv2

csv_path = sys.argv[1] if len(sys.argv) > 1 else "data/labels_train.csv"
out = sys.argv[2] if len(sys.argv) > 2 else "data/contact_sheet.jpg"
n = int(sys.argv[3]) if len(sys.argv) > 3 else 30
rng = random.Random(0)

rows = list(csv.DictReader(open(csv_path, encoding="utf-8")))
sel = rng.sample(rows, min(n, len(rows)))
cell = 240
cols = 6
rowsn = (len(sel) + cols - 1) // cols
canvas = np.full((rowsn * cell, cols * cell, 3), 255, np.uint8)
for i, r in enumerate(sel):
    img = cv2.imread(f"data/images/train/{r['image_id']}")
    if img is None:
        continue
    h, w = img.shape[:2]
    s = cell / max(h, w)
    img = cv2.resize(img, (int(w * s), int(h * s)))
    y, x = (i // cols) * cell, (i % cols) * cell
    canvas[y:y + img.shape[0], x:x + img.shape[1]] = img
    cv2.putText(canvas, f"{r['time_string']}", (x + 4, y + 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
    cv2.putText(canvas, f"{r['clock_type'][:14]}", (x + 4, y + 34),
                cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 128, 0), 1)
cv2.imwrite(out, canvas)
print("wrote", out, canvas.shape)
