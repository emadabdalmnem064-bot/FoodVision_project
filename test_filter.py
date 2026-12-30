"""Accuracy of the food filter at several thresholds.
Put images in test_images/food and test_images/not_food, then: python test_filter.py
"""
from pathlib import Path

from PIL import Image

from predictor import FoodPredictor

predictor = FoodPredictor()
scores = {}
for kind in ["food", "not_food"]:
    files = [p for p in Path("test_images", kind).glob("*")
             if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}]
    if not files:
        raise SystemExit(f"No images in test_images/{kind}")
    scores[kind] = [predictor.food_score(Image.open(p).convert("RGB")) for p in files]

print("threshold | food accepted | non-food rejected")
for t in [0.3, 0.4, 0.5, 0.6, 0.7, 0.8]:
    ok = sum(s >= t for s in scores["food"]) / len(scores["food"])
    no = sum(s < t for s in scores["not_food"]) / len(scores["not_food"])
    print(f"{t:9.1f} | {ok:13.0%} | {no:17.0%}")
