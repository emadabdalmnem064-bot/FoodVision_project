"""Model logic: CLIP food filter, EfficientNet classifier, Grad-CAM, nutrition."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch import nn
from torchvision import models, transforms as T

HERE = Path(__file__).parent
FOOD_LABEL = "a photo of food"
OTHER_LABELS = ["a photo of an animal", "a photo of a person",
                "a photo of an object", "a photo of a place"]

crop = T.Compose([T.Resize(256), T.CenterCrop(224)])
to_input = T.Compose([T.ToTensor(),
                      T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])


class FoodPredictor:
    def __init__(self):
        from transformers import pipeline

        self.classes = json.loads((HERE / "classes.json").read_text())
        self.model = models.efficientnet_v2_s(weights=None)
        self.model.classifier[1] = nn.Linear(
            self.model.classifier[1].in_features, len(self.classes))
        self.model.load_state_dict(
            torch.load(HERE / "best_model.pt", map_location="cpu"))
        self.model.eval()

        self.gate = pipeline("zero-shot-image-classification",
                             model="openai/clip-vit-base-patch32")

        similar = HERE / "similar.json"
        self.similar = json.loads(similar.read_text()) if similar.exists() else {}
        nutrition = HERE / "nutrition.csv"
        self.nutrition = (pd.read_csv(nutrition).set_index("label")
                          if nutrition.exists() else None)

    def food_score(self, image):
        result = self.gate(image, candidate_labels=[FOOD_LABEL, *OTHER_LABELS])
        return next(r["score"] for r in result if r["label"] == FOOD_LABEL)

    def top3(self, image):
        x = to_input(crop(image)).unsqueeze(0)
        with torch.no_grad():
            probs = self.model(x).softmax(1)[0]
        values, indices = probs.topk(3)
        return [(self.classes[i], v) for v, i in zip(values.tolist(), indices.tolist())]

    def gradcam(self, image, label):
        from pytorch_grad_cam import GradCAM
        from pytorch_grad_cam.utils.image import show_cam_on_image
        from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

        cropped = crop(image)
        x = to_input(cropped).unsqueeze(0)
        target = [ClassifierOutputTarget(self.classes.index(label))]
        with GradCAM(model=self.model, target_layers=[self.model.features[-1]]) as cam:
            heat = cam(input_tensor=x, targets=target)[0]
        rgb = np.asarray(cropped, dtype=np.float32) / 255.0
        return Image.fromarray(show_cam_on_image(rgb, heat, use_rgb=True))

    def facts(self, label):
        if self.nutrition is None or label not in self.nutrition.index:
            return None
        row = self.nutrition.loc[label]
        keys = ["calories", "protein_g", "carbs_g", "fat_g"]
        if row.reindex(keys).isna().any():
            return None
        return row.to_dict()
