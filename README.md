# 🍔 FoodVision AI

Food image recognition with nutrition facts. Upload a photo and the app identifies the dish (101 classes), shows its confidence, approximate nutrition per 100 g, similar dishes and a Grad-CAM explanation.

## Features

- **Food filter:** CLIP rejects photos that are not food (cats, cars, ...)
- **Classification:** top-3 predictions with confidence scores
- **Uncertainty handling:** shows "Not sure" below the confidence threshold
- **Nutrition:** calories, protein, carbs and fat per 100 g (USDA FoodData Central)
- **Similar foods:** visual similarity between class embeddings
- **Explainability:** Grad-CAM heatmap

## Results

| Split | Images | Top-1 | Top-3 |
|---|---|---|---|
| Test | 25,250 | **88.3%** | **96.2%** |
| Train (sample) | 2,020 | 96.1% | 99.0% |

Macro F1 on the test set: **0.88**. The train/test gap (about 8 points) indicates mild to moderate overfitting.

The hardest pairs are visually similar dishes, such as `steak` / `filet_mignon` and `chocolate_cake` / `chocolate_mousse`.

## Pipeline

```
Photo -> CLIP food filter -> EfficientNetV2-S (top 3) -> confidence check
      -> nutrition + similar foods + Grad-CAM
```

## Dataset

[Food-101](https://www.vision.ee.ethz.ch/datasets_extra/food-101/): 101 classes, 1,000 images each.

| Split | Per class | Total |
|---|---|---|
| Train | 675 | 68,175 |
| Validation | 75 | 7,575 |
| Test | 250 | 25,250 |

The official train/test split is used, with a stratified 10% of train held out for validation (`seed=42`). Training images contain some noise; test images were manually reviewed. The images are for scientific, fair use.

## Model and training

- **Backbone:** EfficientNetV2-S pretrained on ImageNet-1K, last layer replaced with 101 outputs
- **Stage 1 (baseline):** 3 epochs, backbone frozen, max LR `1e-3`
- **Stage 2 (fine-tuning):** 6 epochs, all layers, max LR `1e-4`
- **Settings:** input 224×224, batch 64, AdamW (weight decay 0.01), OneCycleLR, label smoothing 0.1, mixed precision
- **Augmentation:** random resized crop, horizontal flip, color jitter
- **Food filter:** `openai/clip-vit-base-patch32`, zero-shot (not trained)

## Project structure

```
FoodVision/
├── app.py                   # Streamlit interface
├── predictor.py             # CLIP filter, classifier, Grad-CAM, nutrition
├── foodvision_colab.ipynb   # Training and evaluation
├── train_accuracy.ipynb     # Training accuracy on a sample
├── test_filter.py           # Food filter evaluation
├── fix_nutrition.py         # Re-searches wrong USDA matches
├── clear_wrong.py           # Empties rows that are still wrong
├── requirements.txt
├── best_model.pt            # Trained weights
├── classes.json             # Class names, in training order
├── similar.json             # Similar foods per class
└── nutrition.csv            # Nutrition per 100 g
```

## Getting started

Requires Python. A GPU is not needed to run the app.

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # macOS / Linux
pip install -r requirements.txt
python -m streamlit run app.py
```

The first run downloads CLIP, so it needs an internet connection.

`best_model.pt`, `classes.json`, `similar.json` and `nutrition.csv` must sit next to `app.py`.

## Training

1. Upload `foodvision_colab.ipynb` to Google Colab and select a **T4 GPU**.
2. Run all cells. Enter a free [USDA API key](https://fdc.nal.usda.gov/api-key-signup) when asked (never commit it).
3. Outputs are saved to `MyDrive/foodvision`. If the session disconnects, run again to resume from the last checkpoint.

## Testing the food filter

Put images in `test_images/food` and `test_images/not_food`, then:

```bash
python test_filter.py
```

## Limitations

- Knows only 101 dishes. Most Egyptian food is not included: koshari was predicted as Spaghetti Bolognese with 92% confidence.
- A high confidence score does not guarantee a correct answer.
- Cannot estimate portion weight, so values are per 100 g.
- Nutrition values come from a name search, are approximate, and some dishes have no data.
- One label per image.

## Future work

Add Egyptian dishes, train at a higher resolution, add early stopping, tune the thresholds, and support multiple dishes per image.

## Team

| Role | Member |
|---|---|
| Data and Food Filter | عماد عبدالمنعم |
| Model Building and Training | محمود شعبان |
| Evaluation and Similar Foods | جورج نشات |
| Nutrition and Integration | يوسف اسلام |
|Grad-CAM (file : predictor) | محمود شحته |
|GUI (file : app.py)|يوسف احمد محمد |
