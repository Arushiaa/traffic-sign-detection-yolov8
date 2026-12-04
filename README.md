# Traffic Sign Detection & Classification (YOLOv8 + CNN)

A two-stage pipeline that finds traffic signs in a street scene and then identifies each one.
Upload an image to a local Flask web app and get back the image with boxes and class labels.

![Demo](docs/demo.png)

## How it works

```
street image ──► YOLOv8n detector ──► crop each box ──► CNN classifier ──► boxes + class labels
                 (finds "sign")        (8% padding,      (58 sign classes)
                                        64x64)
```

1. **Detection:** YOLOv8n, trained as a single-class detector ("sign") on full street scenes.
2. **Classification:** a small custom CNN classifies each cropped sign into one of 58 classes.
3. **Deployment:** a Flask app (HTML + CSS) runs the full pipeline on a local server.

Splitting detection and classification lets each model be trained on the dataset that suits it.
Signs with a low classifier confidence (< 0.5) are shown as `unknown sign`.

## Datasets

Both are from the Chinese Traffic Sign Database (supported by NSFC Grant 61271306).
Add the official citation from the dataset page here.

| Dataset | Used for | Contents |
|---|---|---|
| **TSRD** (Traffic Sign Recognition Database) | CNN classifier | 6,164 cropped sign images, 58 categories (4,170 train / 1,994 test) |
| **TSDD** (Traffic Sign Detection Database) | YOLO detector | 10,000 full traffic scenes with sign boxes, varied weather, lighting and motion blur |

**Preprocessing**
- TSRD: signs cropped using the annotated boxes (8% padding), resized to 64x64. The training set was split 85/15 into train/validation; the official test set is kept for testing.
- TSDD: a random subset of 2,500 training images (2,108 train / 392 val) and 400 test images, resized to a longest side of 1024 px, with box labels converted to YOLO format (`scripts/make_subset.py`). The full dataset is about 18 GB and does not fit free Colab/Drive limits.

Datasets are not included in this repo.

## Results

| Model | Evaluated on | Result |
|---|---|---|
| CNN classifier | TSRD test crops (1,994) | **87.9 %** accuracy |
| YOLOv8n detector | TSDD test subset (400 images, 720 signs) | **mAP50 0.801**, mAP50-95 0.334, precision 0.855, recall 0.852 |

Validation scores were higher (classifier 98-100 %, detector mAP50 0.878) because the validation split shares images with the training distribution. The test numbers above are the honest ones.

**Training setup:** Google Colab free tier (T4 GPU). YOLOv8n, image size 1024, 30 epochs (about 35 min). CNN: 3 conv blocks with batch norm, 64x64 input, rotation/zoom/translation/contrast augmentation (no horizontal flips, since left/right signs differ).

## Limitations

- The classifier only knows the 58 TSRD classes. Other signs (for example large blue road-name boards) can be boxed by the detector and still receive a confident but wrong class label.
- The most common confusions are between near-identical mirror-image warning signs (for example classes 43 and 44).
- Small or distant signs have lower confidence.
- The detector was trained on a subset of TSDD, so more data would likely improve it.

## Run locally

```bash
git clone https://github.com/<your-username>/<repo-name>.git
cd <repo-name>
python -m venv venv
venv\Scripts\activate          # Windows  (Linux/macOS: source venv/bin/activate)
pip install -r requirements.txt
python app.py
```

Open http://localhost:5000, upload a street photo, and click **Detect**.

The trained weights are in `models/` (`best.pt`, `cnn_best2.keras`, `class_names.json`).

## Repository structure

```
├── app.py                       Flask app (detection + classification)
├── models/                      Trained weights and class list
├── notebooks/                   Colab notebook with training and evaluation code
├── scripts/make_subset.py       Builds the resized TSDD subset in YOLO format
├── docs/                        Screenshots
├── requirements.txt
└── README.md
```

## Reproducing the training

1. Download TSRD and TSDD and keep the original zips.
2. Run `scripts/make_subset.py` (edit `FOLDER` at the top) to build `tsdd_subset.zip`.
3. Open the notebook in Colab: build the TSRD crops, train the CNN, then train YOLOv8 on the TSDD subset.
4. Copy the resulting `best.pt`, `cnn_best2.keras` and `class_names.json` into `models/`.

## Author

Arushia Harish, IIT Kanpur
