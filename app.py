"""Traffic sign detection (YOLOv8) + classification (CNN) served with Flask.

Run:  python app.py   ->  open http://localhost:5000
Expects these files in ./models :  best.pt, cnn_best2.keras, class_names.json
"""
import os, json, base64
import cv2
import numpy as np
import tensorflow as tf
tf.config.set_visible_devices([], 'GPU')   # CNN on CPU; YOLO still uses a GPU if available
from tensorflow import keras
from flask import Flask, request, render_template_string
from ultralytics import YOLO

MODELS = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'models')
det = YOLO(os.path.join(MODELS, 'best.pt'))
cnn = keras.models.load_model(os.path.join(MODELS, 'cnn_best2.keras'))
class_names = json.load(open(os.path.join(MODELS, 'class_names.json')))


def pad_box(x1, y1, x2, y2, W, H, pad=0.08):
    p = int(pad * max(x2 - x1, y2 - y1))
    return max(0, x1 - p), max(0, y1 - p), min(W, x2 + p), min(H, y2 + p)


def predict(img, conf=0.25, min_cls_conf=0.5):
    """Detect signs, classify each crop, return (annotated image, list of labels)."""
    H, W = img.shape[:2]
    res = det.predict(img, conf=conf, imgsz=1024, verbose=False)[0]
    crops, boxes = [], []
    for b in res.boxes:
        x1, y1, x2, y2 = pad_box(*map(int, b.xyxy[0].tolist()), W, H)
        if x2 - x1 < 3 or y2 - y1 < 3:
            continue
        crops.append(cv2.cvtColor(cv2.resize(img[y1:y2, x1:x2], (64, 64)), cv2.COLOR_BGR2RGB))
        boxes.append((x1, y1, x2, y2))

    out, labels = img.copy(), []
    fs = max(0.6, W / 1400)
    th = max(1, int(fs * 2))
    if crops:
        for (x1, y1, x2, y2), pr in zip(boxes, cnn.predict(np.array(crops), verbose=0)):
            if pr.max() >= min_cls_conf:
                label = f"Class {class_names[int(pr.argmax())]} ({pr.max():.2f})"
            else:
                label = "unknown sign"
            labels.append(label)
            (tw, thh), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, fs, th)
            tx = min(x1, W - tw - 4)
            ty = max(thh + 6, y1 - 8)
            cv2.rectangle(out, (x1, y1), (x2, y2), (0, 255, 0), max(2, th + 1))
            cv2.rectangle(out, (tx - 2, ty - thh - 4), (tx + tw + 2, ty + 4), (0, 0, 0), -1)
            cv2.putText(out, label, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 255, 0), th)
    return out, labels


PAGE = """<!doctype html><title>Traffic Sign Detector</title>
<style>body{font-family:sans-serif;max-width:900px;margin:30px auto;text-align:center}
img{max-width:100%;border-radius:8px}button{padding:8px 18px}</style>
<h2>Traffic Sign Detection &amp; Classification</h2>
<form method=post enctype=multipart/form-data><input type=file name=file accept=image/* required>
<button>Detect</button></form>
{% if img %}<h3>{{ labels|length }} sign(s) found</h3>
<ul style="list-style:none">{% for l in labels %}<li>{{ l }}</li>{% endfor %}</ul>
<img src="data:image/jpeg;base64,{{ img }}">{% endif %}"""

app = Flask(__name__)


@app.route('/', methods=['GET', 'POST'])
def home():
    if request.method == 'POST':
        im = cv2.imdecode(np.frombuffer(request.files['file'].read(), np.uint8), cv2.IMREAD_COLOR)
        if im is None:
            return render_template_string(PAGE, img=None, labels=[])
        out, labels = predict(im)
        img_b64 = base64.b64encode(cv2.imencode('.jpg', out)[1]).decode()
        return render_template_string(PAGE, img=img_b64, labels=labels)
    return render_template_string(PAGE, img=None, labels=[])


if __name__ == '__main__':
    app.run(host='127.0.0.1', port=5000)
