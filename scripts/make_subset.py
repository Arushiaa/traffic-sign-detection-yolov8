import zipfile, os, re, random, shutil
import numpy as np, cv2

FOLDER = r"D:\TRAFFIC SIGN"
OUT = os.path.join(FOLDER, "tsdd_subset")
N_TRAIN, N_TEST, VAL_FRAC, MAX_SIDE = 2500, 400, 0.15, 1024
random.seed(42)
PREF = {'.jpg': 0, '.jpeg': 0, '.png': 1, '.bmp': 2}

def stem(n): return os.path.splitext(os.path.basename(n))[0]

def boxes_from_text(t):
    out = []
    for line in t.splitlines():
        nums = re.findall(r'-?\d+(?:\.\d+)?', line)
        if len(nums) >= 8:
            v = [float(x) for x in nums[:8]]
            xs, ys = v[0::2], v[1::2]
            out.append((min(xs), min(ys), max(xs), max(ys)))
    return out

def open_set(img_zip, ann_zip):
    iz, az = zipfile.ZipFile(os.path.join(FOLDER, img_zip)), zipfile.ZipFile(os.path.join(FOLDER, ann_zip))
    imgs = {}
    for n in iz.namelist():
        ext = os.path.splitext(n)[1].lower()
        if n.endswith('/') or ext not in PREF: continue
        s = stem(n)
        if s not in imgs or PREF[ext] < PREF[os.path.splitext(imgs[s])[1].lower()]:
            imgs[s] = n
    anns = {stem(n): n for n in az.namelist() if n.lower().endswith('.txt')}
    keys = sorted(set(imgs) & set(anns))
    print(img_zip, '->', len(keys), 'images with labels')
    return iz, az, imgs, anns, keys

def process(k, iz, az, imgs, anns, part, name):
    img = cv2.imdecode(np.frombuffer(iz.read(imgs[k]), np.uint8), cv2.IMREAD_COLOR)
    boxes = boxes_from_text(az.read(anns[k]).decode('utf-8', 'ignore'))
    if img is None or not boxes: return False
    H, W = img.shape[:2]; s = min(1.0, MAX_SIDE / max(H, W))
    if s < 1: img = cv2.resize(img, (int(W * s), int(H * s)), interpolation=cv2.INTER_AREA)
    h, w = img.shape[:2]; lines = []
    for x1, y1, x2, y2 in boxes:
        x1, x2 = [min(max(v * s, 0), w) for v in (x1, x2)]
        y1, y2 = [min(max(v * s, 0), h) for v in (y1, y2)]
        if x2 - x1 < 2 or y2 - y1 < 2: continue
        lines.append(f"0 {(x1+x2)/2/w:.6f} {(y1+y2)/2/h:.6f} {(x2-x1)/w:.6f} {(y2-y1)/h:.6f}")
    if not lines: return False
    cv2.imwrite(f'{OUT}/images/{part}/{name}.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, 90])
    open(f'{OUT}/labels/{part}/{name}.txt', 'w').write('\n'.join(lines))
    return True

shutil.rmtree(OUT, ignore_errors=True)
for p in ('train', 'val', 'test'):
    os.makedirs(f'{OUT}/images/{p}'); os.makedirs(f'{OUT}/labels/{p}')

jobs = [("TsignDet Train Database.zip", "TsignDet Train Database Annotation.zip", N_TRAIN, "tr"),
        ("TsignDet Test Database.zip", "TsignDet Test Database Annotation.zip", N_TEST, "te")]
for img_zip, ann_zip, n_want, tag in jobs:
    iz, az, imgs, anns, keys = open_set(img_zip, ann_zip)
    random.shuffle(keys); done = skipped = 0
    for k in keys:
        if done >= n_want: break
        part = 'test' if tag == 'te' else ('val' if random.random() < VAL_FRAC else 'train')
        if process(k, iz, az, imgs, anns, part, f'{tag}_{done:05d}'): done += 1
        else: skipped += 1
        if done and done % 200 == 0 and done != getattr(process, 'last', 0):
            process.last = done; print(tag, done, 'done')
    print(tag, 'exported', done, '| skipped (no boxes/unreadable):', skipped)

# preview a few images with boxes drawn: open the "preview" folder and check they look right
os.makedirs(f'{OUT}/../tsdd_preview', exist_ok=True)
for f in random.sample(os.listdir(f'{OUT}/images/train'), 6):
    im = cv2.imread(f'{OUT}/images/train/{f}'); h, w = im.shape[:2]
    for l in open(f'{OUT}/labels/train/{f[:-4]}.txt').read().split('\n'):
        _, cx, cy, bw, bh = map(float, l.split())
        cv2.rectangle(im, (int((cx-bw/2)*w), int((cy-bh/2)*h)), (int((cx+bw/2)*w), int((cy+bh/2)*h)), (0, 0, 255), 3)
    cv2.imwrite(f'{OUT}/../tsdd_preview/{f}', im)

open(f'{OUT}/data.yaml', 'w').write("path: /content/tsdd\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n  0: sign\n")
shutil.make_archive(os.path.join(FOLDER, 'tsdd_subset'), 'zip', OUT)
print('Done ->', os.path.join(FOLDER, 'tsdd_subset.zip'))