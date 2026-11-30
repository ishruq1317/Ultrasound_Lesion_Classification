"""Stored example results for the website (shown at once, before the live demo answers).

    python website/make_examples.py [MODEL_REPO_OR_FOLDER]

Runs the release build on the three CC BY example images from the model repo and writes website/examples/: a small copy of each
input, the lesion-outline and Grad-CAM panels, and examples.json.
"""
import glob, json, os, sys
import numpy as np
from PIL import Image
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..'))
from lesionstack import DEFAULT_REPO, Pipeline, render

MODEL = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_REPO
SOURCES = {'busbra': 'BUS-BRA (Brazil), CC BY 4.0', 'breast': 'BrEaST-Lesions_USG (Poland), CC BY 4.0', 'busuclm': 'BUS-UCLM (Spain), CC BY 4.0'}
if os.path.isdir(MODEL):
    folder = MODEL
else:
    from huggingface_hub import snapshot_download
    folder = snapshot_download(MODEL, allow_patterns=['*.json', '*.safetensors', 'examples/*.png'])
pipe = Pipeline(folder, device='cpu')
out_dir = os.path.join(HERE, 'examples'); os.makedirs(out_dir, exist_ok=True)
rows = []
for f in sorted(glob.glob(os.path.join(folder, 'examples', '*.png'))):
    name = os.path.basename(f)[:-4]
    r = pipe.predict(f)
    im = Image.open(f).convert('RGB'); im.thumbnail((480, 480)); im.save(os.path.join(out_dir, f'{name}.jpg'), quality=88)
    Image.open(f).save(os.path.join(out_dir, f'{name}.png'))      # original pixels, sent to the live model
    for img, tag in zip(render(r), ('lesion', 'gradcam')):
        Image.fromarray(img).save(os.path.join(out_dir, f'{name}_{tag}.jpg'), quality=90)
    rows.append(dict(id=name, image=f'examples/{name}.jpg', original=f'examples/{name}.png', lesion=f'examples/{name}_lesion.jpg', gradcam=f'examples/{name}_gradcam.jpg',
                     source=SOURCES[name.split('_')[0]], reference=name.rsplit('_', 1)[1], prediction=r['prediction'],
                     probability_malignant=round(r['probability_malignant'], 3), threshold=round(r['threshold'], 3),
                     members={k: round(v, 3) for k, v in r['member_probabilities'].items()}))
    print(rows[-1]['id'], rows[-1]['prediction'], rows[-1]['probability_malignant'])
json.dump(rows, open(os.path.join(out_dir, 'examples.json'), 'w'), indent=1)
