"""python -m lesionstack IMAGE [--model REPO_OR_FOLDER] [--save-figure out.png]"""
import argparse
import json

import numpy as np
from PIL import Image

from .pipeline import DEFAULT_REPO, Pipeline, render

ap = argparse.ArgumentParser(description='Benign vs malignant breast ultrasound lesion classification (research use only).')
ap.add_argument('image')
ap.add_argument('--model', default=DEFAULT_REPO, help='Hugging Face repo id or local folder with config.json + weights')
ap.add_argument('--save-figure', help='save the lesion outline and Grad-CAM panels side by side')
a = ap.parse_args()
res = Pipeline.from_pretrained(a.model).predict(a.image, explain=bool(a.save_figure))
print(json.dumps({k: v for k, v in res.items() if not isinstance(v, np.ndarray)}, indent=1))
if a.save_figure and res["accepted"]:                                   # a rejected image has no lesion outline or map
    Image.fromarray(np.hstack(render(res))).save(a.save_figure)
