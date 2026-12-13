"""Release check: load the published model, run one example image, compare with the stored reference result.
Model source: the Hugging Face repo (default) or a local folder in LESIONSTACK_MODEL."""
import os

import numpy as np

from lesionstack import DEFAULT_REPO, Pipeline

MODEL = os.environ.get('LESIONSTACK_MODEL', DEFAULT_REPO)
EXAMPLE = 'examples/busuclm_CRCI_001_malignant.png'      # BUS-UCLM, CC BY 4.0, biopsy-confirmed malignant
REFERENCE = 0.955                                         # release build on CPU (website/examples/examples.json)


def example_path():
    if os.path.isdir(MODEL):
        return os.path.join(MODEL, EXAMPLE)
    from huggingface_hub import hf_hub_download
    return hf_hub_download(MODEL, EXAMPLE)


def test_one_example():
    pipe = Pipeline.from_pretrained(MODEL, device='cpu')
    r = pipe.predict(example_path())
    assert r['lesion_found']
    assert r['prediction'] == 'malignant'
    assert abs(r['probability_malignant'] - REFERENCE) < 0.01, r['probability_malignant']
    assert r['gradcam'].shape == (256, 256) and np.isfinite(r['gradcam']).all()
    assert r['input_warnings'] == []
    assert pipe.predict(np.zeros((300, 400), np.uint8), explain=False)['input_warnings']    # blank picture -> warning
