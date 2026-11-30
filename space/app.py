"""Hugging Face Space: benign vs malignant breast ultrasound lesion classification (research demo, not for diagnosis).

Loads the release build from the Hub, runs the full pipeline (lesion finder -> crop -> four networks -> stacker) and shows the
probability of malignancy, the lesion outline and a Grad-CAM map. Uploads are handled in memory; Gradio's temporary copies are
deleted after about a minute (delete_cache) and nothing is logged or stored.
"""
import glob
import os

import gradio as gr
import spaces
from huggingface_hub import snapshot_download

from lesionstack import Pipeline, render

MODEL_REPO = os.environ.get('MODEL_REPO', 'ishruq/ultrasound-lesion-classification')
folder = MODEL_REPO if os.path.isdir(MODEL_REPO) else snapshot_download(MODEL_REPO, allow_patterns=['*.json', '*.safetensors', 'examples/*.png'])
PIPE = Pipeline(folder, device='cuda' if os.environ.get('ACCELERATOR') == 'zero' else 'cpu')
EXAMPLES = sorted(glob.glob(os.path.join(folder, 'examples', '*.png')))
NOTICE = ('**Research and teaching demo only. Not a medical device and not for diagnosis or treatment decisions.** '
          'Do not upload images that identify a person.')


@spaces.GPU(duration=30)
def predict(image):
    if image is None:
        raise gr.Error('Please upload a breast ultrasound image or pick an example.')
    r = PIPE.predict(image)
    lesion, cam = render(r)
    summary = dict(prediction=r['prediction'], probability_malignant=round(r['probability_malignant'], 4),
                   threshold=round(r['threshold'], 4), lesion_found=r['lesion_found'],
                   member_probabilities={k: round(v, 4) for k, v in r['member_probabilities'].items()},
                   geometry={k: round(v, 4) for k, v in r['geometry'].items()})
    label = {'malignant': r['probability_malignant'], 'benign': 1 - r['probability_malignant']}
    return label, lesion, cam, summary


with gr.Blocks(title='Breast ultrasound lesion classification', delete_cache=(60, 60)) as demo:
    gr.Markdown('# Breast ultrasound lesion classification\nBenign vs malignant, from one B-mode image. ' + NOTICE)
    with gr.Row():
        with gr.Column():
            inp = gr.Image(type='numpy', label='Ultrasound image', sources=['upload', 'clipboard'])
            btn = gr.Button('Analyse', variant='primary')
            gr.Examples(EXAMPLES, inputs=inp, label='Examples (public CC BY 4.0 images, part of the training data)', cache_examples=False)
        with gr.Column():
            lab = gr.Label(label='Probability (decision threshold in the details below)')
            with gr.Row():
                o1 = gr.Image(label='Lesion found (green outline)')
                o2 = gr.Image(label='Grad-CAM, ConvNeXt-Tiny crop member')
            js = gr.JSON(label='Details')
    btn.click(predict, inp, [lab, o1, o2, js], api_name='predict')
    gr.Markdown('Release build of the final-year design project model (seed-42 members, external AUROC 0.904 on 2,301 images '
                'from two hospitals not used in training). Grad-CAM maps are approximate and do not prove what the model uses. '
                'Built with DINOv3. Code: github.com/ishruq1317/Ultrasound_Lesion_Classification')

if __name__ == '__main__':
    demo.launch()
