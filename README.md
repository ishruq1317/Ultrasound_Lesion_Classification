# Breast Ultrasound Lesion Classification

[![Live demo](https://img.shields.io/badge/%F0%9F%A4%97%20Live%20demo-Hugging%20Face%20Space-ffcc4d)](https://huggingface.co/spaces/ashik1236/ultrasound-lesion-classification)
[![Model](https://img.shields.io/badge/%F0%9F%A4%97%20Model-weights%20and%20card-ff9d00)](https://huggingface.co/ishruq/ultrasound-lesion-classification)
[![Website](https://img.shields.io/badge/Website-project%20page-000000?logo=vercel)](https://ultrasound-lesion-classification.vercel.app)
[![External AUROC](https://img.shields.io/badge/external%20AUROC%20%28release%20build%29-0.904-2b6cb0)](#main-results)
[![Python](https://img.shields.io/badge/python-3.10%E2%80%933.13-3776ab?logo=python&logoColor=white)](#install)
[![Code licence](https://img.shields.io/badge/code-MIT-2ea44f)](LICENSE)
[![Weights licence](https://img.shields.io/badge/weights-DINOv3%20License-6e7781)](https://ai.meta.com/resources/models-and-libraries/dinov3-license/)

Benign vs malignant classification of breast lesions in B-mode ultrasound, built to keep working on images from hospitals and
countries it has not seen. Final Year Design Project, Department of CSE, Daffodil International University (2026), by
Hasin Ishruq and Ananya Tabassum.

**Links:** [Live demo](https://huggingface.co/spaces/ashik1236/ultrasound-lesion-classification) · [Model on Hugging Face](https://huggingface.co/ishruq/ultrasound-lesion-classification) ·
[Website](https://ultrasound-lesion-classification.vercel.app) · Paper: coming soon

> **Not for clinical use.** This is research code and a research model. It is not a medical device and must not be used for
> diagnosis, screening, triage or any decision about a person. See [What the model must not be used for](#what-the-model-must-not-be-used-for).

## What it does

From one ultrasound image the system

1. removes everything outside the scan region (text, labels, rulers) and checks that the picture looks like a B-mode breast
   ultrasound scan; anything else (photos, documents, drawings, other kinds of scans) is rejected and not analysed
   ([Ultrasound check](#ultrasound-check));
2. finds the lesion with a U-Net lesion finder;
3. cuts a square crop around the lesion and scores it with three fine-tuned networks (DINOv3 ViT-Large/16, ConvNeXt-Tiny,
   DenseNet-121), and scores the whole scan with a fourth (ConvNeXt-Tiny);
4. combines the four scores with the lesion's size, shape and depth in a logistic-regression stacker, giving a probability of
   malignancy and a benign/malignant decision at a threshold fixed on validation data;
5. shows a Grad-CAM map of the ConvNeXt-Tiny crop network as a visual explanation.

It was developed on five public datasets from five countries with leave-one-country-out validation, chosen by a rule written down
before the experiments, and then tested once on a sealed external dataset.

```mermaid
flowchart LR
    A["Input image"] --> B["Scan-region mask,<br/>harmonisation"]
    B --> U{"Looks like breast<br/>ultrasound?"}
    U -- no --> R["Rejected,<br/>not analysed"]
    U -- yes --> C["U-Net lesion finder<br/>(ConvNeXt-Tiny encoder)"]
    C --> D["Square lesion crop"]
    D --> E1["DINOv3 ViT-L/16"]
    D --> E2["ConvNeXt-Tiny"]
    D --> E3["DenseNet-121"]
    U -- yes --> G["ConvNeXt-Tiny<br/>(whole scan)"]
    C --> H["Lesion geometry<br/>area, aspect, depth"]
    E1 & E2 & E3 --> M["Mean crop score"]
    M & G & H --> S["Logistic-regression<br/>stacker"]
    S --> P["Probability of malignancy<br/>and decision"]
    E2 -.-> X["Grad-CAM map"]
```

## Example

| Input (BUS-UCLM, Spain, CC BY 4.0) | Lesion found | Grad-CAM, ConvNeXt-Tiny crop network |
|:---:|:---:|:---:|
| <img src="website/examples/busuclm_CRCI_001_malignant.jpg" height="210" alt="Breast ultrasound input image"> | <img src="website/examples/busuclm_CRCI_001_malignant_lesion.jpg" height="210" alt="Lesion outline found by the U-Net"> | <img src="website/examples/busuclm_CRCI_001_malignant_gradcam.jpg" height="210" alt="Grad-CAM heat map"> |

Reference label: malignant. Model output: **malignant**, probability of malignancy 0.955 (decision threshold 0.43). This image is part
of the development data, so it shows what the output looks like, not how accurate the model is. Try your own image in the
[live demo](https://huggingface.co/spaces/ashik1236/ultrasound-lesion-classification).

## Main results

| Evaluation | Result (AUROC) |
|---|---|
| Leave-one-country-out development, mean over 5 countries (thesis system F) | 0.902 |
| Sealed external test, 2,301 images, two Chinese hospitals (thesis system F) | 0.910 (95 % CI 0.896 to 0.925) |
| Same external test, **published release build** (seed-42 weights) | **0.904 (95 % CI 0.890 to 0.919)** |
| Same external test, two radiologists' BI-RADS categories | 0.891 and 0.880 |

The thesis system averaged every network over three training seeds and included one more network; only the seed-42 checkpoints
were saved, so the published model is a release build of the same design. Its external result was computed after unblinding, from
predictions saved during the project, and is not part of the pre-registered analysis (`evaluation/build_release.py`). Summary tables
are in [`results/`](results/), the pre-registration and its amendments in [`docs/`](docs/).

## Ultrasound check

Only B-mode breast ultrasound images are analysed. Any other picture is rejected before the lesion finder runs, and no
prediction is made (`accepted` is `False`, with the reasons in `rejection_reasons`). An image is rejected when

- its texture is too far from the development scans: the channel mean and standard deviation of the feature maps after the
  first stage of the whole-scan ConvNeXt-Tiny (192 values; speckle and contrast), scored by the Mahalanobis distance from all
  4,521 development images. The threshold (23.1) was set on the development data only: each dataset was scored by a check
  fitted on the other four, and the threshold is the 99th percentile of those held-out distances; or
- it is clearly coloured (more than a quarter of the pixels), or mostly bright (more than half of the pixels).

An accepted scan in which the lesion finder finds no clear lesion is still analysed, with a warning in `input_warnings`.

| Images | Rejected |
|---|---|
| Development scans, each scored by a check fitted without its own dataset | 1.0 % |
| Sealed external test set, all 2,405 breast scans (two hospitals) | 0.2 % (4 images) |
| Liver ultrasound (not breast), 600 images | 23.8 % |
| 42 photos (landscapes, objects), each in colour, grey and dark grey, 126 | 100 % |
| The same photos cropped, blurred, inverted or heavily compressed, 168 | 100 % |
| Figures, charts and slides of the thesis and paper, 268 | 100 % |
| Blank, noise, gradient, checkerboard, text, a speckle pattern with a dark blob, an MRI slice, 12 | 100 % |

The check only knows what the training scans look like. It has not been tested on X-ray, CT or ultrasound of other organs
besides the liver, and an accepted image is not proof that it is a breast ultrasound scan. Build it with
`evaluation/build_ultrasound_check.py`.

## Install

Python 3.10 to 3.13.

```bash
git clone https://github.com/ishruq1317/Ultrasound_Lesion_Classification.git
cd Ultrasound_Lesion_Classification
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

## Run on one example

The weights (about 800 MB) download from Hugging Face on first use.

```bash
python -c "from huggingface_hub import hf_hub_download as d; print(d('ishruq/ultrasound-lesion-classification', 'examples/busuclm_CRCI_001_malignant.png', local_dir='.'))"
python -m lesionstack examples/busuclm_CRCI_001_malignant.png --save-figure result.png
```

It prints the prediction, the probability of malignancy, the threshold, each network's probability and the lesion geometry, and
saves the lesion outline and Grad-CAM map to `result.png`. In Python:

```python
from lesionstack import Pipeline
pipe = Pipeline.from_pretrained('ishruq/ultrasound-lesion-classification')
r = pipe.predict('image.png')
if r['accepted']:
    print(r['prediction'], round(r['probability_malignant'], 3))
else:                                   # not a breast ultrasound image: no prediction is made
    print('rejected:', ' '.join(r['rejection_reasons']))
```

Release test (downloads the model, runs one example, compares with the stored result): `python -m pytest tests`

## Reproduce the results

Training ran as Kaggle GPU notebooks; the analysis runs on a CPU. You need the datasets below (they are not redistributed here).

1. **Data.** Download the five development datasets and the GDPH&SYSUCC test set into `data/Breast_US/` (or set `BREAST_RAW`),
   using the folder names in `training/build_breast_bundle.py` and `training/build_lockbox_bundle.py`.
2. **Bundles.** `python training/build_breast_bundle.py`, `python training/add_square_roi.py`, `python training/build_seg_bundle.py`,
   `python training/build_lockbox_bundle.py` (blinds the test set and seals its labels).
3. **Training.** Upload the bundles as private Kaggle datasets and generate the notebooks with
   `KAGGLE_OWNER=<your Kaggle username> python training/make_kernels.py <job>`: `b13` (lesion finder), then
   `python training/build_lockbox_crops.py`, then `b16` (leave-one-country-out), `b14` (final all-data models), `b15` and `b17`
   (in-domain benchmarks). `training/liverlib.py` is the training library used by every notebook.
4. **Analysis.** Put each notebook's output in `results/breast/<job>/` and run, from `evaluation/`: `geometry_auto.py`,
   `final_system.py` (leave-one-country-out table and the registered choice), `lockbox_eval.py freeze` then `lockbox_eval.py unblind`
   (external test), `indomain_eval.py`, `lockbox_indomain_eval.py`, `benchmark_comparison.py` and `thesis_tables.py`.
5. **Release build.** `python evaluation/build_release.py --pipeline <project folder> --out <model folder>`, then
   `python evaluation/build_ultrasound_check.py --model <model folder> --manifest <breast_bundle/manifest.csv>` (ultrasound check).

Seeds, splits and every setting are written into each notebook's `jobs.json`; GPU results can differ slightly between runs.
Only machine paths and Kaggle account names were changed in the copied scripts.

## Repository layout

```
lesionstack/   inference package: preprocessing, lesion finder, crops, geometry, networks, stacker, Grad-CAM
training/      scripts that built the data bundles and trained every network (Kaggle notebooks)
evaluation/    model selection, external test, in-domain benchmarks, statistics, release build, ultrasound check
results/       summary tables of the thesis results
docs/          pre-registration and amendments (with SHA-256 hashes written before the experiments)
space/         Gradio demo for Hugging Face Spaces
website/       static project website (Vercel)
tests/         release test
scripts/       key scanner run before every push or upload
```

How to redeploy the model, the Space and the website: [DEPLOY.md](DEPLOY.md).

## Data and licences

| Dataset | Country | Licence | Use here |
|---|---|---|---|
| [BUS-BRA](https://zenodo.org/records/8231412) | Brazil | CC BY 4.0 | development; one example image |
| [BrEaST-Lesions_USG](https://www.cancerimagingarchive.net/collection/breast-lesions-usg/) | Poland | CC BY 4.0 | development; one example image |
| [BUSI](https://doi.org/10.1016/j.dib.2019.104863) | Egypt | no licence stated by the authors | development only, no images shared |
| [BUSI-WHU](https://data.mendeley.com/datasets/k6cpmwybk3/3) | China | CC BY 4.0 | development |
| [BUS-UCLM](https://data.mendeley.com/datasets/7fvgj4jsp7/3) | Spain | CC BY 4.0 | development; one example image |
| [GDPH&SYSUCC](https://github.com/yuhaomo/HoVerTrans) | China | no licence stated | sealed external test only, nothing shared |

Pretrained starting weights: DINOv3 ViT-L/16 (DINOv3 License), ConvNeXt-Tiny and DenseNet-121 from timm (Apache-2.0).

**Code licence:** MIT ([LICENSE](LICENSE)). **Model licence:** the published weights include a DINOv3 derivative and are under the
[DINOv3 License](https://ai.meta.com/resources/models-and-libraries/dinov3-license/). Built with DINOv3. Third-party notices: [NOTICE](NOTICE).

## What the model must not be used for

- Diagnosis, screening, triage, second opinions or any other decision about a real person.
- Replacing or overruling a clinician, or being presented to patients as a medical result.
- Images other than B-mode breast ultrasound with one visible lesion. The [ultrasound check](#ultrasound-check) rejects most
  other pictures, but it is not a guarantee: an image it accepts is not proof that the image is a breast ultrasound scan.
- Claims about performance on a new hospital, scanner or population without a new evaluation there.

## How to cite

```bibtex
@misc{ishruq2026breastus,
  title  = {Generalisable Breast Ultrasound Lesion Classification with a Stacked Deep Learning Ensemble},
  author = {Ishruq, Hasin and Tabassum, Ananya},
  year   = {2026},
  note   = {Final Year Design Project, Department of CSE, Daffodil International University},
  url    = {https://github.com/ishruq1317/Ultrasound_Lesion_Classification}
}
```

Please also cite the datasets you use (see the table above). Journal paper: coming soon.

## Contact

Hasin Ishruq · ishruq23105101317@diu.edu.bd
Ananya Tabassum · tabassum23105101488@diu.edu.bd
