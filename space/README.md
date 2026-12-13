---
title: Breast Ultrasound Lesion Classification
emoji: 🩺
colorFrom: indigo
colorTo: purple
sdk: gradio
sdk_version: 6.32.0
python_version: '3.12'
app_file: app.py
pinned: false
license: other
license_name: dinov3-license
license_link: https://ai.meta.com/resources/models-and-libraries/dinov3-license/
models:
  - ishruq/ultrasound-lesion-classification
short_description: Benign vs malignant breast ultrasound (research demo)
---

# Breast ultrasound lesion classification (research demo)

Runs the release build of the model in [ishruq/ultrasound-lesion-classification](https://huggingface.co/ishruq/ultrasound-lesion-classification):
an automatic lesion finder, four networks on the lesion crop and the whole image, and a stacker that also uses lesion size, shape and depth.
Only B-mode breast ultrasound images are analysed; other pictures (photos, documents, other scans) are rejected.

**Research and teaching only. Not a medical device and not for diagnosis or treatment decisions.**
Uploads are processed in memory; temporary copies are deleted after about a minute and nothing is stored or logged.

Code: https://github.com/ishruq1317/Ultrasound_Lesion_Classification · Built with DINOv3.
