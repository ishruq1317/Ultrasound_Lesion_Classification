# Deploying and redeploying

No key is stored in this repository. Each tool uses its own login. Run every command from the repository root.

## Before any push or upload: scan for keys

```bash
python scripts/scan_secrets.py . --git          # files git would commit
python scripts/scan_secrets.py <model folder>   # before uploading model files
```
The scanner prints only file and line, never the key. It must report `findings: 0`.

## Hugging Face model

```bash
hf auth login                                   # paste a write token when asked; it is stored in your user profile, not here
hf upload ishruq/ultrasound-lesion-classification <model folder> . --commit-message "Update model files"
```

## Hugging Face Space (Gradio on ZeroGPU)

The demo runs on the Hugging Face account `ashik1236` (a free account older than 30 days can host ZeroGPU Spaces); log in with a write token of that account. The model stays on `ishruq`.

```bash
# first time only
hf repos create ashik1236/ultrasound-lesion-classification --type space --sdk gradio --flavor zero-a10g
# every update: the app files and the inference package
hf upload ashik1236/ultrasound-lesion-classification space . --type space --commit-message "Update app"
hf upload ashik1236/ultrasound-lesion-classification lesionstack lesionstack --type space --exclude "__pycache__/*" --commit-message "Update package"
```

The package includes `lesionstack/ultrasound_check.npz` (the check that rejects non-ultrasound pictures). It is tied to the
whole-image network: if that network's weights change, rebuild it with `evaluation/build_ultrasound_check.py` before uploading.

The Space reads the public model repo, so it needs no secret. If the model repo is private, add a read token as the Space secret
`HF_TOKEN` (Space settings → Variables and secrets), never in a file.

## Website (Vercel)

The site is static (`website/`) and calls the public Space, so it needs no key and no environment variables.

```bash
cd website
npx vercel@66.6.0 login                         # once, in the browser
npx vercel@66.6.0 deploy --prod --yes           # deploy the current folder to production
```

Stored example results shown on the site are made with `python website/make_examples.py` (needs the model).
To test the site against a local copy of the demo, open it with `?space=http://127.0.0.1:7860/`.
