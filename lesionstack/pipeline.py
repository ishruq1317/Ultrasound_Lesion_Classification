"""End-to-end inference of the release build: one breast ultrasound image -> probability of malignancy.

image -> grey -> harmonise (256 'whole') -> lesion finder (U-Net, flip TTA) -> lesion box + geometry
      -> square lesion crop ('sq') -> crop members B (DINOv3 ViT-L/16), C (ConvNeXt-Tiny), D (DenseNet-121), flip TTA
      -> whole-image member G (ConvNeXt-Tiny) on 'whole', flip TTA
      -> logistic stacker on [mean logit of B, C, D, logit of G, geo_area, geo_aspect, geo_depth] -> probability
Grad-CAM of member C on the crop is returned as the visual explanation (as in the thesis).
"""
import json
import os

import cv2
import numpy as np
import torch
from PIL import Image
from safetensors.torch import load_file

from .geometry import GEO, features, lesion_box
from .models import LesionNet, UNet, eval_transform, seg_prep
from .preprocess import S, harmonise, square_crop, to_gray, whole_box_to_orig

DEFAULT_REPO = 'ishruq/ultrasound-lesion-classification'


def _load(model, path):
    sd = {k: v.float() for k, v in load_file(path).items()}
    r = model.load_state_dict(sd, strict=False)
    assert not r.missing_keys and not r.unexpected_keys, (path, r.missing_keys[:3], r.unexpected_keys[:3])
    return model.eval()


def read_image(image, grey=True):
    """Path, PIL image or numpy array -> uint8 grey array (grey=False: uint8 grey or RGB array, before the grey conversion)."""
    if isinstance(image, (str, os.PathLike)):
        image = Image.open(image)
    if isinstance(image, Image.Image):
        image = np.array(image.convert('RGB') if image.mode not in ('L', 'RGB', 'RGBA') else image)
    image = np.asarray(image)
    if image.dtype != np.uint8:
        image = np.clip(image, 0, 255).astype(np.uint8)
    if not grey:
        return image[..., :3] if image.ndim == 3 else image
    return to_gray(image)


# Input check. On the 6,370 lesion images of the six study datasets the largest values were 0.17 (colour) and 0.43 (bright).
COLOUR_FRAC, BRIGHT_FRAC = 0.25, 0.5
US_CHECK = os.path.join(os.path.dirname(__file__), 'ultrasound_check.npz')    # built by evaluation/build_ultrasound_check.py


def input_problems(rgb, g):
    """Simple reasons why the input is not a breast ultrasound image; empty list = none found."""
    p = []
    if rgb.ndim == 3 and (rgb.max(2).astype(np.int16) - rgb.min(2) > 30).mean() > COLOUR_FRAC:
        p.append('The image has a lot of colour, but breast ultrasound (B-mode) images are grey.')
    if (g > 200).mean() > BRIGHT_FRAC:
        p.append('Most of the image is bright, unlike an ultrasound scan.')
    return p


@torch.no_grad()
def texture_stats(member, whole, device='cpu'):
    """Features of the ultrasound check: channel mean and std after the first stage of a ConvNeXt member (texture, e.g. speckle)."""
    fm = member.streams[0].m                                  # ConvNeXt inputs need no re-normalisation (FeatureMap.renorm is False)
    a = fm.stages[0](fm.stem(eval_transform(torch.as_tensor(whole, device=device)[None])))
    return torch.cat([a.mean((2, 3)), a.std((2, 3))], 1)[0].cpu().numpy()


class Pipeline:
    def __init__(self, folder, device=None):
        self.device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
        self.cfg = json.load(open(os.path.join(folder, 'config.json')))
        self.seg = _load(UNet(), os.path.join(folder, self.cfg['lesion_finder']['file'])).to(self.device)
        self.members = {k: _load(LesionNet(m['backbone']), os.path.join(folder, m['file'])).to(self.device)
                        for k, m in self.cfg['members'].items()}
        st = self.cfg['stacker']
        self.st_mean, self.st_scale = np.array(st['mean']), np.array(st['scale'])
        self.st_coef, self.st_b, self.st_fill = np.array(st['coef']), float(st['intercept']), np.array(st['nan_fill'])
        self.threshold = float(self.cfg['threshold'])
        us = np.load(US_CHECK)
        assert str(us['member_sha256']) == self.cfg['members'][self.cfg['whole_member']]['source_sha256'], \
            'ultrasound_check.npz was fitted on a different whole-image member; rebuild it'
        self.us_mean, self.us_prec, self.us_threshold = us['mean'], us['precision'], float(us['threshold'])

    @classmethod
    def from_pretrained(cls, repo_or_folder=DEFAULT_REPO, revision=None, device=None):
        if os.path.isdir(repo_or_folder):
            return cls(repo_or_folder, device)
        from huggingface_hub import snapshot_download
        folder = snapshot_download(repo_or_folder, revision=revision, allow_patterns=['*.json', '*.safetensors'])
        return cls(folder, device)

    @torch.no_grad()
    def _lesion_prob(self, whole):
        x = torch.as_tensor(whole, device=self.device).float().div(255)[None, None]
        p = torch.sigmoid(self.seg(seg_prep(x).to(self.device))) + torch.sigmoid(self.seg(seg_prep(x.flip(-1)).to(self.device))).flip(-1)
        p = (p / 2)[0, 0].cpu().numpy()
        return np.round(p * 255).astype(np.float32) / 255     # the thesis stored lesion maps as uint8 (prob x 255); same here

    @torch.no_grad()
    def _logit(self, key, img):
        xb = torch.as_tensor(img, device=self.device)[None]
        m = self.members[key]
        return float((m(eval_transform(xb)) + m(eval_transform(xb, hflip=True)))[0, 0] / 2)

    def ultrasound_distance(self, whole):
        """Mahalanobis distance of the image's texture statistics from those of the development images (larger = less alike)."""
        d = texture_stats(self.members[self.cfg['whole_member']], whole, self.device) - self.us_mean
        return float(np.sqrt(d @ self.us_prec @ d))

    def _gradcam(self, key, img, sign=1):
        """Grad-CAM on the member's last feature map; sign=+1 shows evidence for malignant, -1 for benign (as in the thesis figure)."""
        m, store = self.members[key], {}

        def hook(mod, i, o):                                  # must return None, or it replaces the output
            o.retain_grad(); store['a'] = o
        h = m.streams[0].register_forward_hook(hook)
        try:
            with torch.enable_grad():
                out = m(eval_transform(torch.as_tensor(img, device=self.device)[None]).requires_grad_(True))[:, 0]
                out.sum().backward()
        finally:
            h.remove()
        a = store['a']; w = a.grad.mean((2, 3), keepdim=True)
        cam = torch.relu(sign * (w * a).sum(1, keepdim=True)).detach()
        cam = torch.nn.functional.interpolate(cam, size=(S, S), mode='bilinear', align_corners=False)[0, 0].cpu().numpy()
        m.zero_grad(set_to_none=True)
        return cam / cam.max() if cam.max() > 0 else cam

    def predict(self, image, explain=True, check=True):
        """check=True: an image that fails the ultrasound check is not analysed (accepted=False, rejection_reasons)."""
        rgb = read_image(image, grey=False)
        g = to_gray(rgb)
        whole, hbox, _ = harmonise(g, S, return_mask=True)
        dist = self.ultrasound_distance(whole)
        problems = input_problems(rgb, g)
        if dist > self.us_threshold:
            problems.append('It does not look like the breast ultrasound scans the model was trained on.')
        if check and problems:
            return dict(accepted=False, rejection_reasons=problems, ultrasound_distance=dist, ultrasound_threshold=self.us_threshold)
        prob_map = self._lesion_prob(whole)
        box, fallback = lesion_box(prob_map)
        geo = features(prob_map, whole)
        Y0, Y1, X0, X1 = hbox if box is None else whole_box_to_orig(box, hbox)
        mk = np.zeros(g.shape, bool); mk[Y0:Y1, X0:X1] = True
        sq, _ = square_crop(g, mk)
        crop_keys, wk = self.cfg['crop_members'], self.cfg['whole_member']
        logits = {k: self._logit(k, sq) for k in crop_keys}
        logits[wk] = self._logit(wk, whole)
        x = np.array([np.mean([logits[k] for k in crop_keys]), logits[wk]] + [geo[k] for k in GEO], dtype=float)
        x = np.where(np.isnan(x), self.st_fill, x)
        z = float(((x - self.st_mean) / self.st_scale) @ self.st_coef + self.st_b)
        p = float(1 / (1 + np.exp(-z)))
        out = dict(accepted=not problems, probability_malignant=p, threshold=self.threshold, prediction='malignant' if p >= self.threshold else 'benign',
                   member_probabilities={k: float(1 / (1 + np.exp(-v))) for k, v in logits.items()}, member_logits=logits,
                   geometry={k: geo[k] for k in GEO}, lesion_found=box is not None, lesion_box_fallback=bool(fallback),
                   lesion_box_original=[int(Y0), int(Y1), int(X0), int(X1)], whole=whole, lesion_map=prob_map, crop=sq,
                   ultrasound_distance=dist, ultrasound_threshold=self.us_threshold,
                   input_warnings=problems + (['No clear lesion was found in the image.'] if box is None or fallback else []))
        if explain:
            out['gradcam'] = self._gradcam(self.cfg['cam_member'], sq, sign=1 if p >= self.threshold else -1)
        return out


def render(res):
    """Two RGB panels for display: the harmonised image with the lesion outline, and the lesion crop with the Grad-CAM map."""
    w = cv2.cvtColor(res['whole'], cv2.COLOR_GRAY2RGB)
    m = (res['lesion_map'] >= 0.5).astype(np.uint8)
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(w, cnts, -1, (0, 220, 120), 1)
    c = cv2.cvtColor(res['crop'], cv2.COLOR_GRAY2RGB)
    if 'gradcam' in res:
        cam = res['gradcam']
        heat = cv2.cvtColor(cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
        al = (0.55 * cam ** 0.8)[..., None]                    # weak evidence stays transparent (thesis figure style)
        c = np.uint8(c * (1 - al) + heat * al)
    return w, c
