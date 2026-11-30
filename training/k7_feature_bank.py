"""K7: frozen-feature bank for encoder screening (pre-registered selection rule, PREREGISTRATION_v2.md §3-4).

For each candidate encoder that loads in timm: pooled features of all bundle images (v0 and v1), mean of the image
and its horizontal flip, each model's own normalisation, fp16 on GPU. Saves feat_<name>_<ver>.npy (float16, rows
aligned to bundle idx) + AVAILABLE.json. Usage: python k7_feature_bank.py <gpu> <n_gpu> <out_dir>
"""
import os, sys, json, time, glob, traceback
import numpy as np, torch, torch.nn.functional as F, timm

CANDIDATES = [  # name, timm id, input size
    ('resnet50', 'resnet50.tv_in1k', 224),
    ('efficientnetv2_s', 'tf_efficientnetv2_s.in21k_ft_in1k', 224),
    ('convnext_tiny_in22k', 'convnext_tiny.fb_in22k_ft_in1k', 224),
    ('swin_tiny_in22k', 'swin_tiny_patch4_window7_224.ms_in22k_ft_in1k', 224),
    ('convnextv2_tiny', 'convnextv2_tiny.fcmae_ft_in22k_in1k', 224),
    ('dinov2_vits14_reg', 'vit_small_patch14_reg4_dinov2.lvd142m', 224),
    ('dinov2_vitb14_reg', 'vit_base_patch14_reg4_dinov2.lvd142m', 224),
    ('dinov3_vits16', 'vit_small_patch16_dinov3.lvd1689m', 224),
    ('dinov3_vitb16', 'vit_base_patch16_dinov3.lvd1689m', 224),
    ('dinov3_convnext_tiny', 'convnext_tiny.dinov3_lvd1689m', 224),
    ('eva02_small', 'eva02_small_patch14_336.mim_in22k_ft_in1k', 336),
    # upgraded candidates added for the breast study (PREREGISTRATION_v3_breast.md section 5)
    ('dinov3_vitl16', 'vit_large_patch16_dinov3.lvd1689m', 224),
    ('dinov3_convnext_base', 'convnext_base.dinov3_lvd1689m', 224),
    ('siglip2_vitb16', 'vit_base_patch16_siglip_224.v2_webli', 224),
]


def find_bundle():
    for p in glob.glob('/kaggle/input/**/images.npz', recursive=True) + glob.glob(os.environ.get('LIVER_BUNDLE', 'kaggle_bundle') + '/images.npz'):
        return os.path.dirname(p)
    raise FileNotFoundError('images.npz')


@torch.no_grad()
def extract(model, arr, size, mean, std, dev, bs=64):
    out = []
    m = torch.tensor(mean, device=dev).view(1, 3, 1, 1); s = torch.tensor(std, device=dev).view(1, 3, 1, 1)
    for i in range(0, len(arr), bs):
        x = torch.from_numpy(arr[i:i + bs]).to(dev).float().div(255).unsqueeze(1)
        x = F.interpolate(x, size=(size, size), mode='bilinear', align_corners=False).repeat(1, 3, 1, 1)
        x = (x - m) / s
        with torch.autocast('cuda', dtype=torch.float16, enabled=dev.type == 'cuda'):
            f = (model(x).float() + model(torch.flip(x, dims=[3])).float()) / 2
        out.append(f.cpu().numpy().astype(np.float16))
    return np.concatenate(out)


def main(gpu, n_gpu, out, only=None):
    os.makedirs(out, exist_ok=True)
    dev = torch.device(f'cuda:{gpu}' if torch.cuda.is_available() else 'cpu')
    z = np.load(os.path.join(find_bundle(), 'images.npz')); arrs = {v: z[v] for v in z.files}  # liver: v0/v1; breast: roi/whole
    dbg = int(os.environ.get('K7_DEBUG_N', '0'))
    if dbg:
        arrs = {v: a[:dbg] for v, a in arrs.items()}
    status = {}
    for k, (name, tid, size) in enumerate(CANDIDATES):
        if k % n_gpu != gpu or (only and name not in only):
            continue
        t0 = time.time()
        try:
            kw = dict(pretrained=True, num_classes=0)
            if 'dinov2' in tid or 'dinov3' in tid and tid.startswith('vit'):
                kw['img_size'] = size
            mdl = timm.create_model(tid, **kw).eval().to(dev)
            cfg = mdl.pretrained_cfg
            for v, a in arrs.items():
                np.save(os.path.join(out, f'feat_{name}_{v}.npy'), extract(mdl, a, size, cfg['mean'], cfg['std'], dev))
            status[name] = dict(ok=True, timm_id=tid, size=size, dim=int(mdl.num_features), license=cfg.get('license'),
                                params_M=round(sum(p.numel() for p in mdl.parameters()) / 1e6, 1), seconds=round(time.time() - t0, 1))
            del mdl; torch.cuda.empty_cache()
        except Exception as e:
            status[name] = dict(ok=False, timm_id=tid, error=f'{type(e).__name__}: {str(e)[:300]}')
            traceback.print_exc()
        print(name, status[name], flush=True)
        json.dump(status, open(os.path.join(out, f'AVAILABLE_gpu{gpu}.json'), 'w'), indent=1)


if __name__ == '__main__':
    main(int(sys.argv[1]), int(sys.argv[2]), sys.argv[3])
