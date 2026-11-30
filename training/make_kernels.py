"""Generate the Kaggle GPU notebooks (K1-K4 training suites) from liverlib.py + explicit job lists.

Every job is a plain dict -> written to jobs.json inside the notebook -> executed by two worker
processes (one per T4).  Nothing is hard-coded except the experimental design itself.
"""
import os, sys, json, copy

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OWNER = os.environ.get('KAGGLE_OWNER', 'your-kaggle-username')  # owner of the private Kaggle dataset copies and notebooks
DATASET = f'{OWNER}/liver-us-thesis-bundle-v2'
SEEDS = [42, 123, 456]

BASELINES = ['resnet50', 'vgg16', 'densenet121', 'efficientnet_b0', 'efficientnetv2_s', 'convnext_tiny', 'swin_tiny', 'dinov2_vits14']
HYB = dict(streams=['convnext_tiny', 'swin_tiny'], cbam=True, fusion='gated')


def J(run_id, task, split, seed, model, loss, **kw):
    d = dict(run_id=run_id, task=task, split=split, seed=seed, loss=loss, version='v1', aug='strong', pretrained=True,
             epochs=40 if task == 'A' else 30, lr=1e-4, bs=32)
    d.update(copy.deepcopy(model))
    if model['streams'] == ['dinov2_vits14']:
        d['lr'] = 5e-5
    d.update(kw)
    return d


def single(name, **kw):
    d = dict(streams=[name], cbam=False, fusion='none'); d.update(kw); return d


# ---------------------------------------------------------------- K1: Task A canonical benchmark + ablation
def k1_jobs():
    jobs = []
    for s in SEEDS:  # proposed first (checkpoints needed by K5)
        jobs.append(J(f'A_can_PROPOSED_s{s}', 'A', 'canonical', s, HYB, 'corn', save_ckpt=(s == 42)))
    for s in SEEDS:
        for b in BASELINES:
            jobs.append(J(f'A_can_{b}_s{s}', 'A', 'canonical', s, single(b), 'ce',
                          save_ckpt=(s == 42 and b in ('resnet50', 'convnext_tiny', 'swin_tiny'))))
    abl = {
        'abl_noCORN_CE': (HYB, 'ce', {}),
        'abl_noSwin_convnextCBAM': (dict(streams=['convnext_tiny'], cbam=True, fusion='none'), 'corn', {}),
        'abl_noConvNeXt_swinCBAM': (dict(streams=['swin_tiny'], cbam=True, fusion='none'), 'corn', {}),
        'abl_noCBAM': (dict(HYB, cbam=False), 'corn', {}),
        'abl_concatFusion': (dict(HYB, fusion='concat'), 'corn', {}),
        'abl_noHarmonise_v0': (HYB, 'corn', dict(version='v0')),
        'abl_lightAug': (HYB, 'corn', dict(aug='light')),
        'abl_noPretrain': (HYB, 'corn', dict(pretrained=False)),
        'abl_convnext_CORN': (single('convnext_tiny'), 'corn', {}),
        'abl_resnet50_CORN': (single('resnet50'), 'corn', {}),
        'abl_resnet50_legacy_v0_light': (single('resnet50'), 'ce', dict(version='v0', aug='light')),
    }
    for s in SEEDS:
        for k, (m, l, kw) in abl.items():
            jobs.append(J(f'A_can_{k}_s{s}', 'A', 'canonical', s, m, l, **kw))
    # prior-work (leaky, raw-file random split) reference protocol -- reported separately, never for selection
    for s in SEEDS:
        jobs.append(J(f'A_leaky_PROPOSED_s{s}', 'A', 'leaky', s, HYB, 'corn', epochs=15))
        jobs.append(J(f'A_leaky_resnet50_s{s}', 'A', 'leaky', s, single('resnet50'), 'ce', epochs=15))
    return jobs


# ---------------------------------------------------------------- K2: Task A group-aware CV + cross-source probe
def k2_jobs():
    jobs = []
    cvm = {'PROPOSED': (HYB, 'corn'), 'resnet50': (single('resnet50'), 'ce'),
           'convnext_tiny': (single('convnext_tiny'), 'ce'), 'swin_tiny': (single('swin_tiny'), 'ce')}
    for s in SEEDS:
        for f in range(5):
            for k, (m, l) in cvm.items():
                jobs.append(J(f'A_cv{f}_{k}_s{s}', 'A', f'cv{f}', s, m, l))
    for s in SEEDS:
        for src in ('jpg640', 'png449'):
            for k, (m, kw) in {'PROPOSED': (HYB, {}), 'PROPOSED_v0': (HYB, dict(version='v0')),
                               'resnet50': (single('resnet50'), {}), 'resnet50_v0': (single('resnet50'), dict(version='v0'))}.items():
                jobs.append(J(f'AF14_{src}_{k}_s{s}', 'A_F1F4', 'source', s, m, 'bce', src_train=src, epochs=25, **kw))
    return jobs


# ---------------------------------------------------------------- K3: Task B canonical + external + Byra fine-tuning
def k3_jobs(work='/kaggle/working/out'):
    jobs = []
    emb = ['MEND', 'BYRA']
    for s in SEEDS:
        jobs.append(J(f'B_can_PROPOSED_s{s}', 'B', 'canonical', s, HYB, 'focal', save_ckpt=True, save_embed=emb))
    for s in SEEDS:
        for b in BASELINES:
            jobs.append(J(f'B_can_{b}_s{s}', 'B', 'canonical', s, single(b), 'bce',
                          save_ckpt=(b in ('resnet50', 'convnext_tiny') and s == 42) or b == 'resnet50',
                          save_embed=emb if b == 'resnet50' else None))
    abl = {
        'abl_noFocal_BCE': (HYB, 'bce', {}),
        'abl_noSwin_convnextCBAM': (dict(streams=['convnext_tiny'], cbam=True, fusion='none'), 'focal', {}),
        'abl_noCBAM': (dict(HYB, cbam=False), 'focal', {}),
        'abl_noHarmonise_v0': (HYB, 'focal', dict(version='v0')),
        'abl_resnet50_legacy_v0_light': (single('resnet50'), 'bce', dict(version='v0', aug='light')),
    }
    for s in SEEDS:
        for k, (m, l, kw) in abl.items():
            jobs.append(J(f'B_can_{k}_s{s}', 'B', 'canonical', s, m, l, **kw))
    for s in SEEDS:   # multi-site external validation (train Behbood clinic, test Taleghani hospital)
        jobs.append(J(f'B_site_PROPOSED_s{s}', 'B', 'site', s, HYB, 'focal'))
        jobs.append(J(f'B_site_resnet50_s{s}', 'B', 'site', s, single('resnet50'), 'bce'))
        jobs.append(J(f'B_site_convnext_tiny_s{s}', 'B', 'site', s, single('convnext_tiny'), 'bce'))
        jobs.append(J(f'B_site_PROPOSED_v0_s{s}', 'B', 'site', s, HYB, 'focal', version='v0'))
    for s in SEEDS:
        jobs.append(J(f'B_leaky_PROPOSED_s{s}', 'B', 'leaky', s, HYB, 'focal'))
        jobs.append(J(f'B_leaky_resnet50_s{s}', 'B', 'leaky', s, single('resnet50'), 'bce'))
    # Byra et al. (2018) patient-grouped 5-fold fine-tuning (domain adaptation study)
    for s in SEEDS:
        for f in range(5):
            jobs.append(J(f'BYFT_cv{f}_resnet50_imagenet_s{s}', 'BYRA_FT', f'cv{f}', s, single('resnet50'), 'bce', epochs=25))
            jobs.append(J(f'BYFT_cv{f}_PROPOSED_imagenet_s{s}', 'BYRA_FT', f'cv{f}', s, HYB, 'focal', epochs=25))
            jobs.append(J(f'BYFT_cv{f}_resnet50_behsofinit_s{s}', 'BYRA_FT', f'cv{f}', s, single('resnet50'), 'bce', epochs=25,
                          init_ckpt=f'{work}/ckpt_B_can_resnet50_s{s}.pt', requires=f'{work}/ckpt_B_can_resnet50_s{s}.pt'))
            jobs.append(J(f'BYFT_cv{f}_PROPOSED_behsofinit_s{s}', 'BYRA_FT', f'cv{f}', s, HYB, 'focal', epochs=25,
                          init_ckpt=f'{work}/ckpt_B_can_PROPOSED_s{s}.pt', requires=f'{work}/ckpt_B_can_PROPOSED_s{s}.pt'))
    return jobs


# ---------------------------------------------------------------- K4: Task B group-aware CV
def k4_jobs():
    jobs = []
    cvm = {'PROPOSED': (HYB, 'focal'), 'resnet50': (single('resnet50'), 'bce'),
           'convnext_tiny': (single('convnext_tiny'), 'bce'), 'swin_tiny': (single('swin_tiny'), 'bce')}
    for s in SEEDS:
        for f in range(5):
            for k, (m, l) in cvm.items():
                jobs.append(J(f'B_cv{f}_{k}_s{s}', 'B', f'cv{f}', s, m, l))
    return jobs


def md(s):
    return dict(cell_type='markdown', metadata={}, source=s)


def code(s):
    return dict(cell_type='code', metadata={}, execution_count=None, outputs=[], source=s)


def notebook(title, desc, jobs, smoke=False):
    lib = open(os.path.join(HERE, 'liverlib.py'), encoding='utf-8').read()
    models = sorted({m for j in jobs for m in j['streams'] if j.get('pretrained', True)})
    cells = [
        md(f"# {title}\n\n{desc}\n\nAll numbers in the thesis are recomputed offline from the `preds_*.npz` files written here "
           "(raw logits aligned to bundle row indices). Nothing in this notebook is hard-coded."),
        code("import subprocess, sys, os, json, time, glob, shutil\n"
             "print(subprocess.run(['nvidia-smi'], capture_output=True, text=True).stdout)\n"
             "subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-U', 'timm'], check=False)  # DINOv3/SigLIP2 weights need a recent timm\n"
             "import torch, timm, sklearn, numpy, pandas\n"
             "print('torch', torch.__version__, 'timm', timm.__version__, 'cuda', torch.cuda.is_available(), 'n_gpu', torch.cuda.device_count())\n"
             "OUT = '/kaggle/working/out'; os.makedirs(OUT, exist_ok=True)\n"
             "open(f'{OUT}/ENV.txt','w').write(f'torch {torch.__version__} timm {timm.__version__} gpus {[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]}')"),
        code("%%writefile /kaggle/working/liverlib.py\n" + lib),
        code("# Preflight: cache every pretrained backbone once (workers reuse the HF cache)\n"
             "sys.path.insert(0, '/kaggle/working'); import liverlib\n"
             f"for name in {models!r}:\n"
             "    m = liverlib.FeatureMap(name, pretrained=True); x = torch.randn(2,3,224,224)\n"
             "    with torch.no_grad(): print(name, tuple(m(x).shape), m.out_ch)\n"
             "    del m\n"
             "b = liverlib.Bundle(); print(b.path, {k: v.shape for k, v in b.arr.items()}, len(b.man))"),
        code("JOBS = json.loads(r'''" + json.dumps(jobs) + "''')\n"
             + ("for j in JOBS: j['epochs'] = 2\nJOBS = JOBS[:4]\n" if smoke else "")
             + "json.dump(JOBS, open('/kaggle/working/jobs.json','w'))\nprint(len(JOBS), 'jobs')"),
        code("def launch():\n"
             "    ng = max(1, torch.cuda.device_count())\n"
             "    procs = [subprocess.Popen([sys.executable, '/kaggle/working/liverlib.py', '/kaggle/working/jobs.json', str(g), OUT],\n"
             "             stdout=open(f'{OUT}/stdout_gpu{g}.txt', 'a'), stderr=subprocess.STDOUT, cwd='/kaggle/working') for g in range(ng)]\n"
             "    t0 = time.time(); last = 0\n"
             "    while any(p.poll() is None for p in procs):\n"
             "        time.sleep(30)\n"
             "        if time.time() - last > 600:\n"
             "            last = time.time(); n = len(glob.glob(f'{OUT}/summary_*.json')); e = len(glob.glob(f'{OUT}/error_*.txt'))\n"
             "            print(f'[{(time.time()-t0)/60:.0f} min] done={n}/{len(JOBS)} errors={e}', flush=True)\n"
             "            for g in range(ng):\n"
             "                try: print('   ', open(f'{OUT}/worker_gpu{g}.log').read().strip().splitlines()[-1])\n"
             "                except Exception: pass\n"
             "    print('workers exited', [p.returncode for p in procs])\n"
             "launch()"),
        code("# one automatic retry pass for failed runs (e.g. transient OOM / download errors)\n"
             "errs = glob.glob(f'{OUT}/error_*.txt')\n"
             "for e in errs:\n"
             "    rid = os.path.basename(e)[6:-4]; print('RETRY', rid); print(open(e).read()[-1500:])\n"
             "    shutil.move(e, e.replace('error_', 'firsterror_'))\n"
             "    shutil.rmtree(f'{OUT}/_claims/{rid}', ignore_errors=True)\n"
             "if errs: launch()"),
        code("import pandas as pd\n"
             "rows = [json.load(open(f)) for f in sorted(glob.glob(f'{OUT}/summary_*.json'))]\n"
             "df = pd.DataFrame(rows); df.to_csv(f'{OUT}/results_summary.csv', index=False)\n"
             "print(len(df), 'completed;', len(glob.glob(f'{OUT}/error_*.txt')), 'final errors')\n"
             "cols = [c for c in ['run_id','best_epoch','seconds','test_acc','test_qwk','test_f1','test_auc','test_bacc'] if c in df]\n"
             "pd.set_option('display.width', 250); print(df[cols].to_string())\n"
             "shutil.rmtree(f'{OUT}/_claims', ignore_errors=True)"),
    ]
    return dict(cells=cells, metadata=dict(kernelspec=dict(display_name='Python 3', language='python', name='python3'),
                                           language_info=dict(name='python')), nbformat=4, nbformat_minor=5)


def write_kernel(slug, title, desc, jobs, smoke=False, kernel_sources=()):
    d = os.path.join(ROOT, 'kernels', slug); os.makedirs(d, exist_ok=True)
    nb = notebook(title, desc, jobs, smoke)
    fn = f'{slug}.ipynb'
    json.dump(nb, open(os.path.join(d, fn), 'w', encoding='utf-8'), indent=1)
    meta = dict(id=f'{OWNER}/{slug}', title=title, code_file=fn, language='python', kernel_type='notebook',
                is_private=True, enable_gpu=True, enable_tpu=False, enable_internet=True,
                dataset_sources=[DATASET], competition_sources=[], kernel_sources=list(kernel_sources), model_sources=[],
                machine_shape='NvidiaTeslaT4')
    json.dump(meta, open(os.path.join(d, 'kernel-metadata.json'), 'w'), indent=1)
    json.dump(jobs, open(os.path.join(d, 'jobs_design.json'), 'w'), indent=1)
    print(slug, len(jobs), 'jobs')


if __name__ == '__main__' and len(sys.argv) == 1:
    write_kernel('liver-k0-smoke', 'liver k0 smoke', 'Smoke test (2 epochs, 4 jobs).', k1_jobs()[:1] + k3_jobs()[:1] + k1_jobs()[-1:] + k3_jobs()[-3:-2], smoke=True)
    write_kernel('liver-k1-taskA-benchmark-ablation', 'liver k1 taskA benchmark ablation',
                 'Task A (fibrosis F0-F4) canonical deduplicated split: 8 transfer-learning baselines vs proposed LiverHybridNet '
                 '(ConvNeXt-T + Swin-T, CBAM, gated fusion, CORN ordinal head) + 11-arm ablation, 3 seeds each.', k1_jobs())
    write_kernel('liver-k2-taskA-groupcv-crosssource', 'liver k2 taskA groupcv crosssource',
                 'Task A 5-fold stratified group-aware CV (cine tracks + pHash near-duplicate clusters kept within one fold), 3 seeds; '
                 'cross-source internal-external validation (F1 vs F4 train on one acquisition source, test on the other).', k2_jobs())
    write_kernel('liver-k3-taskB-benchmark-external', 'liver k3 taskB benchmark external',
                 'Task B (BEHSOF NAFLD vs Non-NAFLD) canonical split: baselines vs proposed, ablation, zero-shot external validation '
                 '(Byra 2018, Mendeley), embeddings for multimodal fusion, Byra patient-grouped fine-tuning.', k3_jobs())
    write_kernel('liver-k4-taskB-groupcv', 'liver k4 taskB groupcv',
                 'Task B 5-fold stratified group-aware CV (pHash near-duplicate clusters within one fold), 3 seeds.', k4_jobs())


def write_k5():
    lib = open(os.path.join(HERE, 'liverlib.py'), encoding='utf-8').read()
    k5 = open(os.path.join(HERE, 'k5_robust_xai.py'), encoding='utf-8').read()
    cells = [
        md("# liver k5: robustness + quantitative XAI\n\nPhysical ultrasound perturbations (Rayleigh speckle, gamma, gain, blur, probe tilt, zoom, JPEG) "
           "and Grad-CAM / Grad-CAM++ / LayerCAM faithfulness (insertion/deletion AUC, energy-in-scan, pointing game) on the seed-42 "
           "checkpoints produced by K1 (Task A) and K3 (Task B). Raw logits for every perturbation are saved for offline statistics."),
        code("import subprocess, sys, os, glob, time\nprint(subprocess.run(['nvidia-smi'], capture_output=True, text=True).stdout)\n"
             "print(sorted(glob.glob('/kaggle/input/**/ckpt_*.pt', recursive=True)))"),
        code("%%writefile /kaggle/working/liverlib.py\n" + lib),
        code("%%writefile /kaggle/working/k5_robust_xai.py\n" + k5),
        code("OUT='/kaggle/working/out'; os.makedirs(OUT, exist_ok=True)\n"
             "procs=[subprocess.Popen([sys.executable,'/kaggle/working/k5_robust_xai.py',t,str(g),OUT,'/kaggle/input'],stdout=open(f'{OUT}/k5_{t}.log','w'),stderr=subprocess.STDOUT) for g,t in enumerate('AB')]\n"
             "t0=time.time()\n"
             "while any(p.poll() is None for p in procs):\n    time.sleep(60)\n"
             "    print(f'[{(time.time()-t0)/60:.0f} min]', [open(f'{OUT}/k5_{t}.log').read().strip().splitlines()[-1:] for t in 'AB'], flush=True)\n"
             "print('exit codes', [p.returncode for p in procs])\nfor t in 'AB': print(open(f'{OUT}/k5_{t}.log').read()[-3000:])"),
        code("print(sorted(os.listdir(OUT)))"),
    ]
    nb = dict(cells=cells, metadata=dict(kernelspec=dict(display_name='Python 3', language='python', name='python3'), language_info=dict(name='python')), nbformat=4, nbformat_minor=5)
    slug = 'liver-k5-robustness-xai'
    d = os.path.join(ROOT, 'kernels', slug); os.makedirs(d, exist_ok=True)
    json.dump(nb, open(os.path.join(d, f'{slug}.ipynb'), 'w', encoding='utf-8'), indent=1)
    meta = dict(id=f'{OWNER}/{slug}', title='liver k5 robustness xai', code_file=f'{slug}.ipynb', language='python', kernel_type='notebook',
                is_private=True, enable_gpu=True, enable_tpu=False, enable_internet=True, dataset_sources=[DATASET], competition_sources=[],
                kernel_sources=[f'{OWNER}/liver-k1-taskA-benchmark-ablation', f'{OWNER}/liver-k3-taskB-benchmark-external'], model_sources=[],
                machine_shape='NvidiaTeslaT4')
    json.dump(meta, open(os.path.join(d, 'kernel-metadata.json'), 'w'), indent=1)
    print(slug, 'written')


if __name__ == '__main__' and 'k5' in sys.argv:
    write_k5()


# ---------------------------------------------------------------- K6: improvement round (designed after K1/K3)
def k6_jobs():
    """(i) Byra 2018 protocol: leave-one-patient-out fine-tuning (55 folds, fixed 10-epoch schedule, no selection),
    from BEHSOF weights; (ii) multi-source training Behbood + Byra -> Taleghani; (iii) scanner/acquisition
    domain-randomisation augmentation ('dr') for the two transfer designs that failed in K1-K3 style tests
    (Behbood -> Taleghani, cross-source F1 vs F4)."""
    jobs = []
    R50, HB = single('resnet50'), HYB
    # (ii)+(iii) site transfer first (long jobs), then the many short LOPO jobs fill both GPUs
    for s in SEEDS:
        jobs.append(J(f'B_sitebyra_PROPOSED_s{s}', 'B', 'site_byra', s, HB, 'focal'))
        jobs.append(J(f'B_sitebyra_resnet50_s{s}', 'B', 'site_byra', s, R50, 'bce'))
        jobs.append(J(f'B_sitebyra_convnext_tiny_s{s}', 'B', 'site_byra', s, single('convnext_tiny'), 'bce'))
        jobs.append(J(f'B_sitebyra_PROPOSED_dr_s{s}', 'B', 'site_byra', s, HB, 'focal', aug='dr'))
        jobs.append(J(f'B_sitebyra_resnet50_dr_s{s}', 'B', 'site_byra', s, R50, 'bce', aug='dr'))
        jobs.append(J(f'B_site_PROPOSED_dr_s{s}', 'B', 'site', s, HB, 'focal', aug='dr'))
        jobs.append(J(f'B_site_resnet50_dr_s{s}', 'B', 'site', s, R50, 'bce', aug='dr'))
        for src in ('jpg640', 'png449'):
            jobs.append(J(f'AF14_{src}_PROPOSED_dr_s{s}', 'A_F1F4', 'source', s, HB, 'bce', src_train=src, epochs=25, aug='dr'))
            jobs.append(J(f'AF14_{src}_resnet50_dr_s{s}', 'A_F1F4', 'source', s, R50, 'bce', src_train=src, epochs=25, aug='dr'))
    for s in SEEDS:
        for k in range(55):
            jobs.append(J(f'BYLOPO_p{k:02d}_resnet50_behsofinit_s{s}', 'BYRA_LOPO', f'lopo{k}', s, R50, 'bce', epochs=10,
                          init_ckpt=f'FIND:ckpt_B_can_resnet50_s{s}.pt'))
            jobs.append(J(f'BYLOPO_p{k:02d}_PROPOSED_behsofinit_s{s}', 'BYRA_LOPO', f'lopo{k}', s, HB, 'focal', epochs=10,
                          init_ckpt=f'FIND:ckpt_B_can_PROPOSED_s{s}.pt'))
    return jobs


if __name__ == '__main__' and 'k6' in sys.argv:
    write_kernel('liver-k6-improvement-external', 'liver k6 improvement external',
                 'Improvement round after K1/K3: Byra 2018 leave-one-patient-out fine-tuning (like-for-like with Byra et al.), '
                 'multi-source Behbood+Byra -> Taleghani training, and acquisition domain-randomisation augmentation for the '
                 'site and cross-source transfer designs.', k6_jobs(),
                 kernel_sources=[f'{OWNER}/liver-k3-taskB-benchmark-external'])


# ---------------------------------------------------------------- K7: frozen-feature bank (v2 encoder screening)
def write_k7(slug='liver-k7-feature-bank', dataset=None, title='liver k7 feature bank'):
    k7 = open(os.path.join(HERE, 'k7_feature_bank.py'), encoding='utf-8').read()
    cells = [
        md("# liver k7: frozen-feature bank\n\nPooled frozen features (image + hflip mean) of every bundle image for each candidate encoder "
           "(PREREGISTRATION_v2.md §3). Encoder selection happens offline on BEHSOF / fibrosis inner group CV only."),
        code("import subprocess, sys, os, glob, time, json\nprint(subprocess.run(['nvidia-smi'], capture_output=True, text=True).stdout)\n"
             "subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-U', 'timm'], check=False)\n"
             "import timm, torch; print('timm', timm.__version__, 'torch', torch.__version__)"),
        code("%%writefile /kaggle/working/k7_feature_bank.py\n" + k7),
        code("OUT='/kaggle/working/feature_bank'; os.makedirs(OUT, exist_ok=True)\n"
             "ng=max(1, torch.cuda.device_count())\n"
             "procs=[subprocess.Popen([sys.executable,'/kaggle/working/k7_feature_bank.py',str(g),str(ng),OUT],stdout=open(f'{OUT}/log_gpu{g}.txt','w'),stderr=subprocess.STDOUT) for g in range(ng)]\n"
             "t0=time.time()\n"
             "while any(p.poll() is None for p in procs):\n    time.sleep(60)\n"
             "    print(f'[{(time.time()-t0)/60:.0f} min]', sorted(f for f in os.listdir(OUT) if f.endswith('.npy'))[-2:], flush=True)\n"
             "av={}\n"
             "for f in glob.glob(f'{OUT}/AVAILABLE_gpu*.json'): av.update(json.load(open(f)))\n"
             "av['_env']=dict(timm=timm.__version__, torch=torch.__version__)\n"
             "json.dump(av, open(f'{OUT}/AVAILABLE.json','w'), indent=1); print(json.dumps(av, indent=1))\n"
             "for g in range(ng): print(open(f'{OUT}/log_gpu{g}.txt').read()[-2500:])"),
    ]
    nb = dict(cells=cells, metadata=dict(kernelspec=dict(display_name='Python 3', language='python', name='python3'), language_info=dict(name='python')), nbformat=4, nbformat_minor=5)
    d = os.path.join(ROOT, 'kernels', slug); os.makedirs(d, exist_ok=True)
    json.dump(nb, open(os.path.join(d, f'{slug}.ipynb'), 'w', encoding='utf-8'), indent=1)
    meta = dict(id=f'{OWNER}/{slug}', title=title, code_file=f'{slug}.ipynb', language='python', kernel_type='notebook',
                is_private=True, enable_gpu=True, enable_tpu=False, enable_internet=True, dataset_sources=[dataset or DATASET], competition_sources=[],
                kernel_sources=[], model_sources=[], machine_shape='NvidiaTeslaT4')
    json.dump(meta, open(os.path.join(d, 'kernel-metadata.json'), 'w'), indent=1)
    print(slug, 'written')


if __name__ == '__main__' and 'k7' in sys.argv:
    write_k7()


if __name__ == '__main__' and 'b7' in sys.argv:
    write_k7('breast-b7-feature-bank', f'{OWNER}/breast-us-thesis-bundle', 'breast b7 feature bank')


# ================================================================ BREAST STUDY (PREREGISTRATION_v3_breast.md)
BR_DATASET = f'{OWNER}/breast-us-thesis-bundle'
BR_BASELINES = ['resnet50', 'vgg16', 'densenet121', 'efficientnet_b0', 'efficientnetv2_s', 'convnext_tiny', 'swin_tiny', 'dinov2_vits14']
BR_SEEDS5, BR_SEEDS3 = [42, 123, 456, 789, 1011], [42, 123, 456]
BR_SPLITS = [f'cv{k}' for k in range(1, 6)] + ['full']


def br_streams(enc):
    return enc.split('+')


def BR(run_id, split, seed, streams, **kw):
    big = any(x in ('dinov3_vitl16',) for x in streams)  # ViT-L: batch 16 to fit a 16 GB T4
    d = dict(run_id=run_id, task='BR', split=split, seed=seed, loss='bce', version='roi', aug='dr', calipers=True, pretrained=True,
             epochs=30, lr=1e-4, bs=16 if big else 32, streams=list(streams), cbam=False, fusion='concat' if len(streams) > 1 else 'none')
    d.update(kw)
    return d


def br_tag(enc):
    return enc.replace('+', 'X')


def b8_jobs(selected):
    """FM-Adapt for the selected encoder and the strategy-by-backbone encoders (5 seeds x 6 splits), plus the learning-rate
    grid for full fine-tuning baselines (fold-1 validation)."""
    jobs = []
    encs = [selected] + [e for e in ('resnet50', 'convnext_tiny_in22k', 'swin_tiny_in22k') if e != selected]
    for s in BR_SEEDS5:
        for e in encs:
            for sp in BR_SPLITS:
                jobs.append(BR(f'BR_{sp}_FMA_{br_tag(e)}_s{s}', sp, s, br_streams(e), adapt='lpft', save_ckpt=(sp == 'full' and s == 42)))
    lr_encs = BR_BASELINES + ([selected] if selected not in BR_BASELINES else [])
    for e in lr_encs:
        for lr in (3e-5, 1e-4, 3e-4):
            jobs.append(BR(f'BR_lrgrid_FT_{br_tag(e)}_lr{lr:g}', 'cv1', 42, br_streams(e), lr=lr))
    return jobs


if __name__ == '__main__' and 'b8' in sys.argv:
    sel = json.load(open(os.path.join(ROOT, 'results', 'breast', 'feature_bank', 'SELECTION.json')))['selected']
    write_kernel('breast-b8-fmadapt-lrgrid', 'breast b8 fmadapt lrgrid',
                 f'Breast US benign vs malignant: FM-Adapt (LP -> LP-FT -> WiSE-FT) for the pre-registered encoder ({sel}) and for '
                 'ResNet-50 / ConvNeXt-T / Swin-T (5 seeds x BUS-BRA 5-fold + full model evaluated on 4 external cohorts), and the '
                 'learning-rate grid for full fine-tuning baselines.', b8_jobs(sel))
    m = json.load(open(os.path.join(ROOT, 'kernels', 'breast-b8-fmadapt-lrgrid', 'kernel-metadata.json')))
    m['dataset_sources'] = [BR_DATASET]
    json.dump(m, open(os.path.join(ROOT, 'kernels', 'breast-b8-fmadapt-lrgrid', 'kernel-metadata.json'), 'w'), indent=1)


def b9_jobs(selected, part):
    """Pre-registered secondary analyses for the selected encoder (PREREGISTRATION_v3_breast.md sections 6 and 9), split so
    each notebook fits the 12 h Kaggle session limit: 'a' = whole-image protocol (5 seeds) + leave-one-cohort-out (5 x 3 seeds);
    'b' = ablations without acquisition / caliper randomisation (3 seeds x 6 splits); 'c' = CNN+transformer hybrid ablation."""
    jobs, st = [], br_streams(selected)
    hyb = json.load(open(os.path.join(ROOT, 'results', 'breast', 'feature_bank', 'SELECTION.json')))['hybrid']
    if part == 'a':
        for s in BR_SEEDS5:
            jobs.append(BR(f'BR_full_FMA_{br_tag(selected)}_whole_s{s}', 'full', s, st, adapt='lpft', version='whole'))
        for s in BR_SEEDS3:
            for held in ('busbra', 'breast', 'whu', 'busi', 'uclm'):
                jobs.append(BR(f'BR_lodo_{held}_FMA_{br_tag(selected)}_s{s}', f'lodo_{held}', s, st, adapt='lpft'))
    for s in BR_SEEDS3:
        for sp in BR_SPLITS:
            if part == 'b':
                jobs.append(BR(f'BR_{sp}_ablNoDR_{br_tag(selected)}_s{s}', sp, s, st, adapt='lpft', aug='strong'))
                jobs.append(BR(f'BR_{sp}_ablNoCal_{br_tag(selected)}_s{s}', sp, s, st, adapt='lpft', calipers=False))
            if part == 'c' and hyb != selected:
                jobs.append(BR(f'BR_{sp}_ablHybrid_{br_tag(hyb)}_s{s}', sp, s, br_streams(hyb), adapt='lpft'))
    return jobs


for _part, _desc in (('a', 'whole-image protocol and leave-one-cohort-out validation across five countries'),
                     ('b', 'ablations without acquisition randomisation and without caliper randomisation'),
                     ('c', 'CNN+transformer hybrid ablation')):
    if __name__ == '__main__' and f'b9{_part}' in sys.argv:
        sel = json.load(open(os.path.join(ROOT, 'results', 'breast', 'feature_bank', 'SELECTION.json')))['selected']
        slug = f'breast-b9{_part}'
        write_kernel(slug, f'breast b9{_part}', f'Breast US, FM-Adapt on {sel}: {_desc}.', b9_jobs(sel, _part))
        m = json.load(open(os.path.join(ROOT, 'kernels', slug, 'kernel-metadata.json'))); m['dataset_sources'] = [BR_DATASET]
        json.dump(m, open(os.path.join(ROOT, 'kernels', slug, 'kernel-metadata.json'), 'w'), indent=1)


def b10_jobs(selected, part=None):
    """Full fine-tuning baselines (8 backbones + the selected encoder) with the learning rate each chose on BUS-BRA fold-1
    validation in B8 (results/breast/tables/lr_choice.json); 3 seeds x 6 splits. Split to fit the weekly GPU quota:
    'a' = 8 baselines (all splits) + the selected encoder on the 'full' split (primary endpoint); 'b' = the selected encoder
    on cv1..cv5 (in-distribution secondary). 'full' jobs are queued first so the primary contrast finishes earliest."""
    lrs = json.load(open(os.path.join(ROOT, 'results', 'breast', 'tables', 'lr_choice.json')))
    jobs = []
    encs = BR_BASELINES + ([selected] if selected not in BR_BASELINES else [])
    for sp in ['full'] + [x for x in BR_SPLITS if x != 'full']:
        for s in BR_SEEDS3:
            for e in encs:
                if part == 'a' and e == selected and sp != 'full':
                    continue
                if part == 'b' and not (e == selected and sp != 'full'):
                    continue
                jobs.append(BR(f'BR_{sp}_FT_{br_tag(e)}_s{s}', sp, s, br_streams(e), lr=lrs[br_tag(e)],
                               save_ckpt=(sp == 'full' and s == 42 and e in ('resnet50', selected))))
    return jobs


for _part in ('a', 'b'):
    if __name__ == '__main__' and f'b10{_part}' in sys.argv:
        sel = json.load(open(os.path.join(ROOT, 'results', 'breast', 'feature_bank', 'SELECTION.json')))['selected']
        slug = f'breast-b10{_part}-baselines'
        desc = ('8 backbones (3 seeds x BUS-BRA 5-fold + full model on 4 external cohorts) and full fine-tuning of '
                f'{sel} on the full split') if _part == 'a' else f'full fine-tuning of {sel}, 3 seeds x BUS-BRA 5-fold'
        write_kernel(slug, f'breast b10{_part} baselines', f'Breast US full fine-tuning baselines with per-backbone learning '
                     f'rates chosen on BUS-BRA validation: {desc}.', b10_jobs(sel, _part))
        m = json.load(open(os.path.join(ROOT, 'kernels', slug, 'kernel-metadata.json'))); m['dataset_sources'] = [BR_DATASET]
        json.dump(m, open(os.path.join(ROOT, 'kernels', slug, 'kernel-metadata.json'), 'w'), indent=1)


def b12_jobs(selected, part):
    """FM-Adapt v2 (PREREGISTRATION_v3_breast_AMENDMENT1.md, exploratory): square-context ROI ('sq'), multi-country training,
    leave-one-country-out over all 5 cohorts, 3 seeds. One FMA run yields LP, LP-FT (= v2) and WiSE (= v3.0 recipe on 'sq').
    'a' = FM-Adapt on 'sq'; 'b' = full fine-tuning of the same encoder on 'sq'; 'c' = the 2 best full-FT baselines from B10a
    (chosen by mean BUS-BRA 5-fold CV AUROC; results/breast/tables/b12_baselines.json)."""
    lrs = json.load(open(os.path.join(ROOT, 'results', 'breast', 'tables', 'lr_choice.json')))
    helds = ('whu', 'breast', 'busbra', 'busi', 'uclm')
    jobs = []
    for s in BR_SEEDS3:
        for held in helds:
            sp = f'lodo_{held}'
            if part == 'a':
                jobs.append(BR(f'BR_{sp}_FMA_{br_tag(selected)}_sq_s{s}', sp, s, br_streams(selected), adapt='lpft', version='sq'))
            if part == 'b':
                jobs.append(BR(f'BR_{sp}_FT_{br_tag(selected)}_sq_s{s}', sp, s, br_streams(selected), version='sq', lr=lrs[br_tag(selected)]))
            if part == 'c':
                for e in json.load(open(os.path.join(ROOT, 'results', 'breast', 'tables', 'b12_baselines.json')))['baselines']:
                    jobs.append(BR(f'BR_{sp}_FT_{br_tag(e)}_sq_s{s}', sp, s, br_streams(e), version='sq', lr=lrs[br_tag(e)]))
    return jobs


for _part, _desc in (('a', 'FM-Adapt v2 (LP-FT) on the square-context ROI'), ('b', 'full fine-tuning of the same encoder on the square ROI'),
                     ('c', 'the two best full fine-tuning baselines on the square ROI')):
    if __name__ == '__main__' and f'b12{_part}' in sys.argv:
        sel = json.load(open(os.path.join(ROOT, 'results', 'breast', 'feature_bank', 'SELECTION.json')))['selected']
        slug = f'breast-b12{_part}-v2-lodo'
        write_kernel(slug, f'breast b12{_part} v2 lodo', f'Breast US, amendment 1 (exploratory): {_desc}; multi-country training, '
                     'leave-one-country-out over 5 cohorts, 3 seeds.', b12_jobs(sel, _part))
        m = json.load(open(os.path.join(ROOT, 'kernels', slug, 'kernel-metadata.json'))); m['dataset_sources'] = [BR_DATASET]
        json.dump(m, open(os.path.join(ROOT, 'kernels', slug, 'kernel-metadata.json'), 'w'), indent=1)


# ---------------------------------------------------------------- B13: automatic lesion finder for the lock-box (amendment 1, section 4b)
def write_b13():
    src = open(os.path.join(HERE, 'b13_lesion_seg.py'), encoding='utf-8').read()
    slug = 'breast-b13-lesion-seg'
    cells = [
        md("# breast b13: automatic lesion finder\n\nU-Net (ConvNeXt-T encoder) trained on the lesion masks of the 5 development cohorts. "
           "Leave-one-cohort-out Dice / IoU / box IoU, then one model on all 5 cohorts applied to the blinded lock-box "
           "(anonymous ids, no labels). PREREGISTRATION_v3_breast_AMENDMENT1.md section 4b."),
        code("import subprocess, sys, os, glob, time, json\nprint(subprocess.run(['nvidia-smi'], capture_output=True, text=True).stdout)\n"
             "import torch, timm; print('torch', torch.__version__, 'timm', timm.__version__, 'gpus', torch.cuda.device_count())\n"
             "print(sorted(glob.glob('/kaggle/input/**/*.np*', recursive=True)))"),
        code("%%writefile /kaggle/working/b13_lesion_seg.py\n" + src),
        code("# preflight: cache the encoder weights once, check shapes\n"
             "sys.path.insert(0, '/kaggle/working'); import b13_lesion_seg as S\n"
             "m = S.UNet(); x = torch.randn(2, 3, 256, 256)\n"
             "with torch.no_grad(): print('out', tuple(m(x).shape))\n"
             "w, mk, man, lock = S.load_data(); print(w.shape, mk.shape, lock.shape, len(man), int(mk.reshape(len(mk), -1).any(1).sum()), 'masks')\n"
             "del m, w, mk, man, lock"),
        code("OUT = '/kaggle/working/out'; os.makedirs(OUT, exist_ok=True)\n"
             "ng = max(1, torch.cuda.device_count())\n"
             "procs = [subprocess.Popen([sys.executable, '/kaggle/working/b13_lesion_seg.py', str(g), OUT], stdout=open(f'{OUT}/stdout_gpu{g}.txt', 'w'),\n"
             "                          stderr=subprocess.STDOUT, cwd='/kaggle/working') for g in range(ng)]\n"
             "t0 = time.time()\n"
             "while any(p.poll() is None for p in procs):\n    time.sleep(120)\n"
             "    print(f'[{(time.time()-t0)/60:.0f} min]', [open(f'{OUT}/stdout_gpu{g}.txt').read().strip().splitlines()[-1:] for g in range(ng)], flush=True)\n"
             "print('exit codes', [p.returncode for p in procs])\n"
             "for f in sorted(glob.glob(f'{OUT}/error_*.txt')): print(f, open(f).read())"),
        code("import pandas as pd\nrows = []\n"
             "for f in sorted(glob.glob(f'{OUT}/summary_*.json')):\n"
             "    r = json.load(open(f)); t = r.get('test') or r.get('lockbox') or {}\n"
             "    rows.append(dict(job=r['job'], best_epoch=r['best_epoch'], val_dice=r['val_dice'], minutes=r['seconds'] / 60, **t))\n"
             "pd.set_option('display.width', 250); print(pd.DataFrame(rows).to_string())\n"
             "import shutil; shutil.rmtree(f'{OUT}/_claims', ignore_errors=True); print(sorted(os.listdir(OUT)))"),
    ]
    nb = dict(cells=cells, metadata=dict(kernelspec=dict(display_name='Python 3', language='python', name='python3'), language_info=dict(name='python')), nbformat=4, nbformat_minor=5)
    d = os.path.join(ROOT, 'kernels', slug); os.makedirs(d, exist_ok=True)
    json.dump(nb, open(os.path.join(d, f'{slug}.ipynb'), 'w', encoding='utf-8'), indent=1)
    meta = dict(id=f'{OWNER}/{slug}', title='breast b13 lesion seg', code_file=f'{slug}.ipynb', language='python', kernel_type='notebook',
                is_private=True, enable_gpu=True, enable_tpu=False, enable_internet=True, dataset_sources=[BR_DATASET, f'{OWNER}/breast-seg-bundle'],
                competition_sources=[], kernel_sources=[], model_sources=[], machine_shape='NvidiaTeslaT4')
    json.dump(meta, open(os.path.join(d, 'kernel-metadata.json'), 'w'), indent=1)
    print(slug, 'written')


if __name__ == '__main__' and 'b13' in sys.argv:
    write_b13()


# ---------------------------------------------------------------- quota guard + partial B12c (one seed) for an account with little quota left
def add_deadline(slug, minutes):
    """Stop the workers after `minutes` of session time; runs finished before that are kept and saved."""
    p = os.path.join(ROOT, 'kernels', slug, f'{slug}.ipynb'); nb = json.load(open(p, encoding='utf-8')); hit = 0
    for c in nb['cells']:
        s = ''.join(c['source']) if isinstance(c['source'], list) else c['source']
        if s.startswith('import subprocess, sys, os, json, time, glob, shutil'):
            s += f"\nT_START, DEADLINE = time.time(), {minutes} * 60  # quota guard"; hit += 1
        if 'def launch():' in s:
            s = s.replace("        time.sleep(30)\n", "        time.sleep(30)\n        if time.time() - T_START > DEADLINE:\n"
                          "            print('DEADLINE reached: stopping workers; finished runs are kept', flush=True)\n"
                          "            [p.terminate() for p in procs]; break\n"); hit += 1
        c['source'] = s
    assert hit == 2, 'deadline patch failed'
    json.dump(nb, open(p, 'w', encoding='utf-8'), indent=1)


if __name__ == '__main__' and 'b12c_s42' in sys.argv:
    sel = json.load(open(os.path.join(ROOT, 'results', 'breast', 'feature_bank', 'SELECTION.json')))['selected']
    slug = 'breast-b12c-s42'
    jobs = [j for j in b12_jobs(sel, 'c') if j['seed'] == 42]
    write_kernel(slug, 'breast b12c s42', 'Breast US, amendment 1 (exploratory): the two best full fine-tuning baselines on the square ROI, '
                 'leave-one-country-out over 5 cohorts, seed 42 only (seeds 123/456 run separately); 60-minute quota guard.', jobs)
    m = json.load(open(os.path.join(ROOT, 'kernels', slug, 'kernel-metadata.json'))); m['dataset_sources'] = [BR_DATASET]
    json.dump(m, open(os.path.join(ROOT, 'kernels', slug, 'kernel-metadata.json'), 'w'), indent=1)
    add_deadline(slug, 60)


for _seed in (123, 456):   # usage: python make_kernels.py b12c_s123 <guard minutes>
    if __name__ == '__main__' and f'b12c_s{_seed}' in sys.argv:
        _mins = int(sys.argv[sys.argv.index(f'b12c_s{_seed}') + 1])
        sel = json.load(open(os.path.join(ROOT, 'results', 'breast', 'feature_bank', 'SELECTION.json')))['selected']
        slug = f'breast-b12c-s{_seed}'
        write_kernel(slug, f'breast b12c s{_seed}', 'Breast US, amendment 1 (exploratory): the two best full fine-tuning baselines on the square '
                     f'ROI, leave-one-country-out over 5 cohorts, seed {_seed} only; {_mins}-minute quota guard.',
                     [j for j in b12_jobs(sel, 'c') if j['seed'] == _seed])
        m = json.load(open(os.path.join(ROOT, 'kernels', slug, 'kernel-metadata.json'))); m['dataset_sources'] = [BR_DATASET]
        json.dump(m, open(os.path.join(ROOT, 'kernels', slug, 'kernel-metadata.json'), 'w'), indent=1)
        add_deadline(slug, _mins)


# ---------------------------------------------------------------- B14: final models on all 5 cohorts + blinded lock-box predictions (amendment 1, sections 3b and 4)
def b14_jobs(selected):
    """All candidates of section 3b plus the v3.0 recipe as registered, trained on all 5 cohorts (15 % group-disjoint validation),
    3 seeds. Each run also predicts the blinded lock-box rows (Bundle appends lockbox_crops.npz; labels never available here)."""
    lrs = json.load(open(os.path.join(ROOT, 'results', 'breast', 'tables', 'lr_choice.json')))
    base = json.load(open(os.path.join(ROOT, 'results', 'breast', 'tables', 'b12_baselines.json')))['baselines']
    jobs, t = [], br_tag(selected)
    for s in BR_SEEDS3:   # amendment 2, section 4: A (+ WiSE output = v3.0 recipe on sq), B, C, D, G; checkpoints for seed 42 (B17 starts from them)
        jobs.append(BR(f'BR_all5_FMA_{t}_sq_s{s}', 'all5', s, br_streams(selected), adapt='lpft', version='sq', save_ckpt=(s == 42)))   # A
        jobs.append(BR(f'BR_all5_FT_{t}_sq_s{s}', 'all5', s, br_streams(selected), version='sq', lr=lrs[t], save_ckpt=(s == 42)))       # B
    for s in BR_SEEDS3:
        for e in base:
            jobs.append(BR(f'BR_all5_FT_{br_tag(e)}_sq_s{s}', 'all5', s, br_streams(e), version='sq', lr=lrs[br_tag(e)], save_ckpt=(s == 42)))   # C, D
        jobs.append(BR(f'BR_all5_FT_convnext_tiny_whole_s{s}', 'all5', s, ['convnext_tiny'], version='whole', lr=lrs['convnext_tiny'], save_ckpt=(s == 42)))  # G
    return jobs


if __name__ == '__main__' and 'b14' in sys.argv:
    sel = json.load(open(os.path.join(ROOT, 'results', 'breast', 'feature_bank', 'SELECTION.json')))['selected']
    slug = 'breast-b14-final-all5'
    write_kernel(slug, 'breast b14 final all5', 'Breast US, amendment 1: final models trained on all 5 development cohorts (v2, full-FT '
                 f'{sel}, the two B12c baselines, and the v3.0 recipe), 3 seeds; predictions for the blinded GDPH&SYSUCC lock-box '
                 '(anonymous ids, no labels).', b14_jobs(sel))
    m = json.load(open(os.path.join(ROOT, 'kernels', slug, 'kernel-metadata.json')))
    m['dataset_sources'] = [BR_DATASET, f'{OWNER}/breast-lockbox-crops']
    json.dump(m, open(os.path.join(ROOT, 'kernels', slug, 'kernel-metadata.json'), 'w'), indent=1)


# ---------------------------------------------------------------- amendment 2: B16 (LODO completion + checkpoints) and B15 (in-domain XFT CV)
LODO_HELDS = ('whu', 'breast', 'busbra', 'busi', 'uclm')
INDOM = [('whu', [f'indom_whu_k10_f{i}' for i in range(10)])] + [(c, [f'indom_{c}_k5_f{i}' for i in range(5)]) for c in ('breast', 'busi', 'uclm')] \
        + [('busbra', [f'cv{k}' for k in range(1, 6)])]


def b16_jobs(selected, with_vit_s42=True):
    lrs = json.load(open(os.path.join(ROOT, 'results', 'breast', 'tables', 'lr_choice.json'))); t = br_tag(selected)
    base = json.load(open(os.path.join(ROOT, 'results', 'breast', 'tables', 'b12_baselines.json')))['baselines']
    vit = [BR(f'BR_lodo_{h}_FT_{t}_sq_s789', f'lodo_{h}', 789, br_streams(selected), version='sq', lr=lrs[t], save_ckpt=True) for h in LODO_HELDS]       # B, checkpoint seed
    if with_vit_s42:
        vit += [BR(f'BR_lodo_{h}_FT_{t}_sq_s42', f'lodo_{h}', 42, br_streams(selected), version='sq', lr=lrs[t]) for h in LODO_HELDS]                 # B, second seed
    jobs = vit + [BR(f'BR_lodo_{h}_FT_{br_tag(e)}_sq_s456', f'lodo_{h}', 456, br_streams(e), version='sq', lr=lrs[br_tag(e)], save_ckpt=True) for h in LODO_HELDS for e in base]  # C, D seed 3
    jobs += [BR(f'BR_lodo_{h}_FT_convnext_tiny_whole_s{s}', f'lodo_{h}', s, ['convnext_tiny'], version='whole', lr=lrs['convnext_tiny'], save_ckpt=(s == 456))
             for s in BR_SEEDS3 for h in LODO_HELDS]                                                                                                     # G
    return jobs


def b15_jobs(selected):
    lrs = json.load(open(os.path.join(ROOT, 'results', 'breast', 'tables', 'lr_choice.json'))); t = br_tag(selected)
    base = json.load(open(os.path.join(ROOT, 'results', 'breast', 'tables', 'b12_baselines.json')))['baselines']
    members = [(t, br_streams(selected), 'sq', 789)] + [(br_tag(e), br_streams(e), 'sq', 456) for e in base] + [('convnext_tiny', ['convnext_tiny'], 'whole', 456)]
    jobs = []
    for c, splits in INDOM:
        for sp in splits:
            for tag, st, ver, ck in members:
                jobs.append(BR(f'BR_{sp}_XFT_{tag}_{ver}_s42', sp, 42, st, version=ver, lr=0.3 * lrs[tag], epochs=20, warmup=1, ema=0.99, min_select_epoch=0,
                               keep_init=True, init_ckpt=f'FIND:ckpt_BR_lodo_{c}_FT_{tag}_{ver}_s{ck}.pt'))
    return jobs


if __name__ == '__main__' and 'b16' in sys.argv:
    sel = json.load(open(os.path.join(ROOT, 'results', 'breast', 'feature_bank', 'SELECTION.json')))['selected']
    slug = os.environ.get('B16_SLUG', 'breast-b16-lodo-ckpt')
    write_kernel(slug, slug.replace('-', ' '), 'Breast US, amendment 2: leave-one-country-out completion (full-FT DINOv3 ViT-L sq seeds 789/42, the two CNN '
                 'baselines sq seed 456, ConvNeXt-T on the whole image seeds 42/123/456) with checkpoints for the in-domain benchmarks (B15).',
                 b16_jobs(sel, with_vit_s42=os.environ.get('B16_VIT_S42', '1') == '1'))
    m = json.load(open(os.path.join(ROOT, 'kernels', slug, 'kernel-metadata.json'))); m['dataset_sources'] = [BR_DATASET]
    json.dump(m, open(os.path.join(ROOT, 'kernels', slug, 'kernel-metadata.json'), 'w'), indent=1)

if __name__ == '__main__' and 'b16s123' in sys.argv:   # PLAN_WIN WP6 item 1: third ViT-L LODO seed (decided before any B16 LODO result was opened)
    sel = json.load(open(os.path.join(ROOT, 'results', 'breast', 'feature_bank', 'SELECTION.json')))['selected']
    lrs = json.load(open(os.path.join(ROOT, 'results', 'breast', 'tables', 'lr_choice.json'))); t = br_tag(sel)
    slug = os.environ.get('B16B_SLUG', 'breast-b16b-vitl-s123')
    order = ('uclm', 'busi', 'whu', 'breast', 'busbra')                      # balances the two T4 workers (~3 h)
    write_kernel(slug, slug.replace('-', ' '), 'Breast US, PLAN_WIN WP6 item 1: third seed (123) of the full-FT DINOv3 ViT-L sq '
                 'leave-one-country-out runs, matching the 3 seeds of the B14 lock-box models.',
                 [BR(f'BR_lodo_{h}_FT_{t}_sq_s123', f'lodo_{h}', 123, br_streams(sel), version='sq', lr=lrs[t]) for h in order])
    m = json.load(open(os.path.join(ROOT, 'kernels', slug, 'kernel-metadata.json'))); m['dataset_sources'] = [BR_DATASET]
    json.dump(m, open(os.path.join(ROOT, 'kernels', slug, 'kernel-metadata.json'), 'w'), indent=1)

def wp6auto_jobs(selected):
    """PLAN_WIN WP6 item 2: fully automatic LODO check. The B16 checkpoints of the sq members (ViT-L s789, ConvNeXt-T and DenseNet-121
    s456), inference only (epochs=0, keep_init) on 'sq_auto' (crops from the automatic lesion finder's boxes). Same seed as the
    checkpoint, so validation rows equal the B16 run's. Control: the same checkpoints on 'sq' must reproduce B16's test logits."""
    lrs = json.load(open(os.path.join(ROOT, 'results', 'breast', 'tables', 'lr_choice.json'))); t = br_tag(selected)
    base = json.load(open(os.path.join(ROOT, 'results', 'breast', 'tables', 'b12_baselines.json')))['baselines']
    members = [(t, br_streams(selected), 789)] + [(br_tag(e), br_streams(e), 456) for e in base]
    kw = lambda h, tag, ck: dict(epochs=0, keep_init=True, min_select_epoch=0, lr=lrs[tag], init_ckpt=f'FIND:ckpt_BR_lodo_{h}_FT_{tag}_sq_s{ck}.pt')
    jobs = [BR(f'BR_lodo_{h}_AUTO_{tag}_sq_s{ck}', f'lodo_{h}', ck, st, version='sq_auto', **kw(h, tag, ck)) for h in LODO_HELDS for tag, st, ck in members]
    jobs += [BR(f'BR_lodo_whu_AUTOCTRL_{tag}_sq_s{ck}', 'lodo_whu', ck, st, version='sq', **kw('whu', tag, ck)) for tag, st, ck in members]
    return jobs


if __name__ == '__main__' and 'wp6auto' in sys.argv:
    sel = json.load(open(os.path.join(ROOT, 'results', 'breast', 'feature_bank', 'SELECTION.json')))['selected']
    slug, src = os.environ.get('WP6A_SLUG', 'breast-wp6-auto-lodo'), os.environ.get('B16_SLUG', 'breast-b16-lodo-ckpt')
    write_kernel(slug, slug.replace('-', ' '), 'Breast US, PLAN_WIN WP6 item 2: fully automatic leave-one-country-out check (B16 checkpoints, '
                 'inference only on square crops cut from the automatic lesion finder boxes; control on the radiologist-box crops).',
                 wp6auto_jobs(sel), kernel_sources=[f'{OWNER}/{src}'])
    m = json.load(open(os.path.join(ROOT, 'kernels', slug, 'kernel-metadata.json')))
    m['dataset_sources'] = [BR_DATASET, f'{OWNER}/breast-auto-dev-crops']
    json.dump(m, open(os.path.join(ROOT, 'kernels', slug, 'kernel-metadata.json'), 'w'), indent=1)


def wp6leaky_jobs():
    """PLAN_WIN WP6 item 3: BUSI under the leaky image-level 5-fold protocol vs the near-duplicate-grouped 5-fold protocol, with the
    same recipe (ConvNeXt-T full fine-tuning from ImageNet, the B12c learning rate), on the square crop and on the whole image.
    The difference is the leakage inflation; the leaky number is the one comparable with the image-level BUSI papers (0.97+)."""
    lrs = json.load(open(os.path.join(ROOT, 'results', 'breast', 'tables', 'lr_choice.json')))
    return [BR(f'BR_{sp}_FT_convnext_tiny_{ver}_s42', sp, 42, ['convnext_tiny'], version=ver, lr=lrs['convnext_tiny'])
            for ver in ('whole', 'sq') for i in range(5) for sp in (f'busileaky_f{i}', f'indom_busi_k5_f{i}')]


if __name__ == '__main__' and 'wp6leaky' in sys.argv:
    slug = os.environ.get('WP6L_SLUG', 'breast-wp6-busi-leaky')
    write_kernel(slug, slug.replace('-', ' '), 'Breast US, PLAN_WIN WP6 item 3: BUSI image-level (leaky) vs near-duplicate-grouped 5-fold CV, '
                 'ConvNeXt-T fine-tuned from ImageNet on the square crop and on the whole image (leakage inflation).', wp6leaky_jobs())
    m = json.load(open(os.path.join(ROOT, 'kernels', slug, 'kernel-metadata.json'))); m['dataset_sources'] = [BR_DATASET]
    json.dump(m, open(os.path.join(ROOT, 'kernels', slug, 'kernel-metadata.json'), 'w'), indent=1)


def b17_jobs(selected):
    """PLAN_WIN WP5: GDPH&SYSUCC in-domain 5-fold (after the lock-box was frozen and unblinded), the authors' folds (lbcv, HoVer-Trans
    protocol) and group-aware folds over near-duplicate groups (lbgcv). Members and settings as in B15, initialised from B14's all5 seed-42 checkpoints."""
    lrs = json.load(open(os.path.join(ROOT, 'results', 'breast', 'tables', 'lr_choice.json'))); t = br_tag(selected)
    base = json.load(open(os.path.join(ROOT, 'results', 'breast', 'tables', 'b12_baselines.json')))['baselines']
    members = [(t, br_streams(selected), 'sq')] + [(br_tag(e), br_streams(e), 'sq') for e in base] + [('convnext_tiny', ['convnext_tiny'], 'whole')]
    return [BR(f'BR_{p}{i}_XFT_{tag}_{ver}_s42', f'{p}{i}', 42, st, version=ver, lr=0.3 * lrs[tag], epochs=20, warmup=1, ema=0.99, min_select_epoch=0,
               keep_init=True, init_ckpt=f'FIND:ckpt_BR_all5_FT_{tag}_{ver}_s42.pt')
            for p in ('lbcv', 'lbgcv') for i in range(5) for tag, st, ver in members]


if __name__ == '__main__' and 'b17' in sys.argv:
    sel = json.load(open(os.path.join(ROOT, 'results', 'breast', 'feature_bank', 'SELECTION.json')))['selected']
    slug, src = os.environ.get('B17_SLUG', 'breast-b17-gdph-indomain'), os.environ.get('B14_SLUG', 'breast-b14-final-all5')
    write_kernel(slug, slug.replace('-', ' '), 'Breast US, PLAN_WIN WP5 (after unblinding): GDPH&SYSUCC in-domain 5-fold, authors\' folds (HoVer-Trans '
                 'protocol) and near-duplicate-grouped folds; members fine-tuned inside the cohort from the all5 checkpoints (B14).',
                 b17_jobs(sel), kernel_sources=[f'{OWNER}/{src}'])
    m = json.load(open(os.path.join(ROOT, 'kernels', slug, 'kernel-metadata.json')))
    m['dataset_sources'] = [BR_DATASET, f'{OWNER}/breast-lockbox-crops', f'{OWNER}/breast-lockbox-labels']
    json.dump(m, open(os.path.join(ROOT, 'kernels', slug, 'kernel-metadata.json'), 'w'), indent=1)

if __name__ == '__main__' and 'b15' in sys.argv:
    sel = json.load(open(os.path.join(ROOT, 'results', 'breast', 'feature_bank', 'SELECTION.json')))['selected']
    slug, src = os.environ.get('B15_SLUG', 'breast-b15-indomain'), os.environ.get('B16_SLUG', 'breast-b16-lodo-ckpt')
    write_kernel(slug, slug.replace('-', ' '), 'Breast US, amendment 2 section 3: protocol-matched in-domain benchmarks (WHU 10-fold, BrEaST/BUSI/UCLM 5-fold '
                 'group CV, BUS-BRA official folds); every member fine-tuned inside the cohort from its leave-that-cohort-out checkpoint (B16).',
                 b15_jobs(sel), kernel_sources=[f'{OWNER}/{src}'])
    m = json.load(open(os.path.join(ROOT, 'kernels', slug, 'kernel-metadata.json'))); m['dataset_sources'] = [BR_DATASET]
    json.dump(m, open(os.path.join(ROOT, 'kernels', slug, 'kernel-metadata.json'), 'w'), indent=1)
