"""Scan files for keys, tokens and passwords before anything is pushed or uploaded. Prints file:line and the kind of match,
never the matched text. Exit code 1 if anything is found.

    python scripts/scan_secrets.py DIR_OR_FILE [...]   [--git]   (--git: scan only the files git would commit in that repo)
    SECRET_FILES=path1;path2   also flags any exact value found in those key files (the values are never printed)
"""
import os, re, subprocess, sys

PATTERNS = {
    'Hugging Face token': rb'hf_[A-Za-z0-9]{30,}',
    'GitHub token': rb'(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{40,})',
    'AWS access key': rb'AKIA[0-9A-Z]{16}',
    'private key': rb'-----BEGIN [A-Z ]*PRIVATE KEY-----',
    'Slack token': rb'xox[abprs]-[A-Za-z0-9-]{10,}',
    'API key (sk-)': rb'\bsk-(?:ant-)?[A-Za-z0-9_-]{20,}',
    'Kaggle key': rb'"key"\s*:\s*"[0-9a-f]{32}"',
    'Vercel token variable': rb'VERCEL_TOKEN\s*[=:]\s*\S{8,}',
    'assigned secret': rb'(?i)(?:api[_-]?key|secret|token|passw(?:or)?d)\s*[:=]\s*["\'][^"\'\s]{12,}["\']',
}
SKIP_DIRS = {'.git', 'node_modules', '__pycache__', '.venv', 'venv'}
MAX_BYTES = 50 * 1024 * 1024


def files(paths, git):
    for p in paths:
        if git:
            out = subprocess.run(['git', '-C', p, 'ls-files', '-co', '--exclude-standard', '-z'], capture_output=True, check=True).stdout
            yield from (os.path.join(p, f) for f in out.decode().split('\0') if f)
        elif os.path.isfile(p):
            yield p
        else:
            for root, dirs, fs in os.walk(p):
                dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
                yield from (os.path.join(root, f) for f in fs)


def main():
    git = '--git' in sys.argv
    paths = [a for a in sys.argv[1:] if a != '--git'] or ['.']
    exact = []
    for kf in filter(None, os.environ.get('SECRET_FILES', '').split(';')):
        exact += [v for v in re.split(rb'\s+', open(kf, 'rb').read()) if len(v) >= 16]
    found = skipped = n = 0
    for f in files(paths, git):
        if os.path.getsize(f) > MAX_BYTES:
            skipped += 1; continue
        data = open(f, 'rb').read(); n += 1
        hits = [(k, m.start()) for k, rx in PATTERNS.items() for m in re.finditer(rx, data)]
        hits += [('value from a key file', data.find(v)) for v in exact if v in data]
        for kind, pos in hits:
            line = data.count(b'\n', 0, pos) + 1
            print(f'{f}:{line}: possible {kind}'); found += 1
    print(f'scanned {n} files, skipped {skipped} files over 50 MB (model weights), findings: {found}')
    sys.exit(1 if found else 0)


if __name__ == '__main__':
    main()
