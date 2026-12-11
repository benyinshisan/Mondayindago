"""Verify downloaded raw evidence bytes, optionally including Git's stored bytes.

Author: 陈博文 2260031814. Uses only the Python standard library.
"""
import argparse
import hashlib
import io
import json
import subprocess
import zipfile
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=Path('results/pong_feedback'))
    parser.add_argument('--git-ref', help='Also verify the committed Git archive, for example HEAD')
    args = parser.parse_args()
    root = args.results.resolve()
    entries = json.loads((root / 'manifest.json').read_text(encoding='utf-8-sig'))
    archive = None
    if args.git_ref:
        repo = Path(subprocess.check_output(['git', '-C', str(root), 'rev-parse', '--show-toplevel'], text=True).strip())
        commit = subprocess.check_output(['git', '-C', str(repo), 'rev-parse', '--verify', '--end-of-options', args.git_ref + '^{commit}'], text=True).strip()
        prefix = root.relative_to(repo).as_posix()
        archive = zipfile.ZipFile(io.BytesIO(subprocess.check_output(['git', '-C', str(repo), 'archive', '--format=zip', commit, prefix])))
    total = 0
    for entry in entries:
        file = (root / entry['path']).resolve()
        file.relative_to(root)
        data = file.read_bytes()
        assert len(data) == entry['bytes'], entry['path']
        assert hashlib.sha256(data).hexdigest() == entry['sha256'], entry['path']
        if archive is not None:
            assert archive.read(prefix + '/' + entry['path']) == data, 'Git bytes differ: ' + entry['path']
        total += len(data)
    print(json.dumps({'status': 'passed', 'files': len(entries), 'bytes': total, 'git_verified': bool(args.git_ref)}))


if __name__ == '__main__':
    main()
