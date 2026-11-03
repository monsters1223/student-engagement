"""Read-only snapshot of public CMOSE history; never executes downloaded code."""
from __future__ import annotations

import hashlib
import io
import json
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from urllib.request import Request, urlopen
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / 'data/cmose_audit/author_reference_v1'
PIN = '23a56b73af5c99a9c463a15483ed5444f9f22907'


def get(url):
    with urlopen(Request(url, headers={'User-Agent': 'CMOSE-reproduction-audit'}), timeout=30) as response:
        return response.read()


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    histories = {}
    for repo in ('JasonWUCHI/CMOSE', 'monsters1223/CMOSE'):
        histories[repo] = json.loads(get(f'https://api.github.com/repos/{repo}/commits?per_page=100'))
    if any(history[0]['sha'] != PIN for history in histories.values()):
        raise RuntimeError('Remote HEAD differs from the agreed pin; inspect before updating reference.')
    manifest = {'retrieved_utc': datetime.now(timezone.utc).isoformat(), 'pin': PIN,
                'histories': histories, 'snapshots': []}
    for commit in histories['JasonWUCHI/CMOSE']:
        sha = commit['sha']
        archive_url = f'https://codeload.github.com/JasonWUCHI/CMOSE/zip/{sha}'
        raw = get(archive_url)
        files = []
        with ZipFile(io.BytesIO(raw)) as archive:
            for item in archive.infolist():
                relative = PurePosixPath(*PurePosixPath(item.filename).parts[1:])
                if item.is_dir() or relative.suffix not in ('.py', '.md', '.csv', '.json', '.yaml', '.yml', '.txt'):
                    continue
                if relative.is_absolute() or '..' in relative.parts:
                    raise ValueError('Unsafe archive path')
                content = archive.read(item)
                target = DEST / sha / Path(*relative.parts)
                target.parent.mkdir(parents=True, exist_ok=True)
                if target.exists() and target.read_bytes() != content:
                    raise RuntimeError(f'Existing reference changed: {target}')
                target.write_bytes(content)
                files.append({'path': str(relative), 'bytes': len(content),
                              'sha256': hashlib.sha256(content).hexdigest()})
        manifest['snapshots'].append({'commit': sha, 'archive_url': archive_url,
                                      'archive_sha256': hashlib.sha256(raw).hexdigest(), 'files': files})
        print(f'{sha}: {len(files)} reference files', flush=True)
    (DEST / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print('Saved', DEST)


if __name__ == '__main__':
    main()
