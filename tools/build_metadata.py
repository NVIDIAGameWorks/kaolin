# Copyright (c) 2019-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Source identity and version metadata for local Kaolin wheels."""

import hashlib
import json
import subprocess
from pathlib import Path

TORCH_MIN_VER = '2.5.1'
TORCH_MAX_VER = '2.14.1'
NODE_MIN_MAJOR = 25


def git(root, *args):
    """Run a read-only Git query in the source checkout."""
    return subprocess.check_output(
        ['git', '-C', str(root), *args], text=True).rstrip('\n')


def source_files(root):
    """List checkout files, including untracked source and submodule files."""
    names = git(root, 'ls-files', '-z', '--cached', '--others',
                '--exclude-standard').split('\0')
    files = set()
    for name in filter(None, names):
        path = root / name
        if path.is_dir():  # Git lists submodules as directories.
            files.update(p.relative_to(root) for p in path.rglob('*')
                         if p.is_file() and '.git' not in p.parts)
        elif path.is_file():
            files.add(Path(name))
    return sorted(files)


def file_digest(path):
    """Return a file's SHA-256 without loading it all into memory."""
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def fingerprint(value):
    """Return a stable short identifier for JSON-compatible build inputs."""
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()[:12]


def content_digest(root, files):
    """Fingerprint the contents of the given files under root."""
    return fingerprint([(p.as_posix(), file_digest(root / p)) for p in files])


def source_info(root, files):
    """Describe the revision and exact checkout contents being packaged."""
    return {
        'commit': git(root, 'rev-parse', 'HEAD'),
        'description': git(root, 'describe', '--tags', '--long', '--always',
                           '--match', 'v[0-9]*'),
        'dirty': bool(git(root, 'status', '--porcelain', '--untracked-files=all')),
        'digest': content_digest(root, files),
    }


def local_version(base, source, target, build_id):
    """Distinguish development snapshots and locally compiled variants."""
    from packaging.version import Version

    description = source['description'].rsplit('-', 2)
    tag, distance = None, 0
    if len(description) == 3:
        tag, distance = Version(description[0].removeprefix('v')), int(description[1])
    version = Version(base)
    if tag != version or distance or source['dirty']:
        # version.txt is the next release unless that release is already tagged.
        if tag is not None and version <= tag:
            release = list(tag.release)
            release[-1] += 1
            version = Version('.'.join(map(str, release)))
        base = f'{version.base_version}.dev{distance}'
    variant = 'cpu' if target['backend'] == 'cpu' else 'cu' + target['cuda'].replace('.', '')
    dirty = '.dirty' if source['dirty'] else ''
    torch_version = Version(target['torch']).base_version
    return (f'{base}+g{source["commit"][:8]}{dirty}'
            f'.torch{torch_version}.{variant}.b{build_id}')


def read_build_info(root):
    """Read metadata injected into a staged local build, if present."""
    path = Path(root) / 'kaolin' / '_build_info.json'
    return json.loads(path.read_text()) if path.exists() else None
