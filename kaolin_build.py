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

"""Build, install, and inspect local Kaolin wheels using the active Python."""

import argparse
import importlib.util
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import sysconfig
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parent
WHEELS = ROOT / 'dist' / 'local'


def _load_build_metadata():
    module = sys.modules.get('_kaolin_build_metadata')
    if module is not None:
        return module
    path = ROOT / 'tools' / 'build_metadata.py'
    spec = importlib.util.spec_from_file_location('_kaolin_build_metadata', path)
    module = importlib.util.module_from_spec(spec)
    sys.modules['_kaolin_build_metadata'] = module
    spec.loader.exec_module(module)
    return module


_build_metadata = _load_build_metadata()
NODE_MIN_MAJOR = _build_metadata.NODE_MIN_MAJOR
TORCH_MIN_VER = _build_metadata.TORCH_MIN_VER
TORCH_MAX_VER = _build_metadata.TORCH_MAX_VER
content_digest = _build_metadata.content_digest
file_digest = _build_metadata.file_digest
fingerprint = _build_metadata.fingerprint
local_version = _build_metadata.local_version
source_files = _build_metadata.source_files
source_info = _build_metadata.source_info


def environment(backend='auto', arch=None):
    """Describe runtime compatibility without requiring build tools."""
    try:
        import torch
    except ImportError as error:
        raise ImportError('Install PyTorch in this Python environment first; '
                          'see https://pytorch.org/get-started/locally/.') from error

    if backend == 'auto':
        backend = 'cuda' if torch.version.cuda else 'cpu'
    if backend == 'cuda' and (not torch.version.cuda or sys.platform == 'darwin'):
        raise ValueError('CUDA builds require CUDA-enabled PyTorch on Linux or Windows.')
    arches = arch or os.environ.get('TORCH_CUDA_ARCH_LIST', '')
    if backend == 'cuda' and not arches and torch.cuda.is_available():
        arches = ';'.join(sorted({
            '.'.join(map(str, torch.cuda.get_device_capability(i)))
            for i in range(torch.cuda.device_count())
        }))
    arches = (sorted(set(arches.replace(' ', ';').split(';')) - {''})
              if backend == 'cuda' else [])
    if any(not re.fullmatch(r'\d+\.\d+(\+PTX)?', a) for a in arches):
        raise ValueError('Use numeric CUDA architectures, for example --arch "8.6;9.0+PTX".')
    return {
        'python': (f'{sys.implementation.name}-'
                   f'{sys.version_info.major}.{sys.version_info.minor}'),
        'platform': sysconfig.get_platform(),
        'libc': list(platform.libc_ver()),
        'torch': torch.__version__,
        'cuda': torch.version.cuda,
        'backend': backend,
        'architectures': arches,
        'cxx11_abi': torch.compiled_with_cxx11_abi(),
    }


def prerequisites(target):
    """Collect missing build prerequisites before starting compilation."""
    from packaging.version import Version

    problems = []
    if not shutil.which('git') or not (ROOT / '.git').exists():
        problems.append('Build from a Git checkout with Git available on PATH.')
    torch_version = Version(Version(target['torch']).base_version)
    if not Version(TORCH_MIN_VER) <= torch_version <= Version(TORCH_MAX_VER):
        if 'IGNORE_TORCH_VER' not in os.environ:
            problems.append(f'PyTorch {target["torch"]} is outside the supported '
                            f'{TORCH_MIN_VER}–{TORCH_MAX_VER} range.')
    # Do not look up pip here: on Python < 3.12 setuptools reacts to a pip lookup by
    # disabling its bundled distutils, and its import (below, through torch) then fails.
    packages = ['setuptools', 'wheel', 'packaging', 'numpy']
    if 'KAOLIN_SKIP_DASH_BUILD' not in os.environ:
        packages.append('dash')
    missing = [name for name in packages if importlib.util.find_spec(name) is None]
    if missing:
        problems.append(f'Missing {", ".join(missing)}. Install build dependencies: '
                        'python -m pip install -r tools/build_requirements.txt '
                        '-r tools/viz_requirements.txt -r tools/requirements.txt')
    if not shutil.which('ninja'):
        problems.append('Install Ninja: python -m pip install ninja')
    compiler = os.environ.get('CXX', 'cl' if os.name == 'nt' else 'c++')
    if not shutil.which(compiler):
        problems.append(f'C++ compiler {compiler!r} not found. Install a compiler; '
                        'on Windows use an x64 Native Tools Command Prompt.')
    if target['backend'] == 'cuda':
        from torch.utils.cpp_extension import CUDA_HOME

        executable = 'nvcc.exe' if os.name == 'nt' else 'nvcc'
        nvcc = Path(CUDA_HOME or '') / 'bin' / executable
        if not CUDA_HOME or not nvcc.is_file():
            problems.append('CUDA toolkit not found. Install a matching toolkit and set CUDA_HOME.')
        if not target['architectures']:
            problems.append('No visible GPU. Specify --arch "8.6" (or the target GPU architecture).')
    if 'KAOLIN_SKIP_DASH_BUILD' not in os.environ:
        if not shutil.which('node') or not shutil.which('npm'):
            problems.append(f'Install Node.js >= {NODE_MIN_MAJOR} and npm for the viewer build.')
        else:
            version = subprocess.check_output(['node', '--version'], text=True)
            if int(version.lstrip('v').split('.')[0]) < NODE_MIN_MAJOR:
                problems.append(f'Upgrade Node.js to >= {NODE_MIN_MAJOR} '
                                'for the viewer build.')
    return problems


def check_torchvision():
    """Catch a missing or mismatched TorchVision before compiling/installing."""
    try:
        import torchvision  # noqa: F401
    except (ImportError, RuntimeError) as error:
        raise RuntimeError(
            'Install torchvision matching your PyTorch version and CPU/CUDA '
            'variant (https://pytorch.org/get-started/previous-versions/). '
            f'TorchVision import failed: {error}') from error


def wheel_info(wheel):
    """Read the build manifest carried inside a wheel."""
    with zipfile.ZipFile(wheel) as archive:
        if 'kaolin/_build_info.json' not in archive.namelist():
            raise ValueError(f'{wheel}: no local build metadata; use pip directly for external wheels.')
        return json.loads(archive.read('kaolin/_build_info.json'))


def incompatibilities(wheel, info, target):
    """Explain conservative runtime mismatches; compilers are not required."""
    from packaging.tags import sys_tags
    from packaging.utils import parse_wheel_filename

    name, version, _, tags = parse_wheel_filename(wheel.name)
    reasons = []
    if name != 'kaolin' or str(version) != info['version']:
        reasons.append('wheel name/version does not match its metadata')
    if not tags.intersection(sys_tags()):
        reasons.append('Python/platform wheel tags do not match')
    built = info['target']
    for key in ('python', 'platform', 'libc', 'torch', 'cuda', 'backend', 'cxx11_abi'):
        if built[key] != target[key]:
            reasons.append(f'{key}: built for {built[key]!r}, current {target[key]!r}')
    for arch in target['architectures']:
        capability = float(arch.removesuffix('+PTX'))
        if not any(a.removesuffix('+PTX') == arch.removesuffix('+PTX') or
                   (a.endswith('+PTX') and float(a[:-4]) <= capability)
                   for a in built['architectures']):
            reasons.append(f'GPU architecture {arch} is not covered')
    return reasons


def find_wheel(directory, target, build_id=None):
    """Choose one compatible wheel, requiring an explicit file if ambiguous."""
    explicit = directory.is_file()
    candidates = ([directory] if explicit
                  else sorted(directory.rglob('kaolin-*.whl')))
    matches = []
    for wheel in candidates:
        try:
            info = wheel_info(wheel)
        except (ValueError, zipfile.BadZipFile) as error:
            if explicit:
                raise
            print(f'Skipping {wheel.name}: {error}')
            continue
        if build_id and info['build_id'] != build_id:
            continue
        reasons = incompatibilities(wheel, info, target)
        if reasons:
            print(f'Skipping {wheel.name}: {"; ".join(reasons)}')
        else:
            matches.append(wheel)
    if len(matches) > 1:
        raise ValueError('Several compatible wheels found; use --from with one exact wheel:\n' +
                         '\n'.join(map(str, matches)))
    return matches[0] if matches else None


def build_inputs(target):
    """Identify the current checkout and build settings for local caching."""
    files = source_files(ROOT)
    source = source_info(ROOT, files)
    options = {key: os.environ.get(key) for key in (
        'CC', 'CXX', 'CFLAGS', 'CXXFLAGS', 'LDFLAGS', 'CUDA_HOME', 'CUB_HOME',
        'KAOLIN_SKIP_DASH_BUILD', 'IGNORE_TORCH_VER',
    )}
    info = {'source': source, 'target': target, 'options': options}
    info['build_id'] = fingerprint(info)
    info['version'] = local_version(
        (ROOT / 'version.txt').read_text().strip(), source, target,
        info['build_id'])
    return files, info


def build_wheel(files, info):
    """Build a wheel from a fresh source copy and keep its log and metadata."""
    problems = prerequisites(info['target'])
    if problems:
        raise ValueError('\n'.join(problems))
    output = WHEELS / info['build_id']
    output.mkdir(parents=True, exist_ok=True)
    print(f'Building {info["version"]}\nOutput: {output}', flush=True)
    env = os.environ.copy()
    env['KAOLIN_BUILD_BACKEND'] = info['target']['backend']
    env['FORCE_CUDA'] = '1' if info['target']['backend'] == 'cuda' else '0'
    env['TORCH_CUDA_ARCH_LIST'] = ';'.join(info['target']['architectures'])
    env.setdefault('MAX_JOBS', '2')
    # The frontend and native extension both generate files: stage them away
    # from the checkout so switching environments cannot reuse stale objects.
    with tempfile.TemporaryDirectory(prefix='kaolin-build-') as temporary:
        stage = Path(temporary)
        for relative in files:
            destination = stage / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / relative, destination)
        # The fingerprint was taken from the checkout before this copy: make sure
        # the files that will be compiled are the ones that were fingerprinted.
        if content_digest(stage, files) != info['source']['digest']:
            raise RuntimeError('Source files changed while the build was being prepared. '
                               'Run the command again.')
        (stage / 'kaolin' / '_build_info.json').write_text(
            json.dumps(info, indent=2))
        command = [sys.executable, '-m', 'pip', 'wheel', '.', '--no-build-isolation',
                   '--no-deps', '--wheel-dir', str(stage / 'dist'), '-v']
        with (output / 'build.log').open('w', encoding='utf-8') as log:
            with subprocess.Popen(command, cwd=stage, env=env, stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT, text=True,
                                  encoding='utf-8', errors='replace') as process:
                for line in process.stdout:
                    print(line, end='', flush=True)
                    log.write(line)
                if process.wait():
                    raise RuntimeError(f'Build failed. See {output / "build.log"}')
        wheels = list((stage / 'dist').glob('kaolin-*.whl'))
        if len(wheels) != 1:
            raise RuntimeError(f'Expected one Kaolin wheel, found {len(wheels)}. See {output}')
        wheel = output / wheels[0].name
        staged_wheel = output / f'.{wheels[0].name}.{os.getpid()}.tmp'
        staged_report = output / f'.build.{os.getpid()}.json.tmp'
        try:
            shutil.copy2(wheels[0], staged_wheel)
            report = dict(info, wheel=wheel.name, sha256=file_digest(staged_wheel))
            staged_report.write_text(json.dumps(report, indent=2))
            os.replace(staged_wheel, wheel)
            os.replace(staged_report, output / 'build.json')
        except BaseException:
            staged_wheel.unlink(missing_ok=True)
            staged_report.unlink(missing_ok=True)
            raise
    print(f'Wheel: {wheel}')
    return wheel


def install_wheel(wheel, target):
    """Install with Torch constrained, then verify outside the source tree."""
    info = wheel_info(wheel)
    reasons = incompatibilities(wheel, info, target)
    if reasons:
        raise ValueError('\n'.join(reasons))
    report = wheel.parent / 'build.json'
    if report.exists():
        saved = json.loads(report.read_text())
        if saved['wheel'] == wheel.name and saved['sha256'] != file_digest(wheel):
            raise ValueError(f'Checksum mismatch: {wheel}')
    with tempfile.TemporaryDirectory(prefix='kaolin-install-') as temporary:
        constraints = Path(temporary) / 'constraints.txt'
        constraints.write_text(f'torch=={target["torch"]}\n')
        sys.stdout.flush()  # Keep our messages ahead of the subprocess output when piped.
        subprocess.run([sys.executable, '-m', 'pip', 'install', str(wheel),
                        '--constraint', str(constraints)], cwd=temporary, check=True)
        check = ('import kaolin, kaolin._C; '
                 'from importlib.metadata import version; '
                 'assert kaolin.__version__ == version("kaolin") == '
                 + repr(info['version']) + '; '
                 'print("Verified", kaolin.__version__, "at", kaolin.__file__)')
        subprocess.run([sys.executable, '-I', '-c', check], cwd=temporary, check=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    for name in ('build', 'install', 'doctor', 'list'):
        command = commands.add_parser(name)
        command.add_argument('--backend', choices=('auto', 'cpu', 'cuda'), default='auto')
        command.add_argument('--arch', help='CUDA architectures, e.g. "8.6;9.0+PTX"')
        if name == 'install':
            command.add_argument('--from', dest='wheel_source', type=Path,
                                 help='Install an existing wheel or search a directory; never build')
    commands.add_parser('inspect').add_argument('wheel', type=Path)
    args = parser.parse_args(argv)
    if args.command == 'inspect':
        print(json.dumps(wheel_info(args.wheel.resolve()), indent=2))
        return 0
    target = environment(args.backend, args.arch)
    if args.command in ('doctor', 'install'):
        check_torchvision()
    if args.command == 'list':
        for wheel in sorted(WHEELS.rglob('kaolin-*.whl')):
            try:
                info = wheel_info(wheel)
            except (ValueError, zipfile.BadZipFile) as error:
                print(f'{wheel}\n  {error}')
                continue
            reasons = incompatibilities(wheel, info, target)
            print(f'{wheel}\n  {"; ".join(reasons) if reasons else "compatible"}')
        return 0
    print(f'Python: {sys.executable}\n' + json.dumps(target, indent=2))
    if args.command == 'doctor':
        problems = prerequisites(target)
        print('\n'.join(problems) if problems else 'Ready to build.')
        return int(bool(problems))
    if args.command == 'install' and args.wheel_source:
        directory = args.wheel_source.resolve()
        wheel = find_wheel(directory, target)
        if wheel is None:
            raise ValueError(f'No compatible local Kaolin wheel found in {directory}')
    else:
        files, info = build_inputs(target)
        wheel = (find_wheel(WHEELS, target, info['build_id'])
                 if args.command == 'install' else None)
        if wheel:
            print(f'Reusing {wheel}')
        else:
            wheel = build_wheel(files, info)
    if args.command == 'install':
        install_wheel(wheel, target)
    return 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except (OSError, ValueError, RuntimeError, ImportError,
            subprocess.CalledProcessError, zipfile.BadZipFile) as error:
        print(f'Error: {error}', file=sys.stderr)
        sys.exit(1)
