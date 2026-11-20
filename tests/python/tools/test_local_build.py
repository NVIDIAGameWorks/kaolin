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

import copy
import io
import json
import os
from pathlib import Path
import re
import runpy
import shutil
import subprocess
from types import SimpleNamespace
import sys
import zipfile

from packaging.tags import sys_tags
from packaging.version import Version
import pytest

ROOT = Path(__file__).resolve().parents[3]
if not (ROOT / 'kaolin_build.py').is_file():
    pytest.skip('Local build utility is absent in wheel-only test images.',
                allow_module_level=True)

# CI invokes the pytest executable with importlib mode, which does not add
# the checkout root to sys.path. Keep this adjustment local to these imports.
sys.path.insert(0, str(ROOT))
try:
    import kaolin_build as build
    metadata = build._build_metadata
finally:
    sys.path.pop(0)


@pytest.fixture
def target():
    return {
        'python': 'cpython-3.11', 'platform': 'linux-x86_64',
        'libc': ['glibc', '2.35'], 'torch': '2.8.0+cu128',
        'cuda': '12.8', 'backend': 'cuda', 'architectures': ['8.6'],
        'cxx11_abi': True,
    }


def make_wheel(directory, target, version='0.19.0.dev70+g12345678.b123456'):
    directory.mkdir(parents=True, exist_ok=True)
    info = {
        'version': version, 'target': copy.deepcopy(target), 'build_id': '123456',
        'source': {'commit': '12345678', 'dirty': False, 'digest': 'abc'},
    }
    wheel = directory / f'kaolin-{version}-{next(sys_tags())}.whl'
    with zipfile.ZipFile(wheel, 'w') as archive:
        archive.writestr('kaolin/_build_info.json', json.dumps(info))
    return wheel, info


@pytest.mark.parametrize('description,dirty,expected', [
    ('v0.18.0-70-g12345678', False, '0.19.0.dev70'),
    ('v0.19.0-0-g12345678', False, '0.19.0'),
    ('v0.19.0-2-g12345678', False, '0.19.1.dev2'),
    ('v0.19.0-0-g12345678', True, '0.19.1.dev0'),
    ('12345678', False, '0.19.0.dev0'),
])
def test_source_versions(description, dirty, expected, target):
    source = {'description': description, 'dirty': dirty, 'commit': '12345678'}
    version = Version(metadata.local_version('0.19.0', source, target, 'abc123'))
    assert version.public == expected
    assert 'torch2.8.0.cu128' in version.local
    assert ('dirty' in version.local) == dirty


@pytest.mark.parametrize('key,value', [
    ('torch', '2.9.0+cu128'), ('cuda', '12.6'), ('backend', 'cpu'),
    ('python', 'cpython-3.12'), ('libc', ['glibc', '2.31']),
    ('platform', 'win-amd64'), ('cxx11_abi', False),
])
def test_rejects_incompatible_runtime(tmp_path, target, key, value):
    wheel, info = make_wheel(tmp_path, target)
    current = dict(target, **{key: value})
    assert any(key in reason for reason in build.incompatibilities(wheel, info, current))


def test_ptx_coverage(tmp_path, target):
    wheel, info = make_wheel(tmp_path, target)
    current = dict(target, architectures=['9.0'])
    assert build.incompatibilities(wheel, info, current)
    info['target']['architectures'] = ['8.6+PTX']
    assert not build.incompatibilities(wheel, info, current)
    current['architectures'] = ['8.0']
    assert build.incompatibilities(wheel, info, current)


def test_explicit_source_does_not_build(tmp_path, target, monkeypatch):
    monkeypatch.setattr(build, 'environment', lambda *args: target)
    monkeypatch.setattr(build, 'check_torchvision', lambda: None)
    monkeypatch.setattr(build, 'build_wheel', lambda *args: pytest.fail('unexpected build'))
    with pytest.raises(ValueError, match='No compatible.*' + re.escape(str(tmp_path.resolve()))):
        build.main(['install', '--from', str(tmp_path)])


def test_ambiguous_directory_requires_explicit_wheel(tmp_path, target):
    first, _ = make_wheel(tmp_path / 'one', target)
    second, _ = make_wheel(tmp_path / 'two', target, '0.19.0.dev71+g87654321')
    with pytest.raises(ValueError, match='Several compatible wheels'):
        build.find_wheel(tmp_path, target)
    assert build.find_wheel(first, target) == first
    assert build.find_wheel(second, target) == second


def test_wheel_directory_can_also_contain_dependencies(tmp_path, target):
    wheel, _ = make_wheel(tmp_path, target)
    (tmp_path / 'numpy-2.0.0-py3-none-any.whl').write_bytes(b'unrelated wheel')
    assert build.find_wheel(tmp_path, target) == wheel


def test_checksum_failure_happens_before_install(tmp_path, target, monkeypatch):
    wheel, _ = make_wheel(tmp_path, target)
    (tmp_path / 'build.json').write_text(json.dumps({'wheel': wheel.name, 'sha256': 'wrong'}))
    monkeypatch.setattr(subprocess, 'run', lambda *args, **kwargs: pytest.fail('unexpected install'))
    with pytest.raises(ValueError, match='Checksum mismatch'):
        build.install_wheel(wheel, target)


def test_install_constrains_torch_and_verifies_outside_checkout(tmp_path, target, monkeypatch):
    wheel, info = make_wheel(tmp_path, target)
    calls = []

    class Stream(io.StringIO):
        """Buffered output, as when stdout is a file or a pipe."""
        flushed = True

        def write(self, text):
            self.flushed = False
            return super().write(text)

        def flush(self):
            self.flushed = True

    def run(command, **kwargs):
        calls.append(command)
        assert sys.stdout.flushed  # messages printed so far precede the subprocess output
        assert Path(kwargs['cwd']) != build.ROOT
        if '--constraint' in command:
            constraint = Path(command[command.index('--constraint') + 1])
            assert constraint.read_text() == 'torch==2.8.0+cu128\n'

    monkeypatch.setattr(subprocess, 'run', run)
    monkeypatch.setattr(sys, 'stdout', Stream())
    print(f'Reusing {wheel}')
    build.install_wheel(wheel, target)
    assert calls[0][4] == str(wheel)
    assert '-I' in calls[1]
    assert info['version'] in calls[1][-1]


def test_build_settings_and_source_changes_change_identity(tmp_path, target, monkeypatch):
    (tmp_path / 'version.txt').write_text('0.19.0')
    monkeypatch.setattr(build, 'ROOT', tmp_path)
    monkeypatch.setattr(build, 'source_files', lambda root: [])
    source = {'description': 'v0.18.0-70-g12345678', 'commit': '12345678',
              'dirty': False, 'digest': 'source1'}
    monkeypatch.setattr(build, 'source_info', lambda *args: dict(source))
    monkeypatch.delenv('KAOLIN_SKIP_DASH_BUILD', raising=False)
    _, initial = build.build_inputs(target)
    monkeypatch.setenv('KAOLIN_SKIP_DASH_BUILD', '')  # Presence skips the build.
    _, skipped = build.build_inputs(target)
    assert initial['build_id'] != skipped['build_id']
    source['digest'] = 'source2'
    _, changed = build.build_inputs(target)
    assert skipped['build_id'] != changed['build_id']


def test_source_files_include_untracked_and_submodule_contents(tmp_path, monkeypatch):
    (tmp_path / 'changed.py').write_text('source')
    (tmp_path / 'new.py').write_text('new source')
    cub = tmp_path / 'third_party' / 'cub'
    cub.mkdir(parents=True)
    (cub / 'header.h').write_text('header')
    (cub / '.git').write_text('gitdir: elsewhere')
    monkeypatch.setattr(metadata, 'git', lambda *args: 'changed.py\0new.py\0deleted.py\0third_party/cub\0')
    files = metadata.source_files(tmp_path)
    assert files == [Path('changed.py'), Path('new.py'), Path('third_party/cub/header.h')]


def test_build_uses_fresh_copy_and_cleans_up_on_failure(tmp_path, target, monkeypatch):
    root = tmp_path / 'repo'
    (root / 'kaolin').mkdir(parents=True)
    (root / 'kaolin' / '__init__.py').write_text('original')
    monkeypatch.setattr(build, 'ROOT', root)
    monkeypatch.setattr(build, 'WHEELS', tmp_path / 'wheels')
    monkeypatch.setattr(build, 'prerequisites', lambda target: [])
    monkeypatch.setenv('KAOLIN_BUILD_BACKEND', 'cpu')
    stages = []

    def popen(command, **kwargs):
        stage = kwargs['cwd']
        stages.append(stage)
        assert stage != root
        assert (stage / 'kaolin' / '_build_info.json').exists()
        (stage / 'kaolin' / '__init__.py').write_text('generated')
        assert kwargs['env']['FORCE_CUDA'] == '1'
        assert kwargs['env']['KAOLIN_BUILD_BACKEND'] == 'cuda'
        raise OSError('compiler failed to start')

    monkeypatch.setattr(subprocess, 'Popen', popen)
    files = [Path('kaolin/__init__.py')]
    info = {'target': target, 'build_id': '123456', 'version': '0.19.0',
            'source': {'digest': metadata.content_digest(root, files)}}
    with pytest.raises(OSError, match='compiler failed'):
        build.build_wheel(files, info)
    assert (root / 'kaolin' / '__init__.py').read_text() == 'original'
    assert not stages[0].exists()
    assert os.environ['KAOLIN_BUILD_BACKEND'] == 'cpu'


def test_build_rejects_source_changed_after_fingerprint(tmp_path, target, monkeypatch):
    root = tmp_path / 'repo'
    (root / 'kaolin').mkdir(parents=True)
    (root / 'kaolin' / '__init__.py').write_text('fingerprinted')
    monkeypatch.setattr(build, 'ROOT', root)
    monkeypatch.setattr(build, 'WHEELS', tmp_path / 'wheels')
    monkeypatch.setattr(build, 'prerequisites', lambda target: [])
    monkeypatch.setattr(subprocess, 'Popen', lambda *args, **kwargs: pytest.fail('build started'))
    files = [Path('kaolin/__init__.py')]
    info = {'target': target, 'build_id': '123456', 'version': '0.19.0',
            'source': {'digest': metadata.content_digest(root, files)}}
    (root / 'kaolin' / '__init__.py').write_text('edited before the copy')
    with pytest.raises(RuntimeError, match='Source files changed'):
        build.build_wheel(files, info)
    assert not list((tmp_path / 'wheels').rglob('*.whl'))


@pytest.mark.parametrize('backend,visible,expected', [
    ('auto', False, 'cuda'), ('auto', True, 'cuda'),
    ('cpu', True, 'cpu'), ('cuda', False, 'cuda'),
])
def test_backend_does_not_depend_on_visible_gpu(monkeypatch, backend, visible, expected):
    torch = SimpleNamespace(
        __version__='2.8.0+cu128', version=SimpleNamespace(cuda='12.8'),
        cuda=SimpleNamespace(is_available=lambda: visible),
        compiled_with_cxx11_abi=lambda: True,
    )
    monkeypatch.setitem(sys.modules, 'torch', torch)
    monkeypatch.setattr(sys, 'platform', 'linux')
    target = build.environment(backend, '8.6')
    assert target['backend'] == expected
    assert target['architectures'] == (['8.6'] if expected == 'cuda' else [])


def test_torchvision_failure_has_install_guidance(monkeypatch):
    monkeypatch.setitem(sys.modules, 'torchvision', None)
    with pytest.raises(RuntimeError, match='torchvision matching your PyTorch'):
        build.check_torchvision()


def test_prerequisites_keep_setuptools_importable(target):
    """The checks must not break the setuptools import of a CUDA build (fresh interpreter)."""
    pytest.importorskip('torch')
    code = ('import kaolin_build\n'
            f'assert isinstance(kaolin_build.prerequisites({target!r}), list)')
    result = subprocess.run([sys.executable, '-c', code], cwd=ROOT, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_cached_install_does_not_require_build_tools(tmp_path, target, monkeypatch):
    wheel, info = make_wheel(tmp_path, target)
    monkeypatch.setattr(build, 'WHEELS', tmp_path)
    monkeypatch.setattr(build, 'environment', lambda *args: target)
    monkeypatch.setattr(build, 'check_torchvision', lambda: None)
    monkeypatch.setattr(build, 'build_inputs', lambda target: ([], info))
    monkeypatch.setattr(build, 'prerequisites', lambda *args: pytest.fail('build tools checked'))
    installed = []
    monkeypatch.setattr(build, 'install_wheel', lambda wheel, target: installed.append(wheel))
    assert build.main(['install']) == 0
    assert installed == [wheel]


@pytest.mark.parametrize('backend,visible,force_cuda,expected_cuda,local', [
    (None, False, None, False, False),
    (None, False, '0', False, False),
    (None, False, '1', True, False),
    (None, True, '0', True, False),
    ('auto', False, '1', True, False),
    ('cpu', True, '1', False, True),
    ('cuda', False, '0', True, True),
])
def test_setup_preserves_ci_defaults_and_honors_local_backend(
        tmp_path, monkeypatch, backend, visible, force_cuda, expected_cuda, local):
    import setuptools
    import torch
    from torch.utils import cpp_extension

    # Docker excludes .git. Ordinary setup.py builds must still work there
    # and retain version.txt so Jenkins can predict the wheel filename.
    for relative in ('setup.py', 'version.txt', 'tools/build_metadata.py',
                     'tools/requirements.txt', 'tools/viz_requirements.txt'):
        destination = tmp_path / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / relative, destination)
    (tmp_path / 'kaolin').mkdir()
    version = (tmp_path / 'version.txt').read_text().strip()
    if local:
        version += '.dev1+local'
        (tmp_path / 'kaolin' / '_build_info.json').write_text(
            json.dumps({'version': version}))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv('KAOLIN_SKIP_DASH_BUILD', '1')
    monkeypatch.setenv('TORCH_CUDA_ARCH_LIST', '')
    monkeypatch.delenv('TORCH_CUDA_ARCH_LIST')
    monkeypatch.delenv('CUB_HOME', raising=False)
    for key, value in (('KAOLIN_BUILD_BACKEND', backend), ('FORCE_CUDA', force_cuda)):
        if value is None:
            monkeypatch.delenv(key, raising=False)
        else:
            monkeypatch.setenv(key, value)
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: visible)
    monkeypatch.setattr(cpp_extension, 'CUDA_HOME', '/test/cuda')
    monkeypatch.setattr(subprocess, 'check_output', lambda *a, **k: 'release 12.8')
    monkeypatch.setattr(metadata, 'git', lambda *a: pytest.fail('Git required by setup.py'))

    # Exercise setup.py itself while avoiding native compilation on this host.
    def extension(**kwargs):
        return SimpleNamespace(libraries=[], **kwargs)

    monkeypatch.setattr(cpp_extension, 'CppExtension', extension)
    monkeypatch.setattr(cpp_extension, 'CUDAExtension', extension)
    captured = {}
    monkeypatch.setattr(setuptools, 'setup', lambda **kwargs: captured.update(kwargs))
    runpy.run_path(str(tmp_path / 'setup.py'), run_name='__main__')
    extension = captured['ext_modules'][0]
    assert (('WITH_CUDA', None) in extension.define_macros) == expected_cuda
    assert ('nvcc' in extension.extra_compile_args) == expected_cuda
    assert captured['version'] == version
    assert version in (tmp_path / 'kaolin' / 'version.py').read_text()
    if expected_cuda and not visible:
        assert '8.6' in os.environ['TORCH_CUDA_ARCH_LIST']


def test_directory_scan_and_list_skip_unsupported_wheels(tmp_path, target, monkeypatch, capsys):
    external = tmp_path / '00_external' / f'kaolin-0.18.0-{next(sys_tags())}.whl'
    external.parent.mkdir(parents=True)
    with zipfile.ZipFile(external, 'w') as archive:
        archive.writestr('kaolin/__init__.py', '')
    corrupt = tmp_path / '01_corrupt' / f'kaolin-0.18.0-{next(sys_tags())}.whl'
    corrupt.parent.mkdir(parents=True)
    corrupt.write_bytes(b'not a zip')
    valid, _ = make_wheel(tmp_path / '02_valid', target)

    assert build.find_wheel(tmp_path, target) == valid
    output = capsys.readouterr().out
    assert 'Skipping' in output and external.name in output
    with pytest.raises(ValueError, match='no local build metadata'):
        build.find_wheel(external, target)

    monkeypatch.setattr(build, 'WHEELS', tmp_path)
    monkeypatch.setattr(build, 'environment', lambda *args: target)
    assert build.main(['list']) == 0
    listed = capsys.readouterr().out
    assert 'no local build metadata' in listed
    assert f'{valid}\n  compatible' in listed


def test_interrupted_publication_preserves_cached_wheel_and_report(tmp_path, target, monkeypatch):
    root = tmp_path / 'repo'
    (root / 'kaolin').mkdir(parents=True)
    (root / 'kaolin' / '__init__.py').write_text('original')
    wheels_dir = tmp_path / 'wheels'
    existing, info = make_wheel(wheels_dir / '123456', target)
    original_bytes = existing.read_bytes()
    original_report = {'wheel': existing.name, 'sha256': metadata.file_digest(existing)}
    report_path = existing.parent / 'build.json'
    report_path.write_text(json.dumps(original_report))

    files = [Path('kaolin/__init__.py')]
    info['source']['digest'] = metadata.content_digest(root, files)
    monkeypatch.setattr(build, 'ROOT', root)
    monkeypatch.setattr(build, 'WHEELS', wheels_dir)
    monkeypatch.setattr(build, 'prerequisites', lambda target: [])

    class FakeProcess:
        def __init__(self, stage):
            dist = stage / 'dist'
            dist.mkdir(parents=True)
            (dist / existing.name).write_bytes(b'new wheel bytes')
            self.stdout = []

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def wait(self):
            return 0

    monkeypatch.setattr(subprocess, 'Popen', lambda cmd, **kw: FakeProcess(kw['cwd']))
    monkeypatch.setattr(build, 'file_digest', lambda path: (_ for _ in ()).throw(RuntimeError('interrupted')))

    with pytest.raises(RuntimeError, match='interrupted'):
        build.build_wheel(files, info)
    assert existing.read_bytes() == original_bytes
    assert json.loads(report_path.read_text()) == original_report
    assert not list(existing.parent.glob('*.tmp'))


def test_build_metadata_import_ignores_shadowing_tools_package(tmp_path):
    shadow = tmp_path / 'shadow'
    (shadow / 'tools').mkdir(parents=True)
    (shadow / 'tools' / '__init__.py').write_text('SHADOWED = True\n')
    env = dict(os.environ, PYTHONPATH=str(shadow))
    code = (
        'import sys, tools, kaolin_build\n'
        'assert getattr(tools, "SHADOWED", False)\n'
        'assert kaolin_build.TORCH_MIN_VER\n'
        'sys.modules.pop("_kaolin_build_metadata", None)\n'
        'import importlib.util\n'
        f'spec = importlib.util.spec_from_file_location("_setup_mod", {str(ROOT / "setup.py")!r})\n'
        'src = open(spec.origin).read()\n'
        'ns = {"__file__": spec.origin}\n'
        'exec(compile(src.split("IGNORE_TORCH_VER =")[0], spec.origin, "exec"), ns)\n'
        'assert ns["TORCH_MIN_VER"] == kaolin_build.TORCH_MIN_VER\n'
    )
    result = subprocess.run([sys.executable, '-c', code], cwd=ROOT, env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
