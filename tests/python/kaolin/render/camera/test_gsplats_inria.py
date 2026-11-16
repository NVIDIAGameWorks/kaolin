# Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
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


import os
import sys
import subprocess
import types
import pytest
import math
import random
import torch
import shutil
import numpy as np
from git import Repo
from kaolin.render.camera import Camera, \
    kaolin_camera_to_gsplat_inria, gsplat_inria_camera_to_kaolin

# dealing with nvcr
if torch.version.cuda == '12.5':
    pytest.skip("gsplats is not installable with CUDA 12.5", allow_module_level=True)

LOCAL_GSPLATS_DIR = os.path.join(os.path.dirname(os.path.realpath(__file__)), 'inria_gsplats')


@pytest.fixture(scope="module")
def gs_cam_cls():
    gsplats_src_dir = os.environ.get('KAOLIN_TEST_GSPLATS_DIR')
    use_src_dir = bool(gsplats_src_dir) and os.path.isdir(gsplats_src_dir)
    if use_src_dir:
        shutil.copytree(gsplats_src_dir, LOCAL_GSPLATS_DIR, dirs_exist_ok=True)
    else:
        repo = Repo.clone_from(
            url='https://github.com/graphdeco-inria/gaussian-splatting',
            multi_options=['--recursive'],
            to_path=LOCAL_GSPLATS_DIR
        )
        # Checks out previous commit (before cv2 dependency)
        repo.git.checkout("472689c")

    sys.path.append(LOCAL_GSPLATS_DIR)

    # This is to avoid having to build diff-gaussian-rasterization and simple-knn
    # Stub out the unbuilt CUDA submodules so the inria scene/cameras import
    # chain (which transitively imports simple_knn._C and, in other paths,
    # diff_gaussian_rasterization) does not raise ImportError. Track only the
    # names we actually injected so teardown does not clobber a real install.
    _stub_specs = ('simple_knn', 'simple_knn._C', 'diff_gaussian_rasterization')
    _injected_modules = []
    for _name in _stub_specs:
        if _name not in sys.modules:
            sys.modules[_name] = types.ModuleType(_name)
            _injected_modules.append(_name)
    if 'simple_knn' in _injected_modules:
        sys.modules['simple_knn']._C = sys.modules['simple_knn._C']
    if 'simple_knn._C' in _injected_modules:
        sys.modules['simple_knn._C'].distCUDA2 = lambda *a, **kw: None
    if 'diff_gaussian_rasterization' in _injected_modules:
        sys.modules['diff_gaussian_rasterization'].GaussianRasterizationSettings = None
        sys.modules['diff_gaussian_rasterization'].GaussianRasterizer = None


    # Uncomment in case need to install everything
    #subprocess.check_call([
    #    sys.executable, "-m", "pip", "install", "--no-build-isolation",
    #    os.path.join(LOCAL_GSPLATS_DIR, "submodules", "diff-gaussian-rasterization")
    #])
    #subprocess.check_call([
    #    sys.executable, "-m", "pip", "install", "--no-build-isolation",
    #    os.path.join(LOCAL_GSPLATS_DIR, "submodules", "simple-knn")
    #])
    from scene.cameras import Camera as GSCamera

    yield GSCamera
    sys.path.remove(LOCAL_GSPLATS_DIR)
    for _name in _injected_modules:
        sys.modules.pop(_name, None)
    # Drop modules cached against the stubs so they do not leak into other tests.
    for _name in [m for m in list(sys.modules)
                  if m == 'scene' or m.startswith('scene.')
                  or m == 'arguments' or m.startswith('arguments.')
                  or m.startswith('utils.')]:
        sys.modules.pop(_name, None)
    if not use_src_dir:
        shutil.rmtree(LOCAL_GSPLATS_DIR)

class TestGsplats:
    def test_cycle(self, gs_cam_cls):
        kal_cam = Camera.from_args(
            eye=torch.rand((3,)),
            at=torch.rand((3,)),
            up=torch.nn.functional.normalize(torch.rand((3,)), dim=0),
            fov=random.random() * math.pi,
            width=512, height=512,
        )
        gs_cam = kaolin_camera_to_gsplat_inria(kal_cam, gs_cam_cls)
        out_cam = gsplat_inria_camera_to_kaolin(gs_cam)
        assert torch.allclose(out_cam, kal_cam)

    def test_kaolin_to_gsplats_regression(self, gs_cam_cls):
        kal_cam = Camera.from_args(
            eye=torch.tensor([1., 2., 3.]),
            at=torch.tensor([0.3, 0.1, 0.2]),
            up=torch.tensor([0., 1., 0.]),
            fov=math.pi / 4,
            width=512, height=512,
        )
        gs_cam = kaolin_camera_to_gsplat_inria(kal_cam, gs_cam_cls)
        expected_R = np.array([[0.9701425, 0.13336042, -0.20257968],
                               [0., -0.83525735, -0.5498591],
                               [-0.24253562, 0.53344166, -0.8103187]])
        expected_T = np.array([-0.24253559, -0.06317067, 3.733254])
        expected_fovx = torch.tensor([0.7854])
        expected_fovy = torch.tensor([0.7854])
        assert np.allclose(expected_R, gs_cam.R)
        assert np.allclose(expected_T, gs_cam.T)
        assert torch.allclose(expected_fovx, gs_cam.FoVx)
        assert torch.allclose(expected_fovy, gs_cam.FoVy)
