# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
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

import logging
import os
import shutil

import numpy as np
import pytest
import torch
from pxr import Gf, Sdf, Tf, Usd, UsdGeom, UsdRender, UsdUtils, UsdVol

import kaolin
from kaolin.io import usd
from kaolin.physics.simplicits import PhysicsPoints
from kaolin.render.camera import Camera
from kaolin.utils.testing import contained_torch_equal

__test_dir = os.path.dirname(os.path.realpath(__file__))
__samples_path = os.path.join(__test_dir, os.pardir, os.pardir, os.pardir, os.pardir, 'samples')


def io_data_path(fname):
    """ Return path relative to tests/samples/io"""
    return os.path.join(__samples_path, 'io', fname)


@pytest.fixture
def out_dir(tmp_path):
    return str(tmp_path)


def make_pinhole_camera(seed=0, width=640, height=480):
    """A single pinhole camera with a principal point that is not centered and non square pixels."""
    # A local generator: the global random state of the other tests is left untouched
    g = torch.Generator().manual_seed(seed)
    return Camera.from_args(
        eye=torch.rand(3, generator=g) * 4. - 2. + torch.tensor([0., 0., 5.]), at=torch.rand(3, generator=g),
        up=torch.tensor([0., 1., 0.]),
        focal_x=500. + 10. * seed, focal_y=510. + 20. * seed, x0=4.5 + seed, y0=-3.75 - seed,
        width=width, height=height, near=0.1, far=50.)


def make_ortho_camera(seed=0):
    g = torch.Generator().manual_seed(seed)
    return Camera.from_args(
        eye=torch.rand(3, generator=g) + torch.tensor([3., 2., 1.]), at=torch.zeros(3), up=torch.tensor([0., 1., 0.]),
        fov_distance=1.5, width=320, height=200, near=0.5, far=20.)


def _with_pose_of(camera, other):
    return Camera(extrinsics=other.extrinsics, intrinsics=camera.intrinsics)


def make_pinhole_trajectory(num_cameras=4, same_intrinsics=True):
    """The cameras of a moving pinhole camera, as a list of single cameras."""
    if not same_intrinsics:
        return [make_pinhole_camera(seed=i) for i in range(num_cameras)]
    return [_with_pose_of(make_pinhole_camera(seed=0), make_pinhole_camera(seed=i)) for i in range(num_cameras)]


def to_list(cameras):
    """A camera or a (nested) list of cameras, as a list of single cameras."""
    if isinstance(cameras, Camera):
        return [cameras[i] for i in range(len(cameras))]
    return [camera for entry in cameras for camera in to_list(entry)]


def camera_dicts(cameras):
    """The parameters of each camera, as dictionaries of tensors."""
    def _to_tensors(value):
        if isinstance(value, dict):
            return {k: _to_tensors(v) for k, v in value.items()}
        if isinstance(value, (list, float)):
            return torch.tensor(value, dtype=torch.float64)
        return value
    return [_to_tensors(camera.as_dict()) for camera in to_list(cameras)]


def assert_cameras_equal(cameras, expected, **kwargs):
    """Compares a single camera or a list of single cameras, as returned by the importers, with the
    expected camera(s)."""
    kwargs.setdefault('rtol', 1e-5)
    kwargs.setdefault('atol', 1e-5)
    # Imported cameras are never batched
    for camera in [cameras] if isinstance(cameras, Camera) else cameras:
        assert isinstance(camera, Camera) and len(camera) == 1
    assert len(to_list(cameras)) == len(to_list(expected))
    assert contained_torch_equal(camera_dicts(cameras), camera_dicts(expected), approximate=True,
                                 print_error_context='', **kwargs)


def usd_matrix(prim, time=Usd.TimeCode.Default()):
    """Local to world matrix of a prim, in the column vector convention."""
    return torch.tensor(np.array(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(time))).T


class TestCameraExportImport:
    @pytest.mark.parametrize('make_camera', [make_pinhole_camera, make_ortho_camera])
    @pytest.mark.parametrize('with_stage', [True, False])
    @pytest.mark.parametrize('extension', ['usda', 'usdc'])
    def test_single_roundtrip(self, out_dir, make_camera, with_stage, extension):
        camera = make_camera()
        out_path = os.path.join(out_dir, f'camera_roundtrip.{extension}')
        scene_path = '/World/Cameras/my_camera'
        usd.export_cameras(out_path, scene_paths=scene_path, cameras=camera)
        assert os.path.exists(out_path)
        path_or_stage = Usd.Stage.Open(out_path) if with_stage else out_path

        assert usd.get_camera_scene_paths(path_or_stage) == [scene_path]
        assert usd.get_camera_time_samples(path_or_stage, scene_path) == []

        imported = usd.import_cameras(path_or_stage)
        assert len(imported) == 1
        assert_cameras_equal(imported[0], camera)
        assert imported[0].lens_type == camera.lens_type
        assert_cameras_equal(usd.import_cameras(path_or_stage), camera)
        assert_cameras_equal(usd.import_cameras(path_or_stage, scene_paths=[scene_path]), camera)

    def test_pinhole_saved_values(self, out_dir):
        """The file has the standard USD camera attributes and the same lens distortion attributes as 3DGRUT."""
        camera = Camera.from_args(
            view_matrix=torch.tensor([[0., 0., -1., 0.5],
                                      [0., 1., 0., -2.],
                                      [1., 0., 0., -4.],
                                      [0., 0., 0., 1.]]),
            focal_x=500., focal_y=510., x0=4.5, y0=3.75, width=640, height=480, near=0.1, far=50.)
        out_path = os.path.join(out_dir, 'camera_values.usda')
        usd.export_cameras(out_path, cameras=camera)

        stage = Usd.Stage.Open(out_path)
        prim = stage.GetPrimAtPath('/World/Cameras/camera_0')
        assert prim.GetTypeName() == 'Camera'
        assert list(prim.GetMetadata('apiSchemas').GetAddedOrExplicitItems()) == \
            ['OmniLensDistortionOpenCvPinholeAPI']

        def _get(name):
            return prim.GetAttribute(name).Get()

        # Principal point is from the top left corner, with y pointing down
        assert _get('omni:lensdistortion:model') == 'opencvPinhole'
        assert _get('omni:lensdistortion:opencvPinhole:imageSize') == Gf.Vec2i(640, 480)
        assert _get('omni:lensdistortion:opencvPinhole:fx') == pytest.approx(500.)
        assert _get('omni:lensdistortion:opencvPinhole:fy') == pytest.approx(510.)
        assert _get('omni:lensdistortion:opencvPinhole:cx') == pytest.approx(324.5)
        assert _get('omni:lensdistortion:opencvPinhole:cy') == pytest.approx(236.25)
        for name in ['k1', 'k2', 'k3', 'k4', 'k5', 'k6', 'p1', 'p2', 's1', 's2', 's3', 's4']:
            assert _get(f'omni:lensdistortion:opencvPinhole:{name}') == 0.

        assert _get('projection') == 'perspective'
        assert _get('clippingRange') == Gf.Vec2f(0.1, 50.)
        assert _get('horizontalAperture') == pytest.approx(20.955)
        assert _get('focalLength') == pytest.approx(500. * 20.955 / 640.)
        assert _get('verticalAperture') == pytest.approx(500. * 20.955 / 640. * 480. / 510.)
        assert _get('horizontalApertureOffset') == pytest.approx(-4.5 * 20.955 / 640.)
        assert _get('verticalApertureOffset') == pytest.approx(-3.75 * 500. * 20.955 / 640. / 510.)

        # Camera pose: USD cameras look down -Z with Y up, like kaolin cameras
        expected_pose = torch.tensor([[0., 0., 1., 4.],
                                      [0., 1., 0., 2.],
                                      [-1., 0., 0., 0.5],
                                      [0., 0., 0., 1.]], dtype=torch.float64)
        assert torch.allclose(usd_matrix(prim), expected_pose, atol=1e-6)
        assert not stage.HasAuthoredTimeCodeRange()

    def test_pinhole_usd_projection_matches(self, out_dir):
        """Points project to the same pixels with the kaolin camera and with the standard USD camera."""
        camera = make_pinhole_camera()
        out_path = os.path.join(out_dir, 'camera_projection.usda')
        usd.export_cameras(out_path, cameras=camera)
        stage = Usd.Stage.Open(out_path)
        gf_camera = UsdGeom.Camera(stage.GetPrimAtPath('/World/Cameras/camera_0')).GetCamera()
        view_projection = np.array(gf_camera.frustum.ComputeViewMatrix() *
                                   gf_camera.frustum.ComputeProjectionMatrix())

        points = torch.tensor([[0.3, -0.2, 0.1], [-0.5, 0.4, 0.7], [0.7, 0.5, -0.3]])
        ndc = camera.transform(points).reshape(-1, 3)
        for point, expected in zip(points, ndc):
            clip = np.array([*point.tolist(), 1.]) @ view_projection
            assert clip[:2] / clip[3] == pytest.approx(expected[:2].tolist(), abs=1e-4)
        # ... which are the pixels of the OpenCV camera model stored in the lens distortion attributes
        cam_points = camera.extrinsics.transform(points).reshape(-1, 3)
        u = camera.focal_x * cam_points[:, 0] / -cam_points[:, 2] + camera.width / 2. + camera.x0
        v = -camera.focal_y * cam_points[:, 1] / -cam_points[:, 2] + camera.height / 2. - camera.y0
        assert torch.allclose((ndc[:, 0] + 1.) / 2. * camera.width, u, atol=1e-2)
        assert torch.allclose((1. - ndc[:, 1]) / 2. * camera.height, v, atol=1e-2)

    def test_ortho_saved_values(self, out_dir):
        camera = make_ortho_camera()
        out_path = os.path.join(out_dir, 'camera_ortho_values.usda')
        usd.export_cameras(out_path, cameras=camera)
        stage = Usd.Stage.Open(out_path)
        prim = stage.GetPrimAtPath('/World/Cameras/camera_0')
        assert prim.GetAttribute('projection').Get() == 'orthographic'
        assert prim.GetAttribute('kaolin:imageSize').Get() == Gf.Vec2i(320, 200)
        assert prim.GetAttribute('clippingRange').Get() == Gf.Vec2f(0.5, 20.)
        # The view is 2 * fov_distance high; orthographic apertures are in tenths of a scene unit
        assert prim.GetAttribute('verticalAperture').Get() == pytest.approx(30.)
        assert prim.GetAttribute('horizontalAperture').Get() == pytest.approx(48.)
        assert not prim.HasAttribute('omni:lensdistortion:model')

        # Points project to the same normalized coordinates with the USD camera
        gf_camera = UsdGeom.Camera(prim).GetCamera()
        view_projection = np.array(gf_camera.frustum.ComputeViewMatrix() *
                                   gf_camera.frustum.ComputeProjectionMatrix())
        points = torch.tensor([[0.3, -0.2, 0.1], [-0.5, 0.4, 0.7]])
        for point, expected in zip(points, camera.transform(points).reshape(-1, 3)):
            clip = np.array([*point.tolist(), 1.]) @ view_projection
            assert clip[:2] / clip[3] == pytest.approx(expected[:2].tolist(), abs=1e-4)

    @pytest.mark.parametrize('with_stage', [True, False])
    def test_moving_camera_roundtrip(self, out_dir, with_stage):
        """A list of cameras written to a prim is a camera moving over time, with static intrinsics as in 3DGRUT."""
        camera = make_pinhole_trajectory(num_cameras=4)
        out_path = os.path.join(out_dir, 'camera_moving.usda')
        scene_path = '/World/Cameras/moving'
        usd.export_cameras(out_path, scene_paths=scene_path, cameras=camera)
        stage = Usd.Stage.Open(out_path)
        path_or_stage = stage if with_stage else out_path

        assert usd.get_camera_time_samples(path_or_stage, scene_path) == [0., 1., 2., 3.]
        assert_cameras_equal(usd.import_cameras(path_or_stage), camera)
        for i in range(4):
            assert_cameras_equal(usd.import_cameras(path_or_stage, times=float(i)), camera[i])
            assert_cameras_equal(usd.import_cameras(path_or_stage, [scene_path], times=[i])[0], camera[i])

        # Saved values
        prim = stage.GetPrimAtPath(scene_path)
        assert stage.GetStartTimeCode() == 0.
        assert stage.GetEndTimeCode() == 3.
        assert prim.GetAttribute('xformOp:transform').GetTimeSamples() == [0., 1., 2., 3.]
        for name in ['focalLength', 'verticalAperture', 'omni:lensdistortion:opencvPinhole:fx',
                     'omni:lensdistortion:opencvPinhole:cy']:
            assert prim.GetAttribute(name).GetNumTimeSamples() == 0
        assert prim.GetAttribute('omni:lensdistortion:opencvPinhole:fx').Get() == pytest.approx(500.)
        for i in range(4):
            assert torch.allclose(usd_matrix(prim, i), camera[i].inv_view_matrix()[0].double(), atol=1e-5)

    def test_moving_orthographic_camera(self, out_dir):
        """A moving orthographic camera, with the image size and the extent of the view written once."""
        camera = [make_ortho_camera(seed=i) for i in range(3)]
        out_path = os.path.join(out_dir, 'camera_ortho_moving.usda')
        usd.export_cameras(out_path, cameras=camera)
        stage = Usd.Stage.Open(out_path)
        prim = stage.GetPrimAtPath('/World/Cameras/camera_0')
        assert prim.GetAttribute('xformOp:transform').GetTimeSamples() == [0., 1., 2.]
        for name in ['projection', 'verticalAperture', 'kaolin:imageSize', 'clippingRange']:
            assert prim.GetAttribute(name).GetNumTimeSamples() == 0, name
        assert prim.GetAttribute('projection').Get() == 'orthographic'
        assert_cameras_equal(usd.import_cameras(out_path), camera)
        assert_cameras_equal(usd.import_cameras(out_path, times=1.)[0], camera[1])

    def test_moving_camera_varying_intrinsics(self, out_dir):
        camera = make_pinhole_trajectory(num_cameras=3, same_intrinsics=False)
        out_path = os.path.join(out_dir, 'camera_moving_intrinsics.usda')
        times = [10., 12.5, 20.]
        usd.export_cameras(out_path, scene_paths='/World/Cameras/camera_0', cameras=camera, times=times)
        stage = Usd.Stage.Open(out_path)
        scene_path = '/World/Cameras/camera_0'
        prim = stage.GetPrimAtPath(scene_path)
        assert prim.GetAttribute('omni:lensdistortion:opencvPinhole:fx').GetTimeSamples() == times
        assert prim.GetAttribute('focalLength').GetTimeSamples() == times
        # ... but the image size is shared by all the cameras of a prim
        assert prim.GetAttribute('omni:lensdistortion:opencvPinhole:imageSize').GetNumTimeSamples() == 0
        assert stage.GetStartTimeCode() == 10.
        assert stage.GetEndTimeCode() == 20.

        assert usd.get_camera_time_samples(out_path, scene_path) == times
        assert_cameras_equal(usd.import_cameras(out_path), camera)
        assert_cameras_equal(usd.import_cameras(out_path, times=12.5), camera[1])

    @pytest.mark.parametrize('times_type', [tuple, np.array, torch.tensor])
    def test_moving_camera_times_types(self, out_dir, times_type):
        camera = make_pinhole_trajectory(num_cameras=3)
        out_path = os.path.join(out_dir, 'camera_moving_times.usda')
        usd.export_cameras(out_path, cameras=camera, times=times_type([2., 4., 6.]))
        assert usd.get_camera_time_samples(out_path, '/World/Cameras/camera_0') == [2., 4., 6.]
        assert_cameras_equal(usd.import_cameras(out_path), camera)

    @pytest.mark.parametrize('time', [3, 3., np.float32(3.), np.int64(3), torch.tensor(3.), Usd.TimeCode(3.)],
                             ids=['int', 'float', 'np.float32', 'np.int64', 'tensor', 'TimeCode'])
    def test_time_types(self, out_dir, time):
        camera = make_pinhole_camera()
        scene_path = '/World/Cameras/camera_0'
        stage = usd.create_stage(os.path.join(out_dir, 'camera_time_types.usda'))
        usd.add_camera(stage, scene_path, camera, time=time)
        assert usd.get_camera_time_samples(stage, scene_path) == [3.]
        for times in [time, [time], (time,)]:
            assert_cameras_equal(usd.import_cameras(stage, [scene_path], times=times)[0], camera)
        assert_cameras_equal(usd.import_cameras(stage, times=time), camera)

        # The default time
        usd.add_camera(stage, '/World/Cameras/camera_1', camera, time=Usd.TimeCode.Default())
        assert usd.get_camera_time_samples(stage, '/World/Cameras/camera_1') == []
        assert_cameras_equal(usd.import_cameras(stage, ['/World/Cameras/camera_1'])[0], camera)

    def test_usdz(self, out_dir):
        """Cameras are read from usdz packages, the usual format of 3DGRUT checkpoints."""
        camera = make_pinhole_trajectory(num_cameras=3)
        usdc_path = os.path.join(out_dir, 'camera_packaged.usdc')
        usdz_path = os.path.join(out_dir, 'camera_packaged.usdz')
        usd.export_cameras(usdc_path, cameras=camera)
        assert UsdUtils.CreateNewUsdzPackage(Sdf.AssetPath(usdc_path), usdz_path)

        assert usd.get_camera_scene_paths(usdz_path) == ['/World/Cameras/camera_0']
        assert_cameras_equal(usd.import_cameras(usdz_path), camera)
        assert_cameras_equal(kaolin.io.import_cameras(usdz_path), camera)

    def test_multiple_cameras(self, out_dir):
        """Cameras with different image sizes and lens types in a file: the cameras with the same intrinsics
        are written to the same prim, and the cameras are read back in the same order."""
        trajectory = make_pinhole_trajectory(num_cameras=3)
        cameras = [make_pinhole_camera(seed=1), trajectory[0], make_pinhole_camera(seed=2, width=320, height=200),
                   make_ortho_camera(), trajectory[1], trajectory[2]]
        out_path = os.path.join(out_dir, 'cameras.usda')
        usd.export_cameras(out_path, cameras=cameras)
        default_paths = [f'/World/Cameras/camera_{i}' for i in range(4)]
        assert usd.get_camera_scene_paths(out_path) == default_paths
        # Each camera is written at the time that is its index in the list
        assert [usd.get_camera_time_samples(out_path, scene_path) for scene_path in default_paths] == \
            [[0.], [1., 4., 5.], [2.], [3.]]
        stage = Usd.Stage.Open(out_path)
        assert (stage.GetStartTimeCode(), stage.GetEndTimeCode()) == (0., 5.)

        assert_cameras_equal(usd.import_cameras(out_path), cameras)

        imported = usd.import_cameras(out_path, return_list=False)
        assert list(imported.keys()) == default_paths
        assert_cameras_equal(imported['/World/Cameras/camera_1'], trajectory)
        assert_cameras_equal(imported['/World/Cameras/camera_3'], cameras[3])

        # With scene paths, the cameras are in the order of the scene paths
        imported = usd.import_cameras(out_path, scene_paths=default_paths[2:0:-1])
        assert_cameras_equal(imported, [cameras[2]] + trajectory)

        # A batched camera is written as the list of its cameras
        batch_path = os.path.join(out_dir, 'cameras_batch.usda')
        usd.export_cameras(batch_path, cameras=[cameras[0], Camera.cat(trajectory)])
        assert_cameras_equal(usd.import_cameras(batch_path), [cameras[0]] + trajectory)

        # The prim of each camera can be specified
        prim_paths = ['/World/Cameras/a', '/World/Cameras/b', '/World/Other/c']
        scene_paths = [prim_paths[0]] + [prim_paths[1]] * 3 + [prim_paths[2]]
        cameras = [make_pinhole_camera(seed=1)] + trajectory + [make_pinhole_camera(seed=2)]
        out_path = os.path.join(out_dir, 'named_cameras.usda')
        usd.export_cameras(out_path, scene_paths=scene_paths, cameras=cameras)
        assert usd.get_camera_scene_paths(out_path, scene_path='/World/Cameras') == prim_paths[:2]
        assert usd.get_camera_scene_paths(out_path, scene_path='/World/Cameras/') == prim_paths[:2]
        assert usd.get_camera_scene_paths(out_path, scene_path='/') == prim_paths
        assert usd.get_camera_scene_paths(out_path, scene_path='/World/Missing') == []
        assert_cameras_equal(usd.import_cameras(out_path), cameras)
        assert_cameras_equal(usd.import_cameras(out_path, scene_paths=prim_paths[:2]), cameras[:4])

        # The same camera at several times
        imported = usd.import_cameras(out_path, [prim_paths[1], prim_paths[0], prim_paths[1]], times=[2, None, 1])
        assert_cameras_equal(imported, [trajectory[1], cameras[0], trajectory[0]])
        with pytest.raises(ValueError, match='unique'):
            usd.import_cameras(out_path, [prim_paths[1], prim_paths[1]], times=[2, 0], return_list=False)

    def test_add_camera_existing_prim(self, out_dir):
        """A camera is not written over an existing prim, which must be removed first."""
        cameras = [make_pinhole_camera(seed=1), make_pinhole_camera(seed=2)]
        scene_path = '/World/Cameras/camera_0'
        stage = usd.create_stage(os.path.join(out_dir, 'camera_existing_prim.usda'))
        prim = usd.add_camera(stage, scene_path, cameras[0], time=1)
        assert prim.GetPath() == scene_path
        with pytest.raises(ValueError, match='already exists'):
            usd.add_camera(stage, scene_path, cameras[1], time=2)
        with pytest.raises(ValueError, match='already exists'):
            usd.add_camera(stage, '/World', cameras[1])
        assert usd.get_camera_time_samples(stage, scene_path) == [1.]
        assert_cameras_equal(usd.import_cameras(stage), cameras[0])

        stage.RemovePrim(scene_path)
        usd.add_camera(stage, scene_path, cameras[1], time=2)
        assert usd.get_camera_time_samples(stage, scene_path) == [2.]
        assert_cameras_equal(usd.import_cameras(stage), cameras[1])

    def test_add_camera_keeps_playback_range(self, out_dir):
        """Only the camera is added to a stage: its playback range is left as it is."""
        stage = usd.create_stage(os.path.join(out_dir, 'camera_playback_range.usda'))
        stage.SetEndTimeCode(120.)
        usd.add_camera(stage, '/World/Cameras/camera_0', make_pinhole_trajectory(num_cameras=3))
        usd.add_camera(stage, '/World/Cameras/camera_1', make_pinhole_camera(), time=200.)
        assert not stage.GetRootLayer().HasStartTimeCode()
        assert stage.GetEndTimeCode() == 120.

    def test_export_after_delete(self, out_dir):
        """A file that is deleted and exported again is read back, even if a stage of the deleted file is open."""
        cameras = [make_pinhole_camera(seed=1), make_pinhole_camera(seed=2)]
        out_path = os.path.join(out_dir, 'camera_exported_again.usda')
        usd.export_cameras(out_path, cameras=cameras[0])
        stage = Usd.Stage.Open(out_path)
        os.remove(out_path)
        usd.export_cameras(out_path, cameras=cameras[1])
        assert_cameras_equal(usd.import_cameras(out_path), cameras[1])
        assert_cameras_equal(usd.import_cameras(stage), cameras[1])

    def test_add_animated_camera_to_sublayer(self, tmp_path):
        scene_file = str(tmp_path / 'scene.usda')
        stage = usd.create_stage(scene_file)
        camera_layer = Sdf.Layer.CreateNew(str(tmp_path / 'cameras.usda'))
        stage.GetRootLayer().subLayerPaths.append('cameras.usda')
        stage.SetStartTimeCode(1.)
        stage.SetEndTimeCode(6.)
        stage.SetEditTarget(camera_layer)

        scene_path = '/World/Cameras/moving'
        camera = make_pinhole_trajectory(num_cameras=2)
        usd.add_camera(stage, scene_path, camera, time=[4., 8.])
        assert camera_layer.GetPrimAtPath(scene_path)
        assert not stage.GetRootLayer().GetPrimAtPath(scene_path)
        stage.Save()
        del stage, camera_layer

        stage = Usd.Stage.Open(scene_file)
        assert (stage.GetStartTimeCode(), stage.GetEndTimeCode()) == (1., 6.)
        assert usd.get_camera_time_samples(stage, scene_path) == [4., 8.]
        assert_cameras_equal(usd.import_cameras(stage, scene_paths=[scene_path]), camera)

    @pytest.mark.parametrize('resets_stack', [False, True])
    def test_import_other_transform_ops(self, out_dir, resets_stack):
        """Cameras from other tools are posed with other transform operations, which can be animated,
        and can ignore the transform of their parent."""
        stage = usd.create_stage(os.path.join(out_dir, f'camera_transform_ops_{int(resets_stack)}.usda'))
        UsdGeom.Xform.Define(stage, '/World').AddTranslateOp().Set(Gf.Vec3d(0., 0., 10.))
        usd_camera = UsdGeom.Camera.Define(stage, '/World/camera')
        translate = usd_camera.AddTranslateOp()
        for time in (0., 1.):
            translate.Set(Gf.Vec3d(1. + time, 2., 3.), time)
        usd_camera.AddRotateYOp().Set(90.)
        usd_camera.SetResetXformStack(resets_stack)
        cameras = usd.import_cameras(stage, width=600, height=400)
        z = 3. if resets_stack else 13.
        positions = torch.cat([camera.cam_pos().squeeze(-1) for camera in cameras])
        assert torch.equal(positions, torch.tensor([[1., 2., z], [2., 2., z]]))

    def test_parent_transform(self, out_dir):
        """The pose of the camera is its local to world transform, cameras are not scaled."""
        camera = make_pinhole_camera()
        out_path = os.path.join(out_dir, 'camera_parent.usda')
        stage = usd.create_stage(out_path)
        parent = UsdGeom.Xform.Define(stage, '/World/Rig')
        parent.AddTranslateOp().Set(Gf.Vec3d(1., 2., 3.))
        parent.AddRotateYOp().Set(90.)
        parent.AddScaleOp().Set(Gf.Vec3d(2., 2., 2.))

        # The camera is written so that its world pose is the pose of the kaolin camera
        prim = usd.add_camera(stage, '/World/Rig/camera', camera)
        assert_cameras_equal(usd.import_cameras(stage), camera)

        # Moving the parent moves the camera
        prim.GetAttribute('xformOp:transform').Set(Gf.Matrix4d(1.))
        imported = usd.import_cameras(stage)[0]
        expected_view_matrix = torch.tensor([[0., 0., -1., 3.],
                                             [0., 1., 0., -2.],
                                             [1., 0., 0., -1.],
                                             [0., 0., 0., 1.]])
        assert torch.allclose(imported.view_matrix()[0], expected_view_matrix, atol=1e-6)

        # Animated parent
        parent.GetPrim().GetAttribute('xformOp:translate').Set(Gf.Vec3d(1., 2., 5.), 7.)
        assert usd.get_camera_time_samples(stage, '/World/Rig/camera') == [7.]
        expected_view_matrix[0, 3] = 5.
        assert torch.allclose(usd.import_cameras(stage)[0].view_matrix()[0], expected_view_matrix, atol=1e-6)

    @pytest.mark.parametrize('parent_scale', [(1., 3., 0.5), (-1., 1., 1.), (-2., -3., -0.5)])
    def test_sheared_transform(self, out_dir, parent_scale):
        """Cameras are rigid: the scale, shear and mirroring of their transform are removed as USD does."""
        out_path = os.path.join(out_dir, 'camera_sheared.usda')
        stage = usd.create_stage(out_path)
        parent = UsdGeom.Xform.Define(stage, '/World/Rig')
        parent.AddScaleOp().Set(Gf.Vec3d(*parent_scale))
        prim = usd.add_camera(stage, '/World/Rig/camera', make_pinhole_camera())
        # A camera that is rotated in a non uniformly scaled parent is sheared
        local = Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d(1., 2., 3.), 40.))
        local.SetTranslateOnly(Gf.Vec3d(1., -2., 0.5))
        prim.GetAttribute('xformOp:transform').Set(local)
        world = usd_matrix(prim)
        linear = world[:3, :3]
        is_rigid = torch.allclose(linear @ linear.T, torch.eye(3, dtype=torch.float64), atol=1e-6) and \
            torch.linalg.det(linear) > 0
        assert not is_rigid

        camera = usd.import_cameras(stage)[0]
        view_matrix = camera.view_matrix()[0].double()
        rotation = view_matrix[:3, :3]
        assert torch.allclose(rotation @ rotation.T, torch.eye(3, dtype=torch.float64), atol=1e-6)
        assert torch.linalg.det(rotation).item() == pytest.approx(1., abs=1e-6)
        assert torch.allclose(camera.cam_pos().squeeze().double(), world[:3, 3], atol=1e-6)
        # This is the frustum that USD computes for the camera
        frustum = UsdGeom.Camera(prim).GetCamera().frustum
        assert torch.allclose(view_matrix, torch.tensor(np.array(frustum.ComputeViewMatrix())).T, atol=1e-6)

        parent.GetPrim().GetAttribute('xformOp:scale').Set(Gf.Vec3d(1., 0., 1.))
        with pytest.raises(ValueError, match='degenerate'):
            usd.import_cameras(stage)

    def test_unsupported_orthographic_cameras(self, out_dir, caplog):
        """Orthographic cameras that are off-center or have non square pixels cannot be represented."""
        camera = make_ortho_camera()
        out_path = os.path.join(out_dir, 'camera_ortho_unsupported.usda')
        scene_paths = [f'/World/Cameras/camera_{i}' for i in range(3)]
        usd.export_cameras(out_path, scene_paths=scene_paths, cameras=[camera, camera, camera])
        stage = Usd.Stage.Open(out_path)
        stage.GetPrimAtPath(scene_paths[1]).GetAttribute('verticalApertureOffset').Set(2.)
        stage.GetPrimAtPath(scene_paths[2]).GetAttribute('horizontalAperture').Set(60.)

        with caplog.at_level(logging.WARNING):
            imported = usd.import_cameras(stage, return_list=False)
        assert list(imported.keys()) == [scene_paths[0]]
        assert_cameras_equal(imported[scene_paths[0]], camera)
        for scene_path in scene_paths[1:]:
            assert f'Unsupported orthographic camera {scene_path}' in caplog.text
            with pytest.raises(ValueError, match=f'Unsupported orthographic camera {scene_path}'):
                usd.import_cameras(stage, scene_paths=[scene_path])

        # The 60 x 30 aperture has square pixels in an image with the same aspect ratio
        wide = usd.import_cameras(stage, scene_paths=[scene_paths[2]], width=400, height=200)[0]
        assert (wide.width, wide.height) == (400, 200)
        assert wide.fov_distance.item() == pytest.approx(1.5)

    def test_file_name_without_directory(self, out_dir, monkeypatch):
        """Files can be written to the current directory."""
        monkeypatch.chdir(out_dir)
        camera = make_pinhole_camera()
        usd.export_cameras('camera_cwd.usda', cameras=camera)
        assert os.path.exists(os.path.join(out_dir, 'camera_cwd.usda'))
        assert_cameras_equal(usd.import_cameras('camera_cwd.usda'), camera)
        usd.export_cameras('camera_cwd.usdc', cameras=camera)
        assert os.path.exists(os.path.join(out_dir, 'camera_cwd.usdc'))
        assert_cameras_equal(kaolin.io.import_cameras('camera_cwd.usdc'), camera)

    def test_standard_usd_camera(self, out_dir, caplog):
        """Cameras from other tools only have the standard attributes, which do not define the image size."""
        out_path = os.path.join(out_dir, 'camera_standard.usda')
        stage = usd.create_stage(out_path)
        usd_camera = UsdGeom.Camera.Define(stage, '/World/camera')
        usd_camera.GetFocalLengthAttr().Set(18.)
        usd_camera.GetHorizontalApertureAttr().Set(36.)
        usd_camera.GetVerticalApertureAttr().Set(24.)
        usd_camera.GetHorizontalApertureOffsetAttr().Set(3.6)
        usd_camera.GetVerticalApertureOffsetAttr().Set(-1.2)
        usd_camera.GetClippingRangeAttr().Set(Gf.Vec2f(0.5, 200.))
        usd_camera.AddTranslateOp().Set(Gf.Vec3d(1., 2., 3.))

        with pytest.raises(ValueError, match='image size'):
            usd.import_cameras(stage)
        with pytest.raises(ValueError, match='together'):
            usd.import_cameras(stage, width=600)

        with caplog.at_level(logging.WARNING):
            camera = usd.import_cameras(stage, width=600, height=400)[0]
        expected = Camera.from_args(
            view_matrix=torch.tensor([[1., 0., 0., -1.], [0., 1., 0., -2.], [0., 0., 1., -3.], [0., 0., 0., 1.]]),
            focal_x=300., focal_y=300., x0=-60., y0=20., width=600, height=400, near=0.5, far=200.)
        assert_cameras_equal(camera, expected)
        assert 'aspect ratio' not in caplog.text

        # The aperture is mapped to the whole image, with a warning if it does not have its aspect ratio
        with caplog.at_level(logging.WARNING):
            camera = usd.import_cameras(stage, width=600, height=300)[0]
        assert (camera.focal_x.item(), camera.focal_y.item()) == pytest.approx((300., 225.))
        assert 'camera /World/camera (36 x 24) does not have the aspect ratio of its 600 x 300 image' in caplog.text

        # The image size can also be the resolution of a render product of the camera
        product = UsdRender.Product.Define(stage, '/Render/product')
        product.GetCameraRel().SetTargets(['/World/camera'])
        product.GetResolutionAttr().Set(Gf.Vec2i(600, 400))
        assert_cameras_equal(usd.import_cameras(stage), expected)

        # Intrinsics are scaled to the requested image size
        camera = usd.import_cameras(stage, width=300, height=100)[0]
        expected = Camera.from_args(
            view_matrix=expected.view_matrix()[0], focal_x=150., focal_y=75., x0=-30., y0=5.,
            width=300, height=100, near=0.5, far=200.)
        assert_cameras_equal(camera, expected)

        # The cameras of Omniverse that have no lens distortion are marked as "pinhole" cameras
        for name in ['cameraProjectionType', 'omni:lensdistortion:model']:
            usd_camera.GetPrim().CreateAttribute(name, Sdf.ValueTypeNames.Token).Set('pinhole')
            assert_cameras_equal(usd.import_cameras(stage, ['/World/camera'], width=300, height=100)[0], expected)

    def test_import_scaled(self, out_dir):
        camera = make_pinhole_camera()
        out_path = os.path.join(out_dir, 'camera_scaled.usda')
        usd.export_cameras(out_path, cameras=camera)
        imported = usd.import_cameras(out_path, width=320, height=240)[0]
        assert (imported.width, imported.height) == (320, 240)
        assert imported.focal_x.item() == pytest.approx(camera.focal_x.item() / 2.)
        assert imported.focal_y.item() == pytest.approx(camera.focal_y.item() / 2.)
        assert imported.x0.item() == pytest.approx(camera.x0.item() / 2.)
        assert imported.y0.item() == pytest.approx(camera.y0.item() / 2.)
        assert torch.allclose(imported.view_matrix(), camera.view_matrix(), atol=1e-5)

        # The same if the image size is not stored on the camera, but is the resolution of its render product
        stage = Usd.Stage.Open(out_path)
        stage.GetPrimAtPath('/World/Cameras/camera_0').RemoveProperty('omni:lensdistortion:opencvPinhole:imageSize')
        product = UsdRender.Product.Define(stage, '/Render/product')
        product.GetCameraRel().SetTargets(['/World/Cameras/camera_0'])
        product.GetResolutionAttr().Set(Gf.Vec2i(640, 480))
        assert_cameras_equal(usd.import_cameras(stage, width=320, height=240), imported)

    def test_errors(self, out_dir):
        camera = make_pinhole_camera()
        trajectory = make_pinhole_trajectory(num_cameras=2)
        out_path = os.path.join(out_dir, 'camera_errors.usda')
        with pytest.raises(ValueError):
            usd.export_cameras(out_path)
        with pytest.raises(TypeError):
            usd.export_cameras(out_path, cameras=camera.as_dict())
        with pytest.raises(TypeError):
            usd.export_cameras(out_path, cameras=[camera, camera.as_dict()])
        with pytest.raises(ValueError, match='same length'):
            usd.export_cameras(out_path, scene_paths=['/World/a'], cameras=[camera, camera])
        with pytest.raises(ValueError, match='same length'):
            usd.export_cameras(out_path, cameras=trajectory, times=[0., 1., 2.])
        with pytest.raises(ValueError, match='distinct'):
            usd.export_cameras(out_path, scene_paths='/World/a', cameras=trajectory, times=[1., 1.])
        # The cameras of a prim have the same image size
        with pytest.raises(ValueError, match='same prim'):
            usd.export_cameras(out_path, scene_paths='/World/a',
                               cameras=[camera, make_pinhole_camera(width=320, height=200)])
        assert not os.path.exists(out_path)

        stage = usd.create_stage(out_path)
        with pytest.raises(TypeError):
            usd.add_camera(stage, '/World/camera', camera.as_dict())
        with pytest.raises(ValueError, match='must match'):
            usd.add_camera(stage, '/World/camera', trajectory, time=[0., 1., 2.])
        with pytest.raises(ValueError, match='distinct'):
            usd.add_camera(stage, '/World/camera', trajectory, time=[1., 1.])
        with pytest.raises(ValueError, match='one time per camera'):
            usd.add_camera(stage, '/World/camera', trajectory, time=1.)
        with pytest.raises(ValueError, match='At least one'):
            usd.add_camera(stage, '/World/camera', [])
        assert usd.import_cameras(stage) == []

        usd.add_camera(stage, '/World/camera', camera)
        with pytest.raises(ValueError, match='not a Camera'):
            usd.import_cameras(stage, scene_paths=['/World'])
        with pytest.raises(ValueError, match='not a Camera'):
            usd.get_camera_time_samples(stage, '/World')
        with pytest.raises(ValueError, match='not a Camera'):
            usd.import_cameras(stage, scene_paths=['/World/missing'])
        with pytest.raises(ValueError, match='not a Camera'):
            usd.get_camera_time_samples(stage, '/World/missing')
        with pytest.raises(ValueError, match='Length of times'):
            usd.import_cameras(stage, times=[0., 1.])

    @pytest.mark.parametrize('scene_paths,up_axis', [
        (['/World'], 'Y'), (['/'], 'Y'), (['World/camera'], 'Y'), (['/World/my camera'], 'Y'),
        (['/World/camera.attribute'], 'Y'), (['/World/a/b', '/World/a'], 'Y'), (['/World/camera'], 'X')])
    def test_invalid_export_creates_no_file(self, out_dir, scene_paths, up_axis):
        camera = make_pinhole_camera()
        out_path = os.path.join(out_dir, 'camera_failed_export.usda')
        with pytest.raises((ValueError, Tf.ErrorException)):
            usd.export_cameras(out_path, scene_paths=scene_paths, cameras=[camera] * len(scene_paths),
                               up_axis=up_axis)
        assert not os.path.exists(out_path)

    def test_export_path_and_time(self, tmp_path):
        """The file can be given as a pathlib path, and the time of a single camera as a number."""
        camera = make_pinhole_camera()
        path = tmp_path / 'camera_pathlib.usda'
        usd.export_cameras(path, cameras=camera, times=3.)
        assert usd.get_camera_time_samples(str(path), '/World/Cameras/camera_0') == [3.]
        assert_cameras_equal(usd.import_cameras(str(path)), camera)
        with pytest.raises(FileExistsError):
            usd.export_cameras(path, cameras=camera)
        with pytest.raises(ValueError, match='same length'):
            usd.export_cameras(tmp_path / 'other.usda', cameras=[camera, camera], times=3.)
        assert not (tmp_path / 'other.usda').exists()

    def test_export_usdz(self, out_dir):
        """Cameras cannot be written to a usdz package."""
        camera = make_pinhole_camera()
        out_path = os.path.join(out_dir, 'camera.usdz')
        with pytest.raises(ValueError, match='usdz'):
            usd.export_cameras(out_path, cameras=camera)
        assert os.listdir(out_dir) == []

    def test_export_preserves_existing_scene(self, tmp_path):
        path = tmp_path / 'existing.usda'
        camera = make_pinhole_camera()
        stage = usd.create_stage(str(path))
        stage.DefinePrim('/World/Chair', 'Xform')
        stage.Save()
        saved_scene = path.read_bytes()
        stage.DefinePrim('/World/Unsaved', 'Xform')

        with pytest.raises(FileExistsError, match='add_camera'):
            usd.export_cameras(str(path), cameras=camera)
        assert path.read_bytes() == saved_scene
        assert stage.GetPrimAtPath('/World/Unsaved')

    @pytest.mark.parametrize('attribute,model', [('omni:lensdistortion:model', 'opencvFisheye'),
                                                 ('omni:lensdistortion:model', 'ftheta'),
                                                 ('cameraProjectionType', 'fisheyeOpenCV')])
    def test_unsupported_cameras(self, out_dir, attribute, model, caplog):
        """Fisheye cameras, e.g. exported by 3DGRUT, cannot be represented: they are skipped unless requested."""
        cameras = [make_pinhole_camera(seed=1), make_pinhole_camera(seed=2), make_pinhole_camera(seed=3)]
        out_path = os.path.join(out_dir, 'camera_unsupported.usda')
        usd.export_cameras(out_path, cameras=cameras)
        stage = Usd.Stage.Open(out_path)
        scene_paths = [f'/World/Cameras/camera_{i}' for i in range(3)]
        fisheye = stage.GetPrimAtPath(scene_paths[1])
        fisheye.RemoveProperty('omni:lensdistortion:model')
        fisheye.CreateAttribute(attribute, Sdf.ValueTypeNames.Token).Set(model)

        # All the camera prims are listed, the supported ones are imported
        assert usd.get_camera_scene_paths(stage) == scene_paths
        with caplog.at_level(logging.WARNING):
            imported = usd.import_cameras(stage, return_list=False)
        assert list(imported.keys()) == [scene_paths[0], scene_paths[2]]
        assert_cameras_equal(imported[scene_paths[0]], cameras[0])
        assert_cameras_equal(imported[scene_paths[2]], cameras[2])
        assert f'Unsupported lens model "{model}" for camera {scene_paths[1]}' in caplog.text
        assert 'Skipping this camera' in caplog.text
        assert len(usd.import_cameras(stage)) == 2
        assert_cameras_equal(usd.import_cameras(stage), [cameras[0], cameras[2]])

        # ... but requesting an unsupported camera is an error
        with pytest.raises(ValueError, match=f'Unsupported lens model "{model}"'):
            usd.import_cameras(stage, scene_paths=scene_paths)
        with pytest.raises(ValueError, match=f'Unsupported lens model "{model}"'):
            usd.import_cameras(stage, scene_paths=[scene_paths[1]])

    def test_colmap_cameras_with_gaussians(self, out_dir):
        """The COLMAP cameras of a scene are saved alongside its gaussians, segments and physics materials."""
        g = torch.Generator().manual_seed(0)
        num_gaussians = 8
        gaussians = {
            'positions': torch.rand(num_gaussians, 3, generator=g),
            'orientations': torch.nn.functional.normalize(torch.rand(num_gaussians, 4, generator=g), dim=-1),
            'scales': torch.rand(num_gaussians, 3, generator=g) * 0.1 + 0.05,
            'opacities': torch.rand(num_gaussians, generator=g),
            'sh_coeff': torch.randn(num_gaussians, 4, 3, generator=g) * 0.1
        }
        physics_points = PhysicsPoints(
            pts=torch.rand(4, 3, generator=g), yms=torch.rand(4, generator=g) * 1e5,
            prs=torch.rand(4, generator=g) * 0.4, rhos=torch.rand(4, generator=g) * 1000.,
            appx_vol=torch.tensor(0.5))
        colmap_cameras, image_names = kaolin.io.camera.import_colmap_cameras(io_data_path('colmap_cameras'),
                                                                             return_names=True)
        assert image_names == ['frame_a.png', 'frame_b.png', 'frame_c.png']
        # frame_a and frame_b are images of the same physical camera, frame_c of a camera with another image size
        cameras = {'/World/Cameras/camera_0': colmap_cameras[:2], '/World/Cameras/camera_1': colmap_cameras[2]}

        out_path = os.path.join(out_dir, 'scene.usdc')
        stage = usd.create_stage(out_path)
        gaussians_path = '/World/Gaussians/gaussian_0'
        usd.add_gaussiancloud(stage, gaussians_path, **gaussians)
        usd.add_subset(stage, gaussians_path, 'segment_0', torch.tensor([0, 1, 2]))
        usd.add_subset(stage, gaussians_path, 'segment_1', torch.tensor([3, 5]))
        usd.add_physics_material(stage, gaussians_path, physics_points=physics_points)
        for scene_path, camera in cameras.items():
            usd.add_camera(stage, scene_path, camera)
        stage.Save()
        del stage

        imported = usd.import_cameras(out_path, return_list=False)
        assert list(imported.keys()) == list(cameras.keys())
        for scene_path, camera in imported.items():
            assert_cameras_equal(camera, cameras[scene_path])
        assert usd.get_camera_time_samples(out_path, '/World/Cameras/camera_0') == [0., 1.]
        assert usd.get_camera_time_samples(out_path, '/World/Cameras/camera_1') == []

        # The rest of the scene is unaffected
        cloud = usd.import_gaussiancloud(out_path)
        assert torch.allclose(cloud.positions, gaussians['positions'])
        subsets = usd.import_subsets(out_path, gaussians_path)
        assert torch.equal(subsets[f'{gaussians_path}/segment_1']['indices'], torch.tensor([3, 5]))
        assert torch.allclose(usd.get_physics_material(out_path, gaussians_path).yms, physics_points.yms)

        # Only the gaussians are particle fields, as traversed by the 3DGRUT importer
        stage = Usd.Stage.Open(out_path)
        assert [str(p.GetPath()) for p in stage.Traverse() if p.IsA(UsdVol.ParticleField)] == [gaussians_path]


class TestGrutCameras:
    """Cameras of checkpoints exported by 3DGRUT (threedgrut.export.usd.exporter.USDExporter) for a COLMAP dataset
    of 5 images taken by 2 cameras, from which everything but the cameras was removed.

    3DGRUT writes one prim per physical camera, with one time sample per image at the index of the image
    in the dataset. ``grut_cameras.usda`` was exported by the current version of 3DGRUT, and
    ``grut_cameras_legacy.usda`` by an earlier version, that used other attributes for the intrinsics.
    """
    near, far = 0.001, 10000000.
    front_intrinsics = {'classname': 'pinhole', 'width': 640, 'height': 480, 'focal_x': 500., 'focal_y': 510.,
                        'x0': 4.5, 'y0': 3.75, 'near': near, 'far': far}
    left_intrinsics = {'classname': 'pinhole', 'width': 320, 'height': 200, 'focal_x': 250., 'focal_y': 250.,
                       'x0': 0., 'y0': 0., 'near': near, 'far': far}
    # Expected Camera.as_dict() of each image, by camera and time, written by hand from the dataset:
    # the principal points are (324.5, 236.25) and (160, 100) pixels from the top left corner of the images,
    # and e.g. image 4 is taken from (0, -5, 0.25) looking up (+y), with the top of the image towards -z.
    expected_dicts = {
        '/World/Cameras/camera_front': {
            0.: {'intrinsics': front_intrinsics,
                 'extrinsics': {'view_matrix': [[1., 0., 0., 0.],
                                                [0., -1., 0., 0.],
                                                [0., 0., -1., -4.],
                                                [0., 0., 0., 1.]]}},
            2.: {'intrinsics': front_intrinsics,
                 'extrinsics': {'view_matrix': [[-1., 0., 0., 0.5],
                                                [0., -1., 0., 0.],
                                                [0., 0., 1., -4.],
                                                [0., 0., 0., 1.]]}},
            4.: {'intrinsics': front_intrinsics,
                 'extrinsics': {'view_matrix': [[1., 0., 0., 0.],
                                                [0., 0., 1., -0.25],
                                                [0., -1., 0., -5.],
                                                [0., 0., 0., 1.]]}},
        },
        '/World/Cameras/camera_left': {
            1.: {'intrinsics': left_intrinsics,
                 'extrinsics': {'view_matrix': [[0., 0., -1., 0.],
                                                [0., -1., 0., 1.],
                                                [-1., 0., 0., -4.],
                                                [0., 0., 0., 1.]]}},
            3.: {'intrinsics': left_intrinsics,
                 'extrinsics': {'view_matrix': [[0., 0., -1., 1.],
                                                [-1., 0., 0., -3.],
                                                [0., 1., 0., -2.],
                                                [0., 0., 0., 1.]]}},
        },
    }
    # Camera to world poses of the 5 images in the dataset, in the 3DGRUT convention (right, down, front)
    grut_poses = torch.tensor([
        [[1., 0., 0., 0.], [0., 1., 0., 0.], [0., 0., 1., -4.], [0., 0., 0., 1.]],
        [[0., 0., 1., -4.], [0., 1., 0., 1.], [-1., 0., 0., 0.], [0., 0., 0., 1.]],
        [[-1., 0., 0., 0.5], [0., 1., 0., 0.], [0., 0., -1., 4.], [0., 0., 0., 1.]],
        [[0., 1., 0., -3.], [0., 0., -1., 2.], [-1., 0., 0., 1.], [0., 0., 0., 1.]],
        [[1., 0., 0., 0.], [0., 0., 1., -5.], [0., -1., 0., 0.25], [0., 0., 0., 1.]],
    ])

    @pytest.mark.parametrize('fname', ['grut_cameras.usda', 'grut_cameras_legacy.usda'])
    def test_import(self, fname, caplog):
        path = io_data_path(fname)
        assert usd.get_camera_scene_paths(path) == list(self.expected_dicts.keys())

        with caplog.at_level(logging.WARNING):
            cameras = usd.import_cameras(path, return_list=False)
        assert list(cameras.keys()) == list(self.expected_dicts.keys())
        for scene_path, expected in self.expected_dicts.items():
            # Each camera prim has one camera per image, in the order of the time samples
            times = usd.get_camera_time_samples(path, scene_path)
            assert times == list(expected.keys())
            camera = cameras[scene_path]
            assert len(camera) == len(times)
            for i, time in enumerate(times):
                assert contained_torch_equal(camera[i].as_dict(), expected[time], print_error_context='')
                # ... which is also the camera at this time
                at_time = usd.import_cameras(path, [scene_path], times=time)[0]
                assert contained_torch_equal(at_time.as_dict(), expected[time], print_error_context='')
        # camera_left has lens distortion
        assert caplog.text.count('Ignoring the lens distortion of camera /World/Cameras/camera_left') == 3
        assert 'camera_front' not in caplog.text

        # The cameras see the world like the cameras of the dataset
        view_matrices = torch.cat([camera.view_matrix() for prim_cameras in cameras.values()
                                   for camera in prim_cameras])
        expected_view_matrices = torch.diag(torch.tensor([1., -1., -1., 1.])) @ torch.linalg.inv(self.grut_poses)
        assert torch.equal(view_matrices, expected_view_matrices[[0, 2, 4, 1, 3]])
        assert torch.equal(cameras['/World/Cameras/camera_front'][2].cam_pos().squeeze(),
                           torch.tensor([0., -5., 0.25]))

        # All the cameras of the file are read in the order of the images of the dataset
        all_cameras = usd.import_cameras(path)
        assert [(camera.width, camera.height) for camera in all_cameras] == \
            [(640, 480), (320, 200), (640, 480), (320, 200), (640, 480)]
        assert torch.equal(torch.cat([camera.view_matrix() for camera in all_cameras]), expected_view_matrices)
        left = usd.import_cameras(path, scene_paths=['/World/Cameras/camera_left'])
        assert_cameras_equal(left, cameras['/World/Cameras/camera_left'])

    def test_add_camera_to_existing_file(self, out_dir):
        """A camera can be added to an existing file, here a 3DGRUT checkpoint, without changing its cameras."""
        out_path = os.path.join(out_dir, 'grut_add_camera.usda')
        shutil.copyfile(io_data_path('grut_cameras.usda'), out_path)
        camera = make_pinhole_trajectory(num_cameras=2)
        stage = Usd.Stage.Open(out_path)
        usd.add_camera(stage, '/World/Cameras/camera_new', camera, time=[5., 6.])
        stage.Save()
        del stage

        cameras = usd.import_cameras(out_path, return_list=False)
        assert list(cameras.keys()) == list(self.expected_dicts.keys()) + ['/World/Cameras/camera_new']
        assert usd.get_camera_time_samples(out_path, '/World/Cameras/camera_new') == [5., 6.]
        assert_cameras_equal(cameras['/World/Cameras/camera_new'], camera)
        for scene_path, expected in self.expected_dicts.items():
            for i, expected_dict in enumerate(expected.values()):
                assert contained_torch_equal(cameras[scene_path][i].as_dict(), expected_dict, print_error_context='')

    def test_export_matches(self, out_dir):
        """Cameras written by kaolin have the same attributes as the cameras written by 3DGRUT."""
        path = io_data_path('grut_cameras.usda')
        out_path = os.path.join(out_dir, 'grut_roundtrip.usda')
        # The cameras of the 5 images, in the order of the images: the images of each of the 2 physical
        # cameras are written to one prim, at the times that are their indices, like 3DGRUT does
        usd.export_cameras(out_path, cameras=usd.import_cameras(path))
        scene_paths = {'/World/Cameras/camera_0': '/World/Cameras/camera_front',
                       '/World/Cameras/camera_1': '/World/Cameras/camera_left'}
        assert usd.get_camera_scene_paths(out_path) == list(scene_paths.keys())

        grut_stage = Usd.Stage.Open(path)
        stage = Usd.Stage.Open(out_path)
        assert stage.GetStartTimeCode() == grut_stage.GetStartTimeCode() == 0.
        assert stage.GetEndTimeCode() == grut_stage.GetEndTimeCode() == 4.
        assert UsdGeom.GetStageUpAxis(stage) == UsdGeom.GetStageUpAxis(grut_stage)
        distortion = ['k1', 'k2', 'k3', 'k4', 'k5', 'k6', 'p1', 'p2', 's1', 's2', 's3', 's4']
        for scene_path, grut_scene_path in scene_paths.items():
            prim = stage.GetPrimAtPath(scene_path)
            grut_prim = grut_stage.GetPrimAtPath(grut_scene_path)
            assert prim.GetTypeName() == grut_prim.GetTypeName() == 'Camera'
            # The lens distortion schemas are not registered with the USD runtime: read the raw metadata
            assert list(prim.GetMetadata('apiSchemas').GetAddedOrExplicitItems()) == \
                list(grut_prim.GetMetadata('apiSchemas').GetAddedOrExplicitItems()) == \
                ['OmniLensDistortionOpenCvPinholeAPI']
            grut_names = {attr.GetName() for attr in grut_prim.GetAuthoredAttributes()}
            names = {attr.GetName() for attr in prim.GetAuthoredAttributes()}
            assert grut_names - names == {'visibility'}
            assert names - grut_names == {'projection'}
            for name in grut_names - {'visibility'}:
                attr, grut_attr = prim.GetAttribute(name), grut_prim.GetAttribute(name)
                assert attr.GetTypeName() == grut_attr.GetTypeName(), name
                assert attr.IsCustom() == grut_attr.IsCustom(), name
                assert attr.GetTimeSamples() == grut_attr.GetTimeSamples(), name
                if name.split(':')[-1] in distortion:
                    assert attr.Get() == 0.  # the distortion is not preserved
                    continue
                for time in [Usd.TimeCode.Default()] + attr.GetTimeSamples():
                    value, grut_value = attr.Get(time), grut_attr.Get(time)
                    if isinstance(value, (float, Gf.Matrix4d, Gf.Vec2f)):
                        assert np.allclose(np.array(value), np.array(grut_value), rtol=1e-6, atol=1e-6), name
                    else:
                        assert value == grut_value, name
