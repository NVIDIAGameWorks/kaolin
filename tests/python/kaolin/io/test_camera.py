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

import json
import logging
import os
import shutil
import struct

import pytest
import torch

import kaolin
from kaolin.io import camera as camera_io
from kaolin.io import usd
from kaolin.render.camera import Camera
from kaolin.utils.testing import contained_torch_equal

__test_dir = os.path.dirname(os.path.realpath(__file__))
__samples_path = os.path.join(__test_dir, os.pardir, os.pardir, os.pardir, 'samples')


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


def make_pinhole_cameras(num_cameras=4):
    """A list of single pinhole cameras, with different intrinsics."""
    return [make_pinhole_camera(seed=i) for i in range(num_cameras)]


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


def assert_cameras_equal(cameras, expected, ignore_clipping=False):
    """Compares a single camera or a list of single cameras, as returned by the importers, with the
    expected camera(s)."""
    # Imported cameras are never batched
    for camera in [cameras] if isinstance(cameras, Camera) else cameras:
        assert isinstance(camera, Camera) and len(camera) == 1
    dicts, expected_dicts = camera_dicts(cameras), camera_dicts(expected)
    assert len(dicts) == len(expected_dicts)
    if ignore_clipping:
        for d in dicts + expected_dicts:
            del d['intrinsics']['near'], d['intrinsics']['far']
    assert contained_torch_equal(dicts, expected_dicts, approximate=True, print_error_context='',
                                 rtol=1e-5, atol=1e-5)


class TestJsonCameras:
    @pytest.mark.parametrize('make_camera', [make_pinhole_camera, make_ortho_camera])
    def test_single_roundtrip(self, out_dir, make_camera):
        camera = make_camera()
        path = os.path.join(out_dir, 'camera.json')
        camera_io.export_json_cameras(path, camera)
        imported = camera_io.import_json_cameras(path)
        assert len(imported) == 1
        assert_cameras_equal(imported, camera)

        # The file is the list of the dictionary of the camera
        with open(path) as f:
            content = json.load(f)
        assert content == [camera.as_dict()]
        assert_cameras_equal(Camera.from_dict(content[0]), camera)

    def test_saved_values(self, out_dir):
        camera = Camera.from_args(
            view_matrix=torch.tensor([[0., 0., -1., 0.5],
                                      [0., 1., 0., -2.],
                                      [1., 0., 0., -4.],
                                      [0., 0., 0., 1.]]),
            focal_x=500., focal_y=510., x0=4.5, y0=3.75, width=640, height=480, near=0.5, far=50.)
        path = os.path.join(out_dir, 'camera.json')
        camera_io.export_json_cameras(path, camera)
        with open(path) as f:
            content = json.load(f)
        expected = {
            'intrinsics': {'width': 640, 'height': 480, 'focal_x': 500., 'focal_y': 510., 'x0': 4.5, 'y0': 3.75,
                           'near': 0.5, 'far': 50., 'classname': 'pinhole'},
            'extrinsics': {'view_matrix': [[0., 0., -1., 0.5],
                                           [0., 1., 0., -2.],
                                           [1., 0., 0., -4.],
                                           [0., 0., 0., 1.]]}
        }
        assert contained_torch_equal(content, [expected], print_error_context='')
        assert contained_torch_equal(camera_io.import_json_cameras(path)[0].as_dict(), expected,
                                     print_error_context='')

    def test_list_roundtrip(self, out_dir):
        """Cameras with different image sizes and lens types."""
        cameras = make_pinhole_cameras(num_cameras=3) + [make_pinhole_camera(width=320, height=200),
                                                         make_ortho_camera()]
        path = os.path.join(out_dir, 'cameras.json')
        camera_io.export_json_cameras(path, cameras)
        imported = camera_io.import_json_cameras(path)
        assert len(imported) == 5
        assert_cameras_equal(imported, cameras)

        # The file is the list of the dictionaries of the cameras
        with open(path) as f:
            content = json.load(f)
        assert content == [camera.as_dict() for camera in cameras]

    def test_batched_camera(self, out_dir):
        """A batched camera is written as the list of its cameras."""
        cameras = make_pinhole_cameras(num_cameras=3)
        path = os.path.join(out_dir, 'cameras.json')
        camera_io.export_json_cameras(path, [cameras[0], Camera.cat(cameras[1:])])
        assert_cameras_equal(camera_io.import_json_cameras(path), cameras)
        ortho_path = os.path.join(out_dir, 'ortho_cameras.json')
        ortho_cameras = [make_ortho_camera(seed=i) for i in range(3)]
        camera_io.export_json_cameras(ortho_path, Camera.cat(ortho_cameras))
        assert_cameras_equal(camera_io.import_json_cameras(ortho_path), ortho_cameras)

    def test_errors(self, out_dir):
        path = os.path.join(out_dir, 'camera.json')
        camera_io.export_json_cameras(path, make_pinhole_camera())
        with pytest.raises(FileExistsError):
            camera_io.export_json_cameras(path, make_pinhole_camera(seed=1))
        assert_cameras_equal(camera_io.import_json_cameras(path), make_pinhole_camera())
        with pytest.raises(TypeError):
            camera_io.export_json_cameras(os.path.join(out_dir, 'other.json'), make_pinhole_camera().as_dict())
        assert not os.path.exists(os.path.join(out_dir, 'other.json'))

        with open(path, 'w') as f:
            json.dump('camera', f)
        with pytest.raises(ValueError):
            camera_io.import_json_cameras(path)
        with open(path, 'w') as f:
            json.dump({'intrinsics': {}}, f)
        with pytest.raises(ValueError):
            camera_io.import_json_cameras(path)

        # A file without cameras, and a file with the dictionary of a single camera
        with open(path, 'w') as f:
            json.dump([], f)
        assert camera_io.import_json_cameras(path) == []
        with open(path, 'w') as f:
            json.dump(make_pinhole_camera().as_dict(), f)
        assert_cameras_equal(camera_io.import_json_cameras(path), make_pinhole_camera())


class TestColmapCameras:
    def expected_sample_cameras(self):
        """Cameras of tests/samples/io/colmap_cameras, written by hand."""
        pinhole = dict(width=640, height=480, focal_x=500., focal_y=510., x0=4.5, y0=3.75)
        simple_radial = dict(width=320, height=200, focal_x=250., focal_y=250., x0=0., y0=0.)
        return {
            # qvec (0, 1, 0, 0) is half a turn around x; COLMAP cameras look down +z with y down
            'frame_a.png': Camera.from_args(
                view_matrix=torch.tensor([[1., 0., 0., 0.5],
                                          [0., 1., 0., 1.],
                                          [0., 0., 1., -2.],
                                          [0., 0., 0., 1.]]), **pinhole),
            'frame_b.png': Camera.from_args(
                view_matrix=torch.tensor([[1., 0., 0., 0.],
                                          [0., -1., 0., 0.],
                                          [0., 0., -1., -4.],
                                          [0., 0., 0., 1.]]), **pinhole),
            # qvec (sqrt(0.5), 0, sqrt(0.5), 0) is a quarter turn around y
            'frame_c.png': Camera.from_args(
                view_matrix=torch.tensor([[0., 0., 1., 1.],
                                          [0., -1., 0., -2.],
                                          [1., 0., 0., -3.],
                                          [0., 0., 0., 1.]]), **simple_radial),
        }

    @pytest.mark.parametrize('path', ['colmap_cameras', os.path.join('colmap_cameras', 'images.txt')])
    def test_import_sample(self, path, caplog):
        expected = self.expected_sample_cameras()
        with caplog.at_level(logging.WARNING):
            cameras, names = camera_io.import_colmap_cameras(io_data_path(path), return_names=True)
        # Sorted by image name
        assert names == ['frame_a.png', 'frame_b.png', 'frame_c.png']
        assert_cameras_equal(cameras, [expected[name] for name in names])
        assert torch.allclose(cameras[1].cam_pos().squeeze(), torch.tensor([0., 0., -4.]))
        # Without the image names
        assert_cameras_equal(camera_io.import_colmap_cameras(io_data_path(path)), cameras)
        assert 'Ignoring the distortion of the SIMPLE_RADIAL COLMAP camera 2' in caplog.text

    @pytest.mark.parametrize('binary', [False, True])
    def test_sample_roundtrip(self, out_dir, binary):
        """Reading a reconstruction, in a dataset directory, and writing it back."""
        cameras = self.expected_sample_cameras()
        path = os.path.join(out_dir, 'dataset', 'sparse', '0')
        camera_io.export_colmap_cameras(path, list(cameras.values()), image_names=list(cameras.keys()),
                                        binary=binary)
        extension = 'bin' if binary else 'txt'
        assert sorted(os.listdir(path)) == [f'cameras.{extension}', f'images.{extension}', f'points3D.{extension}']

        for import_path in [path, os.path.join(out_dir, 'dataset'), os.path.join(path, f'cameras.{extension}')]:
            imported, names = camera_io.import_colmap_cameras(import_path, return_names=True)
            assert names == list(cameras.keys())
            assert_cameras_equal(imported, list(cameras.values()))

    @pytest.mark.parametrize('binary', [False, True])
    @pytest.mark.parametrize('model_id,model,params', [
        (0, 'SIMPLE_PINHOLE', [500., 324.5, 236.25]),
        (1, 'PINHOLE', [500., 510., 324.5, 236.25]),
        (2, 'SIMPLE_RADIAL', [500., 324.5, 236.25, 0.05]),
        (3, 'RADIAL', [500., 324.5, 236.25, 0.05, 0.01]),
        (4, 'OPENCV', [500., 510., 324.5, 236.25, 0.05, 0.01, 0.001, 0.002]),
        (6, 'FULL_OPENCV', [500., 510., 324.5, 236.25, 0.05, 0.01, 0.001, 0.002, 0.003, 0.004, 0.005, 0.006]),
        (5, 'OPENCV_FISHEYE', [500., 510., 324.5, 236.25, 0.05, 0.01, 0.001, 0.002]),
        (7, 'FOV', [500., 510., 324.5, 236.25, 0.9]),
        (8, 'SIMPLE_RADIAL_FISHEYE', [500., 324.5, 236.25, 0.05]),
        (9, 'RADIAL_FISHEYE', [500., 324.5, 236.25, 0.05, 0.01]),
        (10, 'THIN_PRISM_FISHEYE', [500., 510., 324.5, 236.25, 0.05, 0.01, 0.001, 0.002, 0.003, 0.004, 0.005, 0.006]),
    ])
    def test_import_models(self, out_dir, model_id, model, params, binary, caplog):
        """Reconstructions as written by COLMAP, with each of its camera models and with 2D points:
        the perspective models are read without their distortion, the other models are not supported."""
        # Two images taken by the same camera, the first one with two 2D points
        images = [(1, [0., 1., 0., 0.], [0.5, -1., 2.], 'frame_a.png', [(10.5, 20.5, -1), (30.5, 40.5, 7)]),
                  (2, [1., 0., 0., 0.], [0., 0., 4.], 'frame_b.png', [])]
        if binary:
            with open(os.path.join(out_dir, 'cameras.bin'), 'wb') as f:
                f.write(struct.pack('<Q', 1))
                f.write(struct.pack(f'<iiQQ{len(params)}d', 1, model_id, 640, 480, *params))
            with open(os.path.join(out_dir, 'images.bin'), 'wb') as f:
                f.write(struct.pack('<Q', len(images)))
                for image_id, qvec, tvec, name, points in images:
                    f.write(struct.pack('<i7di', image_id, *qvec, *tvec, 1) + name.encode('utf-8') + b'\x00')
                    f.write(struct.pack('<Q', len(points)))
                    for point in points:
                        f.write(struct.pack('<ddq', *point))
        else:
            with open(os.path.join(out_dir, 'cameras.txt'), 'w') as f:
                f.write(f'1 {model} 640 480 {" ".join(str(p) for p in params)}\n')
            with open(os.path.join(out_dir, 'images.txt'), 'w') as f:
                for image_id, qvec, tvec, name, points in images:
                    f.write(f'{image_id} {" ".join(str(v) for v in qvec + tvec)} 1 {name}\n')
                    f.write(' '.join(f'{x} {y} {point_id}' for x, y, point_id in points) + '\n')

        if 'FISHEYE' in model or model == 'FOV':
            with pytest.raises(ValueError, match=f'Unsupported COLMAP camera model {model} of image frame_a.png'):
                camera_io.import_colmap_cameras(out_dir)
            return

        with caplog.at_level(logging.WARNING):
            cameras, names = camera_io.import_colmap_cameras(out_dir, return_names=True)
        # The models with a single focal length have square pixels
        focal_y = 510. if model in ['PINHOLE', 'OPENCV', 'FULL_OPENCV'] else 500.
        expected = self.expected_sample_cameras()
        assert names == ['frame_a.png', 'frame_b.png']
        for name, camera in zip(names, cameras):
            assert_cameras_equal(camera, Camera.from_args(
                view_matrix=expected[name].view_matrix()[0], width=640, height=480,
                focal_x=500., focal_y=focal_y, x0=4.5, y0=3.75))
        has_distortion = model not in ['SIMPLE_PINHOLE', 'PINHOLE']
        assert (f'Ignoring the distortion of the {model} COLMAP camera 1' in caplog.text) == has_distortion

    def test_import_same_reconstruction(self, out_dir):
        """The cameras and the images are read from the same directory and in the same format."""
        # A dataset with a reconstruction, and another cameras file in its root
        dataset = os.path.join(out_dir, 'dataset')
        camera_io.export_colmap_cameras(os.path.join(dataset, 'sparse', '0'), make_pinhole_cameras(num_cameras=2),
                                        binary=True)
        with open(os.path.join(dataset, 'cameras.txt'), 'w') as f:
            f.write('1 PINHOLE 100 100 50.0 50.0 50.0 50.0\n')
        cameras = camera_io.import_colmap_cameras(dataset)
        assert [camera.width for camera in cameras] == [640, 640]

        # A directory with a binary and a text reconstruction: the format of the given file is read
        path = os.path.join(out_dir, 'both')
        text_path = os.path.join(out_dir, 'text')
        camera_io.export_colmap_cameras(path, make_pinhole_cameras(num_cameras=2), binary=True)
        camera_io.export_colmap_cameras(text_path, make_pinhole_cameras(num_cameras=3))
        for file_name in os.listdir(text_path):
            shutil.copyfile(os.path.join(text_path, file_name), os.path.join(path, file_name))
        assert len(camera_io.import_colmap_cameras(path)) == 2
        assert len(camera_io.import_colmap_cameras(os.path.join(path, 'images.bin'))) == 2
        assert len(camera_io.import_colmap_cameras(os.path.join(path, 'images.txt'))) == 3
        assert len(camera_io.import_cameras(os.path.join(path, 'cameras.txt'))) == 3

    def test_import_text(self, out_dir):
        """Blank lines and surrounding whitespace are ignored, as by COLMAP, and cameras can be unused."""
        with open(os.path.join(out_dir, 'cameras.txt'), 'w') as f:
            f.write('# Camera list with one line of data per camera:\n\n'
                    '2 OPENCV_FISHEYE 640 480 500.0 500.0 320.0 240.0 0.0 0.0 0.0 0.0\n'
                    '  1 PINHOLE 640 480 500.0 510.0 324.5 236.25  \n\n')
        with open(os.path.join(out_dir, 'images.txt'), 'w') as f:
            f.write('# Image list with two lines of data per image:\n\n'
                    '1 0.0 1.0 0.0 0.0 0.5 -1.0 2.0 1 frame a.png  \n'
                    '10.5 20.5 -1 30.5 40.5 7\n'
                    '\n'
                    '2 1.0 0.0 0.0 0.0 0.0 0.0 4.0 1 frame_b.png\n'
                    '\n')
        cameras, names = camera_io.import_colmap_cameras(out_dir, return_names=True)
        expected = self.expected_sample_cameras()
        assert names == ['frame a.png', 'frame_b.png']
        assert_cameras_equal(cameras, [expected['frame_a.png'], expected['frame_b.png']])

    def test_saved_values(self, out_dir):
        cameras = self.expected_sample_cameras()
        camera_io.export_colmap_cameras(out_dir, list(cameras.values()), image_names=list(cameras.keys()))

        def _read(fname):
            with open(os.path.join(out_dir, fname)) as f:
                return [line.rstrip('\n') for line in f.readlines() if not line.startswith('#')]

        # frame_a and frame_b share a camera
        assert _read('cameras.txt') == ['1 PINHOLE 640 480 500.0 510.0 324.5 236.25',
                                        '2 PINHOLE 320 200 250.0 250.0 160.0 100.0']
        assert _read('points3D.txt') == []
        lines = _read('images.txt')
        assert len(lines) == 6
        assert lines[1::2] == ['', '', '']  # no 2D points
        expected = [[1, 0., 1., 0., 0., 0.5, -1., 2., 1, 'frame_a.png'],
                    [2, 1., 0., 0., 0., 0., 0., 4., 1, 'frame_b.png'],
                    [3, 0.5 ** 0.5, 0., 0.5 ** 0.5, 0., 1., 2., 3., 2, 'frame_c.png']]
        for line, values in zip(lines[::2], expected):
            tokens = line.split()
            assert int(tokens[0]) == values[0]
            assert [float(t) for t in tokens[1:8]] == pytest.approx(values[1:8], abs=1e-6)
            assert int(tokens[8]) == values[8]
            assert tokens[9] == values[9]

    @pytest.mark.parametrize('binary', [False, True])
    def test_list_roundtrip(self, out_dir, binary):
        cameras = make_pinhole_cameras(num_cameras=5)
        camera_io.export_colmap_cameras(out_dir, cameras, binary=binary)
        imported, names = camera_io.import_colmap_cameras(out_dir, return_names=True)
        assert names == [f'image_{i:06d}.png' for i in range(5)]
        # COLMAP has no clipping planes
        assert_cameras_equal(imported, cameras, ignore_clipping=True)

        # With image names; a batched camera is written as the list of its cameras
        image_names = ['e.png', 'd.png', 'c c.png', 'b\u00e9.png', 'a.png']
        named_dir = os.path.join(out_dir, 'named')
        camera_io.export_colmap_cameras(named_dir, [Camera.cat(cameras[:2])] + cameras[2:],
                                        image_names=image_names, binary=binary)
        with open(os.path.join(named_dir, 'images.bin' if binary else 'images.txt'), 'rb') as f:
            assert 'b\u00e9.png'.encode('utf-8') in f.read()
        imported, names = camera_io.import_colmap_cameras(named_dir, return_names=True)
        # Sorted by image name: here in the reverse order
        assert names == sorted(image_names) == image_names[::-1]
        assert_cameras_equal(imported, cameras[::-1], ignore_clipping=True)

    @pytest.mark.parametrize('existing', ['cameras.bin', 'images.txt', 'points3D.bin', 'rigs.txt', 'frames.bin'])
    def test_existing_reconstruction(self, out_dir, existing):
        """Cameras are not written to a directory that contains COLMAP files, in any format, which are
        neither overwritten nor deleted. Other files do not matter."""
        cameras = make_pinhole_cameras(num_cameras=2)
        file_names = sorted([existing, 'project.ini'])
        for file_name in file_names:
            with open(os.path.join(out_dir, file_name), 'w') as f:
                f.write(file_name)
        for binary in (False, True):
            with pytest.raises(FileExistsError, match=existing):
                camera_io.export_colmap_cameras(out_dir, cameras, binary=binary)
        assert sorted(os.listdir(out_dir)) == file_names
        for file_name in file_names:
            with open(os.path.join(out_dir, file_name)) as f:
                assert f.read() == file_name

        os.remove(os.path.join(out_dir, existing))
        camera_io.export_colmap_cameras(out_dir, cameras)
        assert sorted(os.listdir(out_dir)) == ['cameras.txt', 'images.txt', 'points3D.txt', 'project.ini']

    @pytest.mark.parametrize('binary', [False, True])
    def test_failed_export_writes_nothing(self, out_dir, binary):
        """Nothing is written if a camera cannot be written, here as the name of its image cannot be encoded."""
        path = os.path.join(out_dir, 'sparse')
        cameras = make_pinhole_cameras(num_cameras=2)
        with pytest.raises(UnicodeEncodeError):
            camera_io.export_colmap_cameras(path, cameras, image_names=['a.png', '\udcff.png'], binary=binary)
        assert not os.path.exists(path)
        camera_io.export_colmap_cameras(path, cameras, binary=binary)
        assert len(camera_io.import_colmap_cameras(path)) == 2

    def test_errors(self, out_dir):
        camera = make_pinhole_cameras(num_cameras=2)
        camera_io.export_colmap_cameras(out_dir, camera)
        with pytest.raises(FileExistsError):
            camera_io.export_colmap_cameras(out_dir, camera)
        with pytest.raises(ValueError, match='must match'):
            camera_io.export_colmap_cameras(out_dir, camera, image_names=['a.png'])
        with pytest.raises(ValueError, match='unique'):
            camera_io.export_colmap_cameras(out_dir, camera, image_names=['a.png', 'a.png'])
        with pytest.raises(TypeError):
            camera_io.export_colmap_cameras(out_dir, {'a.png': camera[0]})
        with pytest.raises(ValueError, match='only pinhole'):
            camera_io.export_colmap_cameras(out_dir, make_ortho_camera())
        mirrored = Camera.from_args(view_matrix=torch.diag(torch.tensor([-1., 1., 1., 1.])), fov=0.8,
                                    width=640, height=480)
        with pytest.raises(ValueError, match='mirrored'):
            camera_io.export_colmap_cameras(out_dir, mirrored)
        with pytest.raises(FileNotFoundError):
            camera_io.import_colmap_cameras(os.path.join(out_dir, 'missing'))

        with open(os.path.join(out_dir, 'cameras.txt'), 'w') as f:
            f.write('1 OPENCV_FISHEYE 640 480 500.0 500.0 320.0 240.0 0.0 0.0 0.0 0.0\n')
        with pytest.raises(ValueError, match='Unsupported COLMAP camera model OPENCV_FISHEYE'):
            camera_io.import_colmap_cameras(out_dir)
        with open(os.path.join(out_dir, 'cameras.txt'), 'w') as f:
            f.write('7 PINHOLE 640 480 500.0 500.0 320.0 240.0\n')
        with pytest.raises(ValueError, match='missing COLMAP camera 1'):
            camera_io.import_colmap_cameras(out_dir)


def export_by_format(path, cameras):
    """Writes the cameras with the exporter of the format of the path."""
    extension = os.path.splitext(path)[1]
    if extension == '':
        camera_io.export_colmap_cameras(path, cameras)
    elif extension == '.json':
        camera_io.export_json_cameras(path, cameras)
    else:
        usd.export_cameras(path, cameras=cameras)


class TestImportCameras:
    """Automatic selection of the reader."""

    def test_api(self):
        assert kaolin.io.import_cameras is camera_io.import_cameras
        for name in ('import_camera', 'export_camera', 'export_cameras'):
            assert not hasattr(kaolin.io, name)

    @pytest.mark.parametrize('fname', ['camera.json', 'camera.usda', 'camera.usdc', 'camera.usd', 'colmap'])
    @pytest.mark.parametrize('make_cameras', [make_pinhole_camera, make_pinhole_cameras])
    def test_roundtrip(self, out_dir, fname, make_cameras):
        cameras = make_cameras()
        path = os.path.join(out_dir, fname)
        export_by_format(path, cameras)
        assert os.path.exists(path)
        imported = camera_io.import_cameras(path)
        assert isinstance(imported, list)
        assert_cameras_equal(imported, cameras, ignore_clipping=(fname == 'colmap'))

        with pytest.raises(FileExistsError):
            export_by_format(path, make_pinhole_camera(seed=9))
        assert_cameras_equal(camera_io.import_cameras(path), cameras, ignore_clipping=(fname == 'colmap'))

    @pytest.mark.parametrize('fname', ['camera.json', 'camera.usda'])
    @pytest.mark.parametrize('num_cameras', [1, 3])
    def test_orthographic_roundtrip(self, out_dir, fname, num_cameras):
        cameras = [make_ortho_camera(seed=i) for i in range(num_cameras)]
        path = os.path.join(out_dir, fname)
        export_by_format(path, cameras)
        assert_cameras_equal(camera_io.import_cameras(path), cameras)
        # COLMAP has no orthographic cameras
        with pytest.raises(ValueError, match='only pinhole'):
            export_by_format(os.path.join(out_dir, 'colmap'), cameras)
        assert not os.path.exists(os.path.join(out_dir, 'colmap'))

    @pytest.mark.parametrize('fname,num_cameras', [('colmap_cameras', 3),
                                                   (os.path.join('colmap_cameras', 'cameras.txt'), 3),
                                                   ('grut_cameras.usda', 5)])
    def test_import_samples(self, fname, num_cameras):
        """The cameras of the samples have different image sizes."""
        cameras = camera_io.import_cameras(io_data_path(fname))
        assert len(cameras) == num_cameras
        assert len({(camera.width, camera.height) for camera in cameras}) == 2

    def test_errors(self, out_dir):
        with pytest.raises(RuntimeError, match='does not exist'):
            camera_io.import_cameras(os.path.join(out_dir, 'missing.json'))
        with open(os.path.join(out_dir, 'camera.obj'), 'w') as f:
            f.write('')
        with pytest.raises(ValueError, match='Unsupported camera filename extension'):
            camera_io.import_cameras(os.path.join(out_dir, 'camera.obj'))

        # A reconstruction without images
        camera_io.export_colmap_cameras(os.path.join(out_dir, 'empty'), [])
        assert camera_io.import_colmap_cameras(os.path.join(out_dir, 'empty')) == []
        assert camera_io.import_colmap_cameras(os.path.join(out_dir, 'empty'), return_names=True) == ([], [])
        assert camera_io.import_cameras(os.path.join(out_dir, 'empty')) == []
