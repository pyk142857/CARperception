import tempfile
import unittest
from pathlib import Path

import numpy as np

from sweep_fault import SweepSectorFault, build_sweep_history, filter_sector


IDENTITY = [1., 0., 0., 0.]
NUSC_ORIENTATION = [2**-0.5, 0., 0., -2**-0.5]


class FakeNusc:
    def __init__(self):
        self.tables = {
            'sample': {}, 'sample_data': {}, 'ego_pose': {},
            'calibrated_sensor': {'cal': {'rotation': NUSC_ORIENTATION, 'translation': [0., 0., 1.]}},
        }

    def get(self, name, token):
        return self.tables[name][token]

    def add(self, root, token, previous, timestamp, ego_xyz, points):
        self.tables['sample'][token] = {'scene_token': 'scene', 'data': {'LIDAR_TOP': token}}
        self.tables['ego_pose'][token] = {'rotation': IDENTITY, 'translation': ego_xyz}
        path = Path('samples' if not previous else 'sweeps') / 'LIDAR_TOP' / (token + '.pcd.bin')
        self.tables['sample_data'][token] = {'token': token, 'sample_token': token, 'prev': previous,
                                            'filename': str(path), 'timestamp': timestamp, 'ego_pose_token': token,
                                            'calibrated_sensor_token': 'cal'}
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        np.array(points, dtype='<f4').tofile(root / path)


class SectorTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        base = Path(self.temp.name)
        self.root, self.stage = base / 'data', base / 'mask'
        self.db = FakeNusc()
        # Native right (-ego Y) = +X, native forward = +Y.
        ps = [[0, 4, 0, 8, 1], [3, 4, 0, 9, 3], [-20, 4, 0, 2, 7], [0, -4, 0, 4, 9]]
        self.db.add(self.root, 'p', '', 100, [0., 3., 0.], ps)
        self.db.add(self.root, 'q', 'p', 150, [0., 0., 0.], ps)
        self.db.add(self.root, 'r', 'q', 200, [0., 0., 0.], ps)
        self.fault = SweepSectorFault(self.db, self.root, self.stage)

    def info(self):
        root = self.root
        return {'token': 'r', 'lidar_path': str(root / self.db.get('sample_data', 'r')['filename']),
                'sweeps': build_sweep_history(self.db, 'r', root, 9)}

    def test_native_vehicle_forward_and_ring_preservation(self):
        xyz = np.array([[0, 5, 0, 1, 22], [5, 0, 0, 2, 11], [0, -5, 0, 3, 1]])
        cropped = filter_sector(xyz, NUSC_ORIENTATION)
        np.testing.assert_array_equal(cropped, xyz[1:])

    def test_inclusive_sector_edges(self):
        xyz = np.array([[3**.5, -1, 0], [3**.5, 1, 0], [3**.5, 1.01, 0]])
        np.testing.assert_array_equal(filter_sector(xyz, IDENTITY), xyz[2:])

    def test_blind_all_historical_points_including_preroll(self):
        info = self.info()
        orig = [Path(info['lidar_path']), *(Path(s['data_path']) for s in info['sweeps'])]
        before = [p.read_bytes() for p in orig]
        cropped, audit = self.fault.apply(info, fault_start_us=175)
        self.assertEqual([p.read_bytes() for p in orig], before)
        self.assertEqual([s['pre_fault'] for s in audit['sweeps']], [True, True])
        self.assertEqual([s['removed_native'] for s in audit['sweeps']], [1, 1])
        self.assertEqual([s['removed_extra_current_sector'] for s in audit['sweeps']], [0, 1])
        self.assertNotEqual(cropped['lidar_path'], info['lidar_path'])
        self.assertEqual(str(orig[-1]), info['sweeps'][-1]['data_path'])
        for sweep in cropped['sweeps']:
            xyz = np.fromfile(sweep['data_path'], '<f4').reshape(-1, 5)
            aligned = xyz[:, :3] @ sweep['sensor2lidar_rotation'].T + sweep['sensor2lidar_translation']
            self.assertEqual(len(xyz),len(filter_sector(aligned,NUSC_ORIENTATION)))
        np.testing.assert_array_equal(self.fault.current_points(info),
            np.fromfile(cropped['lidar_path'], '<f4').reshape(-1, 5))
        self.assertEqual(len(self.fault.current_points(info, active=False)), 4)

    def test_clean_anchor_cannot_be_masked_accidentally(self):
        with self.assertRaises(ValueError):
            self.fault.apply(self.info(), fault_start_us=201)

    def test_refuses_bad_sweep_registration_or_wrong_file(self):
        info = self.info()
        info['sweeps'][0]['sensor2lidar_translation'][0] += 0.01
        with self.assertRaises(ValueError):
            self.fault.apply(info, 200)

    def test_rejects_data_folder_as_staging(self):
        with self.assertRaises(ValueError):
            SweepSectorFault(self.db, self.root, self.root)

    def test_predecessor_unavailable_fails_instead_of_reducing_count(self):
        info = self.info()
        Path(info['sweeps'][1]['data_path']).unlink()
        with self.assertRaises(FileNotFoundError):
            build_sweep_history(self.db, 'r', self.root, count=9)


if __name__ == '__main__':
    unittest.main()
