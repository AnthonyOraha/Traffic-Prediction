from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts'))
from gru_spatial import load_neighbor_map
from tune_gru import GRUForecast, load_pairs, get_batch, run_trial
from ensemble_gru import fit_weights, run, load_prediction
from predict_gru import predict_checkpoint


class GRUImprovementsTest(unittest.TestCase):
    def test_known_blend(self):
        predictions = np.array([[0., 0., 0.], [10., 10., 10.]])
        np.testing.assert_allclose(fit_weights(predictions, np.full(3, 2.5)), [.75, .25])
        with self.assertRaises(ValueError):
            fit_weights([[float('nan')], [1]], [1])

    def test_neighbors_use_metadata_order(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'metadata.csv'
            path.write_text('sensor_id,latitude,longitude\nc,0,3\na,0,0\nb,0,1\n')
            result = load_neighbor_map(path, np.array(['a', 'b', 'c']), 1)
            np.testing.assert_array_equal(result[:, 0], [1, 0, 1])

    def test_mask_and_batch(self):
        data = {'x': torch.zeros(1, 12, 1), 'calendar': torch.zeros(1, 12, 3),
                'rows': torch.tensor([0]), 'sensors': torch.tensor([0]), 'y': torch.zeros(1, 12),
                'neighbors': torch.tensor([[1], [0]]), 'all_x': torch.full((1, 12, 2), float('nan')),
                'history_mask': torch.tensor([[True, False]])}
        inputs, _, _ = get_batch(data, torch.tensor([0]), 'cpu')
        self.assertEqual(tuple(inputs.shape), (1, 12, 6))
        self.assertTrue(torch.isfinite(inputs).all())
        self.assertTrue(torch.all(inputs[:, :, 4:] == 0))
        data['all_x'][0, :, 1] = 7
        data['history_mask'][0, 1] = True
        inputs, _, _ = get_batch(data, torch.tensor([0]), 'cpu')
        self.assertTrue(torch.all(inputs[:, :, 4] == 7))
        self.assertTrue(torch.all(inputs[:, :, 5] == 1))

    def test_training_checkpoint_inference_and_ensemble(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            data_dir = root/'data'
            data_dir.mkdir()
            rng = np.random.default_rng(11)
            sensors = np.array([f'sensor_{i:03}' for i in range(207)])
            samples = np.array([f'sample_{i}' for i in range(24)])
            for split, start in [('train', '2026-01-01'), ('validation', '2026-02-01'), ('test_features', '2026-03-01')]:
                data = dict(X=rng.uniform(20, 70, (24, 12, 207)).astype('f'),
                            valid_mask=np.ones((24, 207), dtype=bool), sensor_ids=sensors,
                            sample_id=samples,
                            timestamps=np.datetime64(start) + np.arange(24)*np.timedelta64(30, 'm'))
                if split != 'test_features':
                    data['Y'] = rng.uniform(20, 70, (24, 12, 207)).astype('f')
                np.savez(data_dir/f'{split}.npz', **data)
            metadata = data_dir/'sensor_metadata.csv'
            metadata.write_text('sensor_id,latitude,longitude\n' + ''.join(
                f'{sensor},34,{-118 + i*.001}\n' for i, sensor in enumerate(sensors)))
            checkpoints = []
            for count in [0, 2]:
                train = load_pairs(data_dir/'train.npz', max_pairs=64, keep_histories=bool(count))
                validation = load_pairs(data_dir/'validation.npz', max_pairs=64, keep_histories=bool(count))
                mean, std = float(train['x'].mean()), float(train['x'].std())
                for data in [train, validation]:
                    data['x'] = torch.from_numpy(((data['x'] - mean)/std)[:, :, None])
                    data['y'] = torch.from_numpy((data['y'] - mean)/std)
                    if count:
                        data['all_x'] = torch.from_numpy((data['all_x'] - mean)/std)
                        data['neighbors'] = torch.from_numpy(load_neighbor_map(metadata, sensors, count))
                config = dict(hidden_size=4, learning_rate=.001, epochs=1, scheduler=False,
                              patience=0, min_delta=.0001, seed=42, batch_size=32)
                if count:
                    config['neighbor_count'] = count
                run_trial(f'model_{count}', config, train, validation, mean, std, root, torch.device('cpu'))
                checkpoint = root/f'model_{count}/best.pt'
                checkpoints.append(checkpoint)
                if not count:
                    # A real earlier format-v1 checkpoint has neither new field.
                    saved = torch.load(checkpoint, weights_only=True)
                    del saved['neighbors']
                    torch.save(saved, checkpoint)
                output = root/f'predictions_{count}.npz'
                predict_checkpoint(checkpoint, data_dir/'test_features.npz', output, 512)
                with np.load(output) as saved:
                    self.assertTrue(np.isfinite(saved['Y_pred']).all())
            (data_dir/'sample_submission.csv').write_text(
                'Id,Prediction\nsample_0_sensor_000_h01,0\nsample_23_sensor_206_h12,0\n')
            args = SimpleNamespace(checkpoints=checkpoints, data_dir=data_dir, output_dir=root/'blend',
                                   fit_fraction=.5, gap_minutes=120, batch_size=512, device='cpu', predict_test=True)
            report = run(args)
            self.assertEqual((report['fit_windows'], report['gap_windows'],
                              report['assessment_windows'], report['total_windows']), (12, 4, 8, 24))
            self.assertAlmostEqual(sum(report['weights']), 1)
            self.assertTrue(np.isfinite(report['weighted']['assessment']['MAE']))
            self.assertEqual(len((root/'blend/submission.csv').read_text().splitlines()), 3)
            with np.load(data_dir/'validation.npz') as source:
                with self.assertRaises(ValueError):
                    load_prediction(root/'blend/validation_predictions.npz', source['sample_id'][::-1],
                                    source['sensor_ids'], source['valid_mask'])


if __name__ == '__main__':
    unittest.main()
