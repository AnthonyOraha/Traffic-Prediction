"""Compare equal/validation-fitted blends of complementary GRUs or random seeds.

Prediction weights use only early validation windows; later windows assess them.
AI-assisted implementation. No hidden test labels are loaded.
"""
import argparse
import csv
import json
from pathlib import Path
import re

import numpy as np
import torch
from predict_gru import predict_checkpoint
from tune_gru import ROOT, save_json, file_hash


def fit_weights(predictions, target):
    """Convex MAE coordinate descent on a nonnegative simplex (NumPy only)."""
    predictions = np.asarray(predictions, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    if (predictions.ndim != 2 or len(predictions) < 2 or not target.size
            or target.shape != predictions.shape[1:]
            or not np.isfinite(predictions).all() or not np.isfinite(target).all()):
        raise ValueError('Expected finite [models, values] predictions and [values] targets')
    count = len(predictions)
    weights = np.full(count, 1 / count)
    equal = weights.copy()
    residual = weights @ predictions - target
    for _ in range(8):
        before = float(np.abs(residual).mean())
        for i in range(count):
            for j in range(i):
                delta = predictions[i] - predictions[j]
                nonzero = np.abs(delta) > 1e-12
                if not nonzero.any():
                    continue
                # An exact 1-D L1 step transfers mass between i and j.
                ratios = -residual[nonzero] / delta[nonzero]
                importance = np.abs(delta[nonzero])
                order = np.argsort(ratios)
                median = np.searchsorted(np.cumsum(importance[order]), importance.sum() / 2)
                step = float(np.clip(ratios[order[median]], -weights[i], weights[j]))
                weights[i] += step
                weights[j] -= step
                residual += step * delta
        if before - float(np.abs(residual).mean()) < 1e-8:
            break
    candidates = [equal, weights, *np.eye(count)]
    best = min(candidates, key=lambda w: float(np.abs(w @ predictions - target).mean()))
    best = np.maximum(best, 0)
    return best / best.sum()


def load_prediction(path, samples, sensors, mask):
    with np.load(path, allow_pickle=False) as data:
        if (not np.array_equal(data['sample_id'], samples)
                or not np.array_equal(data['sensor_ids'], sensors)
                or not np.array_equal(data['valid_mask'], mask)):
            raise ValueError(f'Prediction identities or mask differ: {path}')
        values = data['Y_pred'].copy()
    if values.shape != (len(samples), 12, len(sensors)):
        raise ValueError('Prediction dimensions differ')
    if not np.isfinite(values.transpose(0, 2, 1)[mask]).all():
        raise ValueError('Missing finite predictions at required valid entries')
    return values


def score(y_true, y_pred, valid_mask):
    """Use the same valid sample/sensor pairs at every forecast horizon."""
    if y_true.shape != y_pred.shape or y_true.ndim != 3:
        raise ValueError("Targets and predictions must match [samples, horizons, sensors].")
    if valid_mask.shape != (y_true.shape[0], y_true.shape[2]):
        raise ValueError("Validity mask must have shape [samples, sensors].")
    if valid_mask.dtype != np.bool_ or not valid_mask.any():
        raise ValueError("Expected a boolean mask with at least one valid pair.")
    error = (y_pred.astype(np.float64) - y_true.astype(np.float64)).transpose(0, 2, 1)[valid_mask]
    if not np.isfinite(error).all():
        raise ValueError("Valid targets or predictions contain NaN or infinity.")
    overall = {"MAE": float(np.abs(error).mean()),
               "RMSE": float(np.sqrt(np.square(error).mean()))}
    horizons = []
    for index in range(y_true.shape[1]):
        current = error[:, index]
        horizons.append({"horizon_minutes": (index + 1) * 5,
                         "MAE": float(np.abs(current).mean()),
                         "RMSE": float(np.sqrt(np.square(current).mean()))})
    return {**overall, 'per_horizon': horizons}


def write_submission(template, output, predictions, samples):
    indices = {str(sample): index for index, sample in enumerate(samples)}
    if len(indices) != len(samples):
        raise ValueError('Duplicate sample IDs')
    rows, seen = [], set()
    with open(template, encoding='utf-8-sig', newline='') as file:
        reader = csv.DictReader(file)
        if reader.fieldnames != ['Id', 'Prediction']:
            raise ValueError('Template columns must be Id,Prediction')
        for row in reader:
            identifier = row['Id']
            match = re.fullmatch(r'(sample_\d+)_sensor_(\d+)_h(\d+)', identifier)
            if not match or identifier in seen:
                raise ValueError('Invalid or duplicate submission ID')
            seen.add(identifier)
            sample, sensor, horizon = match.groups()
            sensor, horizon = int(sensor), int(horizon)-1
            if sample not in indices or not 0 <= sensor < predictions.shape[2] or not 0 <= horizon < 12:
                raise ValueError('Submission ID outside prediction range')
            value = float(predictions[indices[sample], horizon, sensor])
            if not np.isfinite(value):
                raise ValueError('Required submission prediction is nonfinite')
            rows.append((identifier, value))
    if not rows:
        raise ValueError('Empty submission template')
    with open(output, 'w', newline='', encoding='utf-8') as file:
        writer = csv.writer(file)
        writer.writerow(['Id', 'Prediction'])
        writer.writerows(rows)


def run(args):
    paths = [p.resolve() for p in args.checkpoints]
    if len(paths) < 2 or len(set(paths)) != len(paths):
        raise ValueError('Supply at least two distinct checkpoints')
    if not 0 < args.fit_fraction < 1 or args.gap_minutes < 120:
        raise ValueError('fit-fraction must be in (0, 1); gap-minutes must be at least 120')
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError('Choose a new or empty output directory')
    with np.load(args.data_dir/'validation.npz', allow_pickle=False) as data:
        target, mask = data['Y'].copy(), data['valid_mask'].copy()
        samples, sensors, origins = data['sample_id'].copy(), data['sensor_ids'].copy(), data['timestamps'].copy()
    if (origins.dtype.kind != 'M' or np.isnat(origins).any()
            or np.any(origins[1:] <= origins[:-1])):
        raise ValueError('Expected strictly increasing finite validation timestamps')
    cut = int(len(origins)*args.fit_fraction)
    if not 0 < cut < len(origins):
        raise ValueError('Not enough validation windows')
    fit = mask & (np.arange(len(origins)) < cut)[:, None]
    assessment_windows = origins > origins[cut-1] + np.timedelta64(args.gap_minutes, 'm')
    assessment_count = int(assessment_windows.sum())
    assessment = mask & assessment_windows[:, None]
    if not fit.any() or not assessment.any():
        raise ValueError('Not enough valid pairs after chronological split and gap')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    members = []
    for index, path in enumerate(paths):
        print('Validation inference:', path, flush=True)
        output = args.output_dir/f'member_{index}_validation.npz'
        predict_checkpoint(path, args.data_dir/'validation.npz', output, args.batch_size, args.device)
        members.append(load_prediction(output, samples, sensors, mask))
    predictions = np.stack(members)
    selector = np.broadcast_to(fit[:, None, :], target.shape)
    weights = fit_weights(predictions[:, selector], target[selector])
    blended = np.tensordot(weights, predictions, axes=1)
    equal = predictions.mean(axis=0)
    report = {
        'checkpoints': [str(p) for p in paths], 'weights': weights.tolist(),
        'checkpoint_sha256': [file_hash(p) for p in paths],
        'validation_sha256': file_hash(args.data_dir/'validation.npz'),
        'total_windows': len(origins), 'fit_windows': cut,
        'gap_windows': len(origins) - cut - assessment_count, 'assessment_windows': assessment_count,
        'gap_minutes': args.gap_minutes, 'units': 'mph',
        'caveat': 'Early validation fits weights; later validation assesses them. '
                  'Checkpoint selection may already have used all validation labels, '
                  'so this is not an independent test estimate. All-validation scores include tuning entries.',
        'members': [{'checkpoint': str(path), 'fit': score(target, values, fit),
                     'assessment': score(target, values, assessment)} for path, values in zip(paths, members)],
        'equal_average': {'fit': score(target, equal, fit), 'assessment': score(target, equal, assessment)},
        'weighted': {'fit': score(target, blended, fit), 'assessment': score(target, blended, assessment),
                     'all_validation': score(target, blended, mask)}}
    save_json(args.output_dir/'ensemble.json', report)
    np.savez_compressed(args.output_dir/'validation_predictions.npz', Y_pred=blended,
                        sample_id=samples, sensor_ids=sensors, valid_mask=mask, timestamps=origins)
    if args.predict_test:
        with np.load(args.data_dir/'test_features.npz', allow_pickle=False) as data:
            test_samples, test_sensors, test_mask = data['sample_id'].copy(), data['sensor_ids'].copy(), data['valid_mask'].copy()
        if not np.array_equal(test_sensors, sensors):
            raise ValueError('Validation and test sensor order differs')
        test_blend = np.zeros((len(test_samples), 12, len(sensors)), dtype=np.float64)
        for index, (weight, path) in enumerate(zip(weights, paths)):
            if weight == 0:
                continue
            output = args.output_dir/f'member_{index}_test.npz'
            predict_checkpoint(path, args.data_dir/'test_features.npz', output, args.batch_size, args.device)
            test_blend += weight * load_prediction(output, test_samples, sensors, test_mask)
        write_submission(args.data_dir/'sample_submission.csv', args.output_dir/'submission.csv', test_blend, test_samples)
        np.savez_compressed(args.output_dir/'test_predictions.npz', Y_pred=test_blend,
                            sample_id=test_samples, sensor_ids=sensors, valid_mask=test_mask)
    print(f"Validation windows: {cut} fit + {report['gap_windows']} gap + "
          f"{assessment_count} assessment = {len(origins)} total")
    print('Full validation MAE:', report['weighted']['all_validation']['MAE'])
    print('Weights:', weights)
    print('Later validation MAE:', report['weighted']['assessment']['MAE'])
    print('Saved:', args.output_dir)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoints', type=Path, nargs='+', required=True)
    parser.add_argument('--data-dir', type=Path, default=ROOT/'data')
    parser.add_argument('--output-dir', type=Path, default=ROOT/'outputs/gru_ensemble')
    parser.add_argument('--fit-fraction', type=float, default=.5)
    parser.add_argument('--gap-minutes', type=int, default=120)
    parser.add_argument('--predict-test', action='store_true', help='Also generate test predictions and submission.csv')
    parser.add_argument('--batch-size', type=int, default=4096)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    args = parser.parse_args()
    if min(args.batch_size, args.threads) < 1:
        parser.error('batch-size and threads must be positive')
    torch.set_num_threads(args.threads)
    args.device = 'cuda' if args.device == 'auto' and torch.cuda.is_available() else 'cpu' if args.device == 'auto' else args.device
    run(args)


if __name__ == '__main__':
    main()
