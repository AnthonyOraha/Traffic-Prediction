"""Export mph predictions from existing temporal or new spatial GRU checkpoints."""
import argparse
from pathlib import Path
import numpy as np
import torch
from tune_gru import GRUForecast, load_pairs, export_predictions, ROOT


def predict_checkpoint(checkpoint_path, data_path, output_path, batch_size=4096, device='cpu'):
    if batch_size < 1:
        raise ValueError('batch-size must be positive')
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    if checkpoint.get('format') != 'cs549_gru_tuning_v1':
        raise ValueError('Expected a checkpoint from scripts/tune_gru.py')
    config = checkpoint['config']
    count = config.get('neighbor_count', 0)
    mean, std = float(checkpoint['mean']), float(checkpoint['std'])
    if not np.isfinite([mean, std]).all() or std <= 0:
        raise ValueError('Invalid checkpoint normalization')
    data = load_pairs(data_path, keep_histories=bool(count), with_targets=False)
    if not np.array_equal(data['sensor_ids'], np.asarray(checkpoint['sensor_ids'])):
        raise ValueError('Checkpoint and input sensor IDs/order differ')
    data['x'] = torch.from_numpy(((data['x'] - mean) / std)[:, :, None])
    if count:
        neighbors = checkpoint.get('neighbors')
        if (not isinstance(neighbors, torch.Tensor) or neighbors.dtype != torch.int64
                or neighbors.shape != (207, count) or torch.any(neighbors < 0)
                or torch.any(neighbors >= 207)
                or torch.any(neighbors == torch.arange(207)[:, None])
                or any(len(torch.unique(row)) != count for row in neighbors)):
            raise ValueError('Invalid checkpoint neighbor map')
        data['neighbors'] = neighbors
        data['all_x'] = torch.from_numpy((data['all_x'] - mean) / std)
    model = GRUForecast(config['hidden_size'], neighbor_count=count).to(device)
    model.load_state_dict(checkpoint['model_state'])
    output_path = Path(output_path)
    if output_path.exists():
        raise FileExistsError(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    export_predictions(model, data, batch_size, device, mean, std, output_path)
    return output_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True, type=Path)
    parser.add_argument('--data-dir', type=Path, default=ROOT/'data')
    parser.add_argument('--split', choices=['validation', 'test_features'], default='validation')
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--batch-size', type=int, default=4096)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    args = parser.parse_args()
    if args.threads < 1:
        parser.error('threads must be positive')
    torch.set_num_threads(args.threads)
    device = 'cuda' if args.device == 'auto' and torch.cuda.is_available() else 'cpu' if args.device == 'auto' else args.device
    path = predict_checkpoint(args.checkpoint, args.data_dir/f'{args.split}.npz', args.output,
                              args.batch_size, device)
    print('Saved:', path)


if __name__ == '__main__':
    main()
