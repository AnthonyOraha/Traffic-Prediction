"""Tune Noah's calendar/sensor-embedding GRU on the provided training/validation splits.

Based on notebooks/07_gru_improvement.ipynb in NoahBakayou/Traffic-Prediction,
commit fb094bd075a4aa01c2decc34b597543c6023f90a. AI-assisted implementation.
"""
import argparse
import csv
import hashlib
import json
import os
import platform
import random
import time
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
import torch
from torch import nn
from gru_spatial import load_neighbor_map

ROOT = Path(__file__).resolve().parents[1]
REPORTED_MAE = 3.0799  # Notebook result, NOT a checkpoint reproduced by this script.
TRIALS = {
    "reference": {"hidden_size": 32, "learning_rate": 0.001, "epochs": 20,
                  "scheduler": False, "patience": 0},
    "h32_lr3e4": {"hidden_size": 32, "learning_rate": 0.0003},
    "h64_lr1e3": {"hidden_size": 64, "learning_rate": 0.001},
    "h64_lr3e4": {"hidden_size": 64, "learning_rate": 0.0003},
    "h128_lr3e4": {"hidden_size": 128, "learning_rate": 0.0003},
}


def save_json(path, value):
    # Atomic replace prevents an interrupted write from looking like a completed trial.
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def calendar_features(origins, history=12):
    """sin/cos time of day and weekend at each observed history timestamp."""
    if origins.dtype.kind != "M" or np.isnat(origins).any():
        raise ValueError("Forecast origins must be valid datetime64 timestamps.")
    offsets = np.arange(1 - history, 1) * np.timedelta64(5, "m")
    times = origins[:, None] + offsets[None, :]
    minute = times.astype("datetime64[m]").astype(np.int64) % 1440
    day = times.astype("datetime64[D]").astype(np.int64)
    weekend = (day + 3) % 7 >= 5  # 1970-01-01 was Thursday.
    angle = 2 * np.pi * minute / 1440
    return torch.from_numpy(np.stack((np.sin(angle), np.cos(angle), weekend), axis=-1).astype(np.float32))


def load_pairs(path, max_pairs=None, keep_histories=False, with_targets=True):
    with np.load(path, allow_pickle=False) as data:
        x = data["X"].astype(np.float32)
        y = data["Y"].astype(np.float32) if with_targets else None
        mask = data["valid_mask"]
        sensors = data["sensor_ids"].copy()
        samples = data["sample_id"].copy()
        timestamps = data["timestamps"].copy()
    if x.ndim != 3 or (y is not None and x.shape != y.shape) or x.shape[1:] != (12, 207):
        raise ValueError("Expected X/Y with shape [samples, 12, 207].")
    if mask.dtype != np.bool_ or mask.shape != (x.shape[0], x.shape[2]) or not mask.any():
        raise ValueError("Expected a nonempty boolean valid_mask [samples, sensors].")
    if sensors.shape != (207,) or samples.shape != (x.shape[0],) or timestamps.shape != samples.shape:
        raise ValueError("Dataset metadata dimensions differ.")
    if np.any(timestamps[1:] <= timestamps[:-1]):
        raise ValueError("Forecast origins must be strictly increasing.")
    rows, sensor_indices = np.nonzero(mask)
    if max_pairs is not None:
        # A smoke test is only a pipeline check; its score is not a full validation result.
        rows, sensor_indices = rows[:max_pairs], sensor_indices[:max_pairs]
        selected_mask = np.zeros_like(mask)
        selected_mask[rows, sensor_indices] = True
        mask = selected_mask
    pair_x = x[rows, :, sensor_indices].copy()
    pair_y = y[rows, :, sensor_indices].copy() if y is not None else None
    if not np.isfinite(pair_x).all() or (pair_y is not None and not np.isfinite(pair_y).all()):
        raise ValueError("Officially valid pairs contain NaN or infinity.")
    result = {"x": pair_x, "y": pair_y, "rows": torch.from_numpy(rows),
            "sensors": torch.from_numpy(sensor_indices), "sensor_ids": sensors,
            "sample_ids": samples, "timestamps": timestamps,
            "calendar": calendar_features(timestamps), "mask": mask}
    if keep_histories:
        # Use the original released mask, before smoke subsetting. No Y checks.
        with np.load(path, allow_pickle=False) as source:
            history_mask = source['valid_mask'].copy()
        history_mask &= np.isfinite(x).all(axis=1)
        result.update(all_x=x, history_mask=torch.from_numpy(history_mask))
    return result


class GRUForecast(nn.Module):
    def __init__(self, hidden_size, num_sensors=207, neighbor_count=0):
        super().__init__()
        self.gru = nn.GRU(input_size=12 + 2 * neighbor_count, hidden_size=hidden_size, batch_first=True)
        self.output = nn.Linear(hidden_size, 12)
        self.sensor_embedding = nn.Embedding(num_sensors, 8)

    def forward(self, x, sensor_indices):
        identity = self.sensor_embedding(sensor_indices)
        identity = identity[:, None, :].expand(-1, x.shape[1], -1)
        _, hidden = self.gru(torch.cat((x, identity), dim=2))
        return self.output(hidden[-1])


def get_batch(data, indices, device, with_targets=True):
    speed = data["x"][indices]
    calendar = data["calendar"][data["rows"][indices]]
    features = [speed, calendar]
    if 'neighbors' in data:
        rows = data['rows'][indices]
        neighbors = data['neighbors'][data['sensors'][indices]]
        values = data['all_x'][rows[:, None], :, neighbors].transpose(1, 2)
        available = data['history_mask'][rows[:, None], neighbors]
        values = torch.where(available[:, None, :], values, 0.0)
        indicators = available[:, None, :].expand_as(values).float()
        features.extend([values, indicators])
    inputs = torch.cat(features, dim=2).to(device)
    sensors = data["sensors"][indices].to(device)
    targets = data["y"][indices].to(device) if with_targets else None
    return inputs, sensors, targets


def score(model, validation, batch_size, device, std):
    model.eval()
    absolute = np.zeros(12, dtype=np.float64)
    squared = np.zeros(12, dtype=np.float64)
    with torch.no_grad():
        for batch in torch.arange(len(validation["x"])).split(batch_size):
            x, sensors, y = get_batch(validation, batch, device)
            error = (model(x, sensors) - y).detach().cpu().numpy().astype(np.float64) * std
            absolute += np.abs(error).sum(axis=0)
            squared += np.square(error).sum(axis=0)
    count = len(validation["x"])
    return {"MAE": float(absolute.sum() / (count * 12)),
            "RMSE": float(np.sqrt(squared.sum() / (count * 12))),
            "per_horizon": [{"minutes": (h + 1) * 5, "MAE": float(absolute[h] / count),
                             "RMSE": float(np.sqrt(squared[h] / count))} for h in range(12)]}


def export_predictions(model, validation, batch_size, device, mean, std, path):
    predictions = np.full((len(validation["sample_ids"]), 12, 207), np.nan, dtype=np.float32)
    model.eval()
    with torch.no_grad():
        for batch in torch.arange(len(validation["x"])).split(batch_size):
            x, sensors, _ = get_batch(validation, batch, device, with_targets=False)
            values = model(x, sensors).cpu().numpy() * std + mean
            if not np.isfinite(values).all():
                raise ValueError("Nonfinite validation predictions.")
            predictions[validation["rows"][batch].numpy(), :, validation["sensors"][batch].numpy()] = values
    np.savez_compressed(path, Y_pred=predictions, valid_mask=validation["mask"],
                        sensor_ids=validation["sensor_ids"], sample_id=validation["sample_ids"],
                        timestamps=validation['timestamps'])


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def run_trial(name, config, train, validation, mean, std, output, device):
    directory = output / name
    directory.mkdir(parents=True, exist_ok=True)
    metrics_path = directory / "metrics.json"
    if metrics_path.exists():
        saved = json.loads(metrics_path.read_text())
        if saved["config"] != config or not (directory / "best.pt").is_file():
            raise ValueError(f"{directory}: settings differ or checkpoint is missing; choose a new --output-dir.")
        print(f"Using completed trial {name}: MAE {saved['MAE']:.4f}", flush=True)
        return saved
    set_seed(config["seed"])
    generator = torch.Generator().manual_seed(config["seed"])
    model = GRUForecast(config["hidden_size"], neighbor_count=config.get('neighbor_count', 0)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"])
    scheduler = None
    if config["scheduler"]:
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5, patience=3, min_lr=1e-5)
    loss_function = nn.L1Loss()
    best_mae, patience_best, stale = float("inf"), float("inf"), 0
    history = []
    start = time.perf_counter()
    print(f"\n{name}: hidden={config['hidden_size']}, lr={config['learning_rate']}, max_epochs={config['epochs']}", flush=True)
    for epoch in range(1, config["epochs"] + 1):
        epoch_start = time.perf_counter()
        model.train()
        total_error = 0.0
        rate = optimizer.param_groups[0]["lr"]
        for batch in torch.randperm(len(train["x"]), generator=generator).split(config["batch_size"]):
            x, sensors, y = get_batch(train, batch, device)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_function(model(x, sensors), y)
            if not torch.isfinite(loss):
                raise ValueError("Training loss is not finite.")
            loss.backward()
            optimizer.step()
            total_error += loss.item() * len(batch)
        metrics = score(model, validation, config["batch_size"], device, std)
        epoch_seconds = time.perf_counter() - epoch_start
        history.append({"epoch": epoch, "training_MAE": total_error / len(train["x"]) * std,
                        "validation_MAE": metrics["MAE"], "validation_RMSE": metrics["RMSE"],
                        "learning_rate": rate, "seconds": epoch_seconds})
        if metrics["MAE"] < best_mae:
            best_mae = metrics["MAE"]
            checkpoint = {"format": "cs549_gru_tuning_v1", "model_state": model.state_dict(),
                          "config": config, "mean": mean, "std": std,
                          "sensor_ids": train["sensor_ids"].tolist(), "best_epoch": epoch,
                          "metrics": metrics, "feature_names": ["speed", "time_sin", "time_cos", "weekend"],
                          "sensor_embedding_size": 8, "history_length": 12, "horizon": 12}
            checkpoint['neighbors'] = train.get('neighbors')
            count = config.get('neighbor_count', 0)
            checkpoint['feature_names'] += ([f'neighbor_{i}_speed' for i in range(count)]
                                             + [f'neighbor_{i}_available' for i in range(count)])
            temporary = directory / "best.pt.tmp"
            torch.save(checkpoint, temporary)
            temporary.replace(directory / "best.pt")
        save_json(directory / "history.json", history)
        print(f"  Epoch {epoch:02d}: train MAE {history[-1]['training_MAE']:.4f}, val MAE {metrics['MAE']:.4f}, lr {rate:g}, {epoch_seconds:.1f}s", flush=True)
        if metrics["MAE"] < patience_best - config["min_delta"]:
            patience_best, stale = metrics["MAE"], 0
        else:
            stale += 1
        if scheduler is not None:
            scheduler.step(metrics["MAE"])
        if config["patience"] and stale >= config["patience"]:
            print(f"  Early stopping after {stale} epochs without meaningful improvement.", flush=True)
            break
    checkpoint = torch.load(directory / "best.pt", map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state"])
    final = score(model, validation, config["batch_size"], device, std)
    if abs(final["MAE"] - checkpoint["metrics"]["MAE"]) > 1e-5:
        raise ValueError("Reloaded checkpoint score differs from its saved score.")
    export_predictions(model, validation, config["batch_size"], device, mean, std,
                       directory / "validation_predictions.npz")
    result = {"trial": name, "config": config, **final, "units": "mph", "split": "validation",
              "best_epoch": checkpoint["best_epoch"], "epochs_run": len(history),
              "seconds": time.perf_counter() - start, "device": str(device),
              "cpu": platform.processor(), "torch_version": str(torch.__version__),
              "numpy_version": np.__version__, "valid_validation_pairs": len(validation["x"])}
    save_json(metrics_path, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--trials", nargs="+", choices=list(TRIALS), default=list(TRIALS))
    parser.add_argument("--epochs", type=int, default=60, help="Maximum epochs for tuned candidates; reference always uses 20.")
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--smoke", action="store_true", help="One tiny trial to check the pipeline, NOT a model-quality experiment.")
    parser.add_argument('--neighbors', type=int, default=0,
                        help='Number of nearest geographic sensor histories (default: 0)')
    parser.add_argument('--metadata', type=Path, default=None,
                        help='Sensor metadata CSV; defaults to data-dir/sensor_metadata.csv')
    args = parser.parse_args()
    if not 0 <= args.neighbors < 207:
        parser.error('--neighbors must be between 0 and 206')
    if min(args.epochs, args.batch_size, args.threads) < 1 or args.patience < 1 or not 0 <= args.seed < 2**32:
        parser.error("Epochs, batch size, threads, patience must be positive; seed must be in [0, 2**32).")
    if len(set(args.trials)) != len(args.trials):
        parser.error("Trial names must be unique.")
    torch.set_num_threads(args.threads)
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available()
                          else "cpu" if args.device == "auto" else args.device)
    base_name = 'gru_spatial' if args.neighbors else 'gru_tuning'
    output = args.output_dir or ROOT / 'outputs' / (base_name + ('_smoke' if args.smoke else ''))
    for split in ["train", "validation"]:
        if not (args.data_dir / f"{split}.npz").is_file():
            parser.error("Missing train/validation data. Pass --data-dir pointing to the released data/ folder.")
    fingerprint = {split: file_hash(args.data_dir / f"{split}.npz") for split in ["train", "validation"]}
    train = load_pairs(args.data_dir / "train.npz", 8192 if args.smoke else None, bool(args.neighbors))
    validation = load_pairs(args.data_dir / "validation.npz", 4096 if args.smoke else None, bool(args.neighbors))
    if not np.array_equal(train["sensor_ids"], validation["sensor_ids"]):
        raise ValueError("Sensor order differs across splits.")
    if train["timestamps"][-1] >= validation["timestamps"][0]:
        raise ValueError("Validation origins must follow training origins.")
    mean, std = float(train["x"].mean()), float(train["x"].std())
    if not np.isfinite(std) or std <= 0:
        raise ValueError("Training standard deviation must be positive.")
    for data in [train, validation]:
        data["x"] = torch.from_numpy(((data["x"] - mean) / std)[:, :, None])
        data["y"] = torch.from_numpy((data["y"] - mean) / std)
    if args.neighbors:
        metadata = args.metadata or args.data_dir / 'sensor_metadata.csv'
        neighbors = load_neighbor_map(metadata, train['sensor_ids'], args.neighbors)
        fingerprint['sensor_metadata'] = file_hash(metadata)
        for data in [train, validation]:
            data['neighbors'] = torch.from_numpy(neighbors)
            data['all_x'] = torch.from_numpy((data['all_x'] - mean) / std)
    output.mkdir(parents=True, exist_ok=True)
    print(f"Device: {device}; threads: {args.threads}; train pairs: {len(train['x']):,}; validation pairs: {len(validation['x']):,}", flush=True)
    if args.smoke:
        print("SMOKE TEST: subset data, one epoch. Scores are NOT comparable to the reported 3.0799 mph.", flush=True)
    else:
        print(f"Reported notebook benchmark: {REPORTED_MAE:.4f} mph (not reproduced yet by this tuner).", flush=True)
    # Keep the comparison table across separate invocations in the same output folder.
    results = []
    for path in sorted(output.glob("*/metrics.json")):
        saved = json.loads(path.read_text())
        saved_config = saved.get("config", {})
        if (saved_config.get("data_sha256") == fingerprint
                and saved_config.get("seed") == args.seed
                and saved_config.get("smoke_test") == args.smoke
                and (path.parent / "best.pt").is_file()):
            results.append(saved)
    names = [args.trials[0]] if args.smoke else args.trials
    for name in names:
        config = {"hidden_size": 32, "learning_rate": 0.001, "epochs": args.epochs,
                  "scheduler": True, "patience": args.patience, "min_delta": 0.0001,
                  "batch_size": args.batch_size, "seed": args.seed, "threads": args.threads,
                  "smoke_test": args.smoke, "data_sha256": fingerprint, **TRIALS[name]}
        if args.smoke:
            config.update(epochs=1, patience=0)
        if args.neighbors:
            config['neighbor_count'] = args.neighbors
        result = run_trial(name, config, train, validation, mean, std, output, device)
        results = [row for row in results if row["trial"] != name] + [result]
        ordered = sorted(results, key=lambda r: r["MAE"])
        save_json(output / "summary.json", ordered)
        with (output / "summary.csv").open("w", newline="", encoding="utf-8") as file:
            keys = ["trial", "MAE", "RMSE", "best_epoch", "epochs_run", "seconds"]
            writer = csv.DictWriter(file, fieldnames=keys, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(ordered)
    print("\nTrial                 MAE       RMSE     Best epoch", flush=True)
    for row in sorted(results, key=lambda r: r["MAE"]):
        print(f"{row['trial']:<20} {row['MAE']:>8.4f} {row['RMSE']:>10.4f} {row['best_epoch']:>10}", flush=True)
    best = min(results, key=lambda r: r["MAE"])
    if not args.smoke:
        print(f"Best trial: {best['trial']}. Difference from reported benchmark: {REPORTED_MAE-best['MAE']:+.4f} mph (positive is better).", flush=True)
    print("Saved results:", output, flush=True)


if __name__ == "__main__":
    main()

