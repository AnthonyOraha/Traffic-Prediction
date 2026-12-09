"""Geographic neighbor indices in the released dataset's sensor order."""
import csv
import numpy as np


def load_neighbor_map(path, sensor_ids, count):
    with open(path, encoding='utf-8-sig', newline='') as file:
        rows = list(csv.DictReader(file))
    ids = list(map(str, sensor_ids))
    if len(set(ids)) != len(ids) or not 0 < count < len(ids):
        raise ValueError('Expected unique sensor IDs and 0 < neighbors < sensor count')
    coordinates = None
    for field in ['sensor_id', 'sensor_index']:
        if not all(field in row for row in rows):
            continue
        keys = [row[field].strip() for row in rows]
        if len(set(keys)) != len(keys):
            raise ValueError('Duplicate sensor identifier in metadata')
        lookup = dict(zip(keys, rows))
        if all(identifier in lookup for identifier in ids):
            coordinates = np.array([[float(lookup[i]['latitude']), float(lookup[i]['longitude'])]
                                    for i in ids], dtype=np.float64)
            break
    if coordinates is None:
        raise ValueError('Metadata sensor IDs do not match dataset order')
    if (not np.isfinite(coordinates).all() or np.any(np.abs(coordinates[:, 0]) > 90)
            or np.any(np.abs(coordinates[:, 1]) > 180)):
        raise ValueError('Invalid latitude/longitude')
    radians = np.deg2rad(coordinates)
    delta = radians[:, None, :] - radians[None, :, :]
    distance = (np.sin(delta[:, :, 0] / 2) ** 2
                + np.cos(radians[:, None, 0]) * np.cos(radians[None, :, 0])
                * np.sin(delta[:, :, 1] / 2) ** 2)
    np.fill_diagonal(distance, np.inf)
    return np.argsort(distance, axis=1, kind='stable')[:, :count].astype(np.int64)
