"""Train the 11-channel SSML directly from the four-flight NPZ, without recollecting data."""
import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
from rotorpy_data import validate
from rotorpy_ssml import train


def train_file(data_path, output_dir, epochs=1000, seeds=(0, 1, 2)):
    data_path = Path(data_path)
    output_dir = Path(output_dir)
    if epochs < 1 or not seeds or any(s < 0 for s in seeds):
        raise ValueError('Need positive epochs and nonnegative training seeds')
    validate(data_path)
    with np.load(data_path, allow_pickle=False) as data:
        x = data['X'].copy()
        y = data['Y_acc'].copy()
        flights = data['flight_id'].copy()
        split = data['split'].copy()
        metadata = json.loads(str(data['metadata_json']))
    training = split == 0
    validation = split == 1
    output_dir.mkdir(parents=True, exist_ok=True)
    infos = []
    for seed in seeds:
        path = output_dir / f'rotorpy_11ch_seed{seed}.pt'
        _, info = train(
            x[training], y[training], flights[training],
            x[validation], y[validation], epochs=epochs, seed=seed,
            path=path, mass_kg=metadata['mass_kg'], metadata=metadata,
        )
        infos.append(info)
    # Select on validation only. Test rows never enter training or selection.
    best = min(infos, key=lambda info: info['val_rmse'])
    destination = output_dir / 'ssml_rotorpy_11ch.pt'
    shutil.copyfile(output_dir / f'rotorpy_11ch_seed{best["seed"]}.pt', destination)
    summary = {
        'data_sha256': hashlib.sha256(data_path.read_bytes()).hexdigest(),
        'epochs': epochs,
        'seeds': list(seeds),
        'input_channels': metadata['channels'],
        'selected_seed': best['seed'],
        'selection': 'minimum frozen validation acceleration RMSE; no test data used',
        'training_rows': int(training.sum()),
        'validation_rows': int(validation.sum()),
        'training_runs': infos,
    }
    (output_dir / 'training_metadata.json').write_text(json.dumps(summary, indent=2))
    print(f'Saved 11-channel checkpoint: {destination}; selected seed={best["seed"]}')
    return destination


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', default='artifacts/rotorpy/flights.npz')
    parser.add_argument('--output', default='artifacts/rotorpy/benchmark')
    parser.add_argument('--epochs', type=int, default=1000)
    parser.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
    args = parser.parse_args()
    train_file(args.data, args.output, args.epochs, args.seeds)
