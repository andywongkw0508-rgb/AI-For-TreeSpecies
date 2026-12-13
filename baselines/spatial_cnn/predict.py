"""Predict species from the same GeoJSON input as the team's temporal model."""
import argparse
import csv
import json
from itertools import islice
from pathlib import Path
import sys

import numpy as np
import torch

from train import SpatialCNN, prepare_batch

# Reuse the repository's parser and index formulas for both models.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from prepare_data import BANDS, INDICES, features, parse_patch


@torch.inference_mode()
def run(args):
    torch.set_num_threads(4)
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    classes = checkpoint['classes']
    if checkpoint['bands'] != BANDS + INDICES:
        raise ValueError('The checkpoint band order differs from the repository parser.')
    model = SpatialCNN(len(classes))
    model.load_state_dict(checkpoint['model'])
    model.eval()
    mean, std = checkpoint['mean'].numpy(), checkpoint['std'].numpy()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(['id', 'longitude', 'latitude', 'species', 'genus',
                         'leaf_type', 'confidence', 'top3', 'status'])
        paths = sorted(args.input.glob('*.geojson')) if args.input.is_dir() else [args.input]
        if not paths:
            raise ValueError('No input GeoJSON files found.')
        for path in paths:
            source = features(path)
            while batch := list(islice(source, args.batch_size)):
                raw = np.stack([parse_patch(feature) for feature in batch])
                x, usable = prepare_batch(raw, mean, std)
                probs = model(torch.from_numpy(x)).softmax(dim=1).numpy()
                for feature, valid, row in zip(batch, usable, probs):
                    coord = feature['geometry']['coordinates'][:2]
                    key = feature.get('id', '')
                    if valid:
                        top = np.argsort(row)[-3:][::-1]
                        species = classes[top[0]]
                        leaf, genus = checkpoint['hierarchy'][species]
                        ranked = json.dumps([[classes[i], float(row[i])] for i in top])
                        writer.writerow([key, *coord, species, genus, leaf, float(row[top[0]]),
                                         ranked, 'ok'])
                    else:
                        writer.writerow([key, *coord, '', '', '', '', '', 'insufficient_observations'])



if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True, type=Path)
    parser.add_argument('--input', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--batch-size', type=int, default=128)
    run(parser.parse_args())
