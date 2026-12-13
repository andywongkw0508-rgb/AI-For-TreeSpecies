"""Train a spatial CNN from scratch on the team's prepared TreeSatAI data."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


class SpatialCNN(nn.Sequential):
    def __init__(self, classes):
        # 120 image channels plus one observation-mask channel per month.
        super().__init__(
            nn.Conv2d(128, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32), nn.ReLU(),
            nn.Conv2d(32, 48, 3, padding=1, bias=False),
            nn.BatchNorm2d(48), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            nn.Dropout(0.25), nn.Linear(48, classes),
        )


def prepare_batch(raw, mean, std):
    """Use the team normalization and 50% spectral-pixel observation rule."""
    valid = np.isfinite(raw)
    observed = valid[:, :, :10].mean(axis=(2, 3, 4)) >= 0.5
    mean = mean[None, None, :, None, None]
    std = std[None, None, :, None, None]
    x = (np.where(valid, raw, mean) - mean) / std
    x[~observed] = 0
    x = np.clip(x, -10, 10).reshape(len(x), 120, 5, 5)
    masks = np.broadcast_to(observed[:, :, None, None], (len(x), 8, 5, 5))
    return np.concatenate([x, masks], axis=1).astype(np.float32), observed.any(axis=1)


def metrics(truth, probs, classes):
    labels = np.arange(len(classes))
    predicted = probs.argmax(axis=1)
    return {
        'accuracy': accuracy_score(truth, predicted),
        'macro_f1': f1_score(truth, predicted, labels=labels, average='macro', zero_division=0),
        'weighted_f1': f1_score(truth, predicted, labels=labels, average='weighted', zero_division=0),
        'top3_accuracy': float(np.mean((np.argsort(probs, axis=1)[:, -3:] == truth[:, None]).any(axis=1))),
        'classification_report': classification_report(
            truth, predicted, labels=labels, target_names=classes, output_dict=True, zero_division=0),
    }


@torch.inference_mode()
def evaluate(model, loader, device):
    model.eval()
    truth, probs = [], []
    for x, y in loader:
        truth.append(y.numpy())
        probs.append(model(x.to(device)).softmax(dim=1).cpu().numpy())
    return np.concatenate(truth), np.concatenate(probs)


def write_results(out, name, truth, probs, classes, ids, coords):
    report = metrics(truth, probs, classes)
    (out / f'{name}_metrics.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    pred = probs.argmax(axis=1)
    matrix = confusion_matrix(truth, pred, labels=np.arange(len(classes)))
    with (out / f'{name}_confusion.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(['true / predicted', *classes])
        writer.writerows([label, *row] for label, row in zip(classes, matrix))
    with (out / f'{name}_predictions.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(['id', 'longitude', 'latitude', 'true_species', 'predicted_species', 'confidence'])
        for identifier, coord, actual, guess, scores in zip(ids, coords, truth, pred, probs):
            writer.writerow([identifier, *coord, classes[actual], classes[guess], float(scores[guess])])
    print(name, {k: v for k, v in report.items() if k != 'classification_report'}, flush=True)


def run(args):
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    manifest = json.loads((args.data / 'manifest.json').read_text(encoding='utf-8'))
    classes = manifest['classes']
    raw = np.load(args.data / 'x.npy', mmap_mode='r')
    y = np.load(args.data / 'y.npy')
    coords = np.load(args.data / 'coords.npy')
    ids = np.load(args.data / 'ids.npy')
    if raw.shape != (len(y), 8, 15, 5, 5) or len(classes) != 19:
        raise ValueError('Expected the team prepared dataset with 8 months, 15 channels and 19 classes.')
    digest = hashlib.sha256()
    for array in (raw, y, coords):
        digest.update(memoryview(array).cast('B'))
    if digest.hexdigest() != manifest['fingerprint']:
        raise ValueError('The prepared arrays do not match the dataset fingerprint in manifest.json.')
    if args.reference is not None:
        reference = json.loads((args.reference / 'manifest.json').read_text(encoding='utf-8'))
        for key in ('fingerprint', 'classes', 'bands', 'months'):
            if reference[key] != manifest[key]:
                raise ValueError(f'{key} differs from the recorded team dataset.')
        with np.load(args.reference / 'splits.npz') as expected, np.load(args.data / 'splits.npz') as actual:
            if set(expected.files) != set(actual.files) or any(
                not np.array_equal(expected[key], actual[key]) for key in expected.files
            ):
                raise ValueError('Split indices differ from the recorded team dataset.')
    normalization_file = (args.reference or args.data) / 'normalization.npz'
    with np.load(normalization_file) as norm:
        mean, std = norm['mean'], norm['std']

    loaders, splits = {}, {}
    split_file = args.data / 'splits.npz'
    with np.load(split_file) as saved_splits:
        for name in ('train', 'val', 'test'):
            indices = saved_splits[name]
            patches, available = [], []
            for start in range(0, len(indices), 1024):
                x, usable = prepare_batch(raw[indices[start:start + 1024]], mean, std)
                patches.append(x[usable])
                available.append(usable)
            indices = indices[np.concatenate(available)]
            if not len(indices):
                raise ValueError(f'No usable patches in {name}.')
            splits[name] = indices
            dataset = TensorDataset(torch.from_numpy(np.concatenate(patches)), torch.from_numpy(y[indices]))
            loaders[name] = DataLoader(dataset, batch_size=args.batch_size, shuffle=name == 'train')

    args.output.mkdir(parents=True, exist_ok=False)
    config = dict(dataset_fingerprint=manifest['fingerprint'],
                  splits_sha256=hashlib.sha256(split_file.read_bytes()).hexdigest(),
                  normalization_sha256=hashlib.sha256(normalization_file.read_bytes()).hexdigest(),
                  split_counts={name: len(split) for name, split in splits.items()},
                  classes=classes, months=manifest['months'], bands=manifest['bands'],
                  seed=args.seed, batch_size=args.batch_size, learning_rate=args.lr,
                  max_epochs=args.epochs, patience=args.patience, augmentation=args.augment)
    (args.output / 'config.json').write_text(json.dumps(config, indent=2), encoding='utf-8')
    print(config['split_counts'], str(device), flush=True)
    model = SpatialCNN(len(classes)).to(device)
    counts = np.bincount(y[splits['train']], minlength=len(classes))
    weights = np.sqrt(counts.mean() / counts)
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32, device=device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    history, best, best_epoch = [], -1.0, 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_sum, weight_sum = 0.0, 0.0
        for x, target in loaders['train']:
            x, target = x.to(device), target.to(device)
            if args.augment:
                x = x.rot90(int(torch.randint(4, ()).item()), dims=(-2, -1))
                if torch.rand(()).item() < 0.5:
                    x = x.flip(-1)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(x), target)
            loss.backward()
            optimizer.step()
            weight = float(criterion.weight[target].sum())
            loss_sum += float(loss.detach()) * weight
            weight_sum += weight
        truth, probs = evaluate(model, loaders['val'], device)
        scores = metrics(truth, probs, classes)
        score = scores['macro_f1']
        row = dict(epoch=epoch, train_loss=loss_sum / weight_sum,
                   val_accuracy=scores['accuracy'], val_macro_f1=score)
        history.append(row)
        print(json.dumps(row), flush=True)
        if score > best:
            best, best_epoch = score, epoch
            torch.save(dict(model=model.state_dict(), selected_epoch=epoch, classes=classes,
                            bands=manifest['bands'], months=manifest['months'],
                            hierarchy=manifest['hierarchy'], mean=torch.from_numpy(mean), std=torch.from_numpy(std)),
                       args.output / 'best.pt')
        if epoch - best_epoch >= args.patience:
            break

    (args.output / 'history.json').write_text(json.dumps(history, indent=2), encoding='utf-8')
    checkpoint = torch.load(args.output / 'best.pt', map_location=device, weights_only=True)
    model.load_state_dict(checkpoint['model'])
    for name in ('val', 'test'):
        truth, probs = evaluate(model, loaders[name], device)
        subset = splits[name]
        write_results(args.output, name, truth, probs, classes, ids[subset], coords[subset])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('data/prepared'))
    parser.add_argument('--reference', type=Path, help='Verify arrays against the recorded team metadata.')
    parser.add_argument('--output', type=Path, default=Path('runs/spatial_cnn'))
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--patience', type=int, default=5)
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--augment', action='store_true')
    run(parser.parse_args())
