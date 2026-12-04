"""Run fixed-final-epoch training on saved cross-validation splits."""
import argparse
from copy import deepcopy
import csv
from datetime import datetime
from pathlib import Path

import numpy as np

from .training import (calculate_metrics, create_optimizer, make_loader,
                       make_model, predict_scores, seed_all, train_epoch)


METRIC_NAMES = [
    'accuracy', 'precision', 'recall', 'specificity',
    'f1', 'auroc', 'ap', 'mcc',
]


def load_fixed_splits(pair_path):
    with pair_path.open(encoding='utf-8', newline='') as handle:
        rows = list(csv.DictReader(handle, delimiter='\t'))
    pairs = [r['pair_id'] for r in rows]
    labels = [int(r['label']) for r in rows]
    canonical = dict(zip(pairs, labels))
    index = {p: i for i, p in enumerate(pairs)}
    if len(canonical) != len(pairs) or set(labels) != {0, 1}:
        raise ValueError('Expected unique pairs and both classes')
    splits, tested = [], set()
    for fold in range(1, 6):
        groups = []
        for split in ('train', 'test'):
            file = (
                pair_path.parent
                / 'splits'
                / f'fold_{fold}'
                / f'{split}_pairs.txt'
            )
            entries = [
                line.split()
                for line in file.read_text(encoding='utf-8').splitlines()
            ]
            duplicate_pairs = len({p for p, _ in entries}) != len(entries)
            invalid_labels = any(
                canonical.get(pair) != int(label)
                for pair, label in entries
            )
            if duplicate_pairs or invalid_labels:
                raise ValueError(f'Invalid pairs or labels in {file}')
            groups.append([index[p] for p, _ in entries])
        train, test = map(set, groups)
        if train & test or train | test != set(index.values()) or test & tested:
            raise ValueError(f'Inconsistent fold {fold}')
        tested.update(test)
        splits.append(tuple(groups))
    if tested != set(index.values()):
        raise ValueError('Every pair must be tested once')
    return pairs, labels, splits


def threshold_tag(value):
    precise = f"{value:.10f}".rstrip('0').rstrip('.')
    return f"threshold_{precise}".replace('.', 'p')


def validate_thresholds(values):
    thresholds = [round(float(value), 10) for value in values]
    if not thresholds or any(not 0 < value < 1 for value in thresholds):
        raise ValueError('threshold_candidates must be inside (0, 1)')
    if len(set(thresholds)) != len(thresholds):
        raise ValueError('threshold_candidates contains duplicates')
    return thresholds


def write_tsv(path, rows):
    rows = list(rows)
    if not rows:
        raise ValueError(f'No rows for {path}')
    with open(path, 'w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(
            handle, fieldnames=rows[0].keys(), delimiter='\t'
        )
        writer.writeheader()
        writer.writerows(rows)


def build_prediction_rows(fold, pairs, labels, values, threshold, epoch):
    return [
        dict(
            Fold=fold,
            Protein1_ID=pair.split('_', 1)[0],
            Protein2_ID=pair.split('_', 1)[1],
            Predicted_Probability=value,
            True_Label=label,
            Predicted_Label=int(value >= threshold),
            Threshold=threshold,
            Selected_Epoch=epoch,
        )
        for pair, label, value in zip(pairs, labels, values)
    ]


def save_pair_split(directory, name, pairs, labels):
    with open(directory / f'{name}_pairs.txt', 'w', encoding='utf-8') as handle:
        for pair, label in zip(pairs, labels):
            handle.write(f'{pair}\t{label}\n')


def train_cross_validation(config, pairs, labels, splits, root, device):
    """Train each fold and return held-out predictions in fold order."""
    import torch

    settings = config['train']
    epochs = int(settings['epoch'])
    shared = root / 'shared_training'
    shared.mkdir()
    seed_all(int(settings['seed']))
    fold_results = []
    shared_predictions = []

    for fold, (fit_idx, test_idx) in enumerate(splits, 1):
        fold_dir = shared / f'fold_{fold}'
        fold_dir.mkdir()
        fit_pairs = [pairs[index] for index in fit_idx]
        fit_labels = [labels[index] for index in fit_idx]
        test_pairs = [pairs[index] for index in test_idx]
        test_labels = [labels[index] for index in test_idx]

        save_pair_split(fold_dir, 'train', fit_pairs, fit_labels)
        save_pair_split(fold_dir, 'test', test_pairs, test_labels)
        train_loader = make_loader(fit_pairs, fit_labels, config, shuffle=True)
        test_loader = make_loader(test_pairs, test_labels, config)
        model = make_model(config, device)
        optimizer = create_optimizer(model, config)
        history = []

        for epoch in range(1, epochs + 1):
            loss = train_epoch(model, train_loader, optimizer, config, device)
            history.append(dict(fold=fold, epoch=epoch, **loss))
            if epoch == 1 or epoch == epochs or epoch % 10 == 0:
                print(
                    f'fold={fold} epoch={epoch}/{epochs} '
                    f'loss={loss["loss"]:.5f}',
                    flush=True,
                )

        write_tsv(fold_dir / 'training_history.tsv', history)
        checkpoint = fold_dir / f'fold_{fold}_epoch_{epochs}_model.pkl'
        torch.save(
            dict(
                model_state_dict=model.state_dict(),
                epoch=epochs,
                threshold=float(settings['threshold']),
                config=config,
                selection='fixed_final_epoch',
            ),
            checkpoint,
        )

        actual_labels, values = predict_scores(model, test_loader, device)
        if actual_labels != test_labels:
            raise RuntimeError('Test prediction order changed')
        fold_results.append((fold, test_pairs, test_labels, values))
        shared_predictions.extend(
            build_prediction_rows(
                fold,
                test_pairs,
                test_labels,
                values,
                float(settings['threshold']),
                epochs,
            )
        )

    write_tsv(shared / 'outer_oof_predictions.tsv', shared_predictions)
    return fold_results


def evaluate_threshold(fold_results, threshold, epochs, root):
    directory = root / threshold_tag(threshold)
    directory.mkdir()
    summaries = []
    predictions = []

    for fold, test_pairs, test_labels, values in fold_results:
        fold_dir = directory / f'fold_{fold}'
        fold_dir.mkdir()
        summaries.append(
            dict(
                fold=fold,
                epoch=epochs,
                evaluation_threshold=threshold,
                **calculate_metrics(test_labels, values, threshold),
            )
        )
        current = build_prediction_rows(
            fold, test_pairs, test_labels, values, threshold, epochs
        )
        predictions.extend(current)
        write_tsv(fold_dir / f'fold_{fold}_predictions.tsv', current)

    write_tsv(directory / 'outer_per_fold_metrics.tsv', summaries)
    write_tsv(directory / 'outer_oof_predictions.tsv', predictions)
    pooled = calculate_metrics(
        [row['True_Label'] for row in predictions],
        [row['Predicted_Probability'] for row in predictions],
        threshold,
    )
    summary = [
        dict(
            threshold=threshold,
            metric=name,
            mean=float(np.mean([row[name] for row in summaries])),
            sd=float(np.std([row[name] for row in summaries], ddof=1)),
            pooled=pooled[name],
        )
        for name in METRIC_NAMES
    ]
    write_tsv(directory / 'outer_summary.tsv', summary)
    return summary


def main(config_path, validate_only=False, device_name=None):
    from .utils import get_config, save_source_code, select_device
    config_path = Path(config_path).resolve()
    config = get_config(str(config_path))
    pairs, labels, splits = load_fixed_splits(
        Path(config['data']['pair_path'])
    )
    print('Test fold sizes:', [len(test) for _, test in splits], flush=True)
    if validate_only:
        return
    settings = config['train']
    thresholds = validate_thresholds(settings['threshold_candidates'])
    epochs = config.get('sensitivity_epochs', [settings['epoch']])
    invalid_epochs = (
        not epochs
        or len(set(epochs)) != len(epochs)
        or any(type(epoch) is not int or epoch < 1 for epoch in epochs)
    )
    if invalid_epochs:
        raise ValueError('Epoch counts must be unique positive integers')
    device = select_device(device_name)
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    root = Path(config['output']['model_save_dir']) / timestamp
    root.mkdir(parents=True, exist_ok=False)
    for epoch in epochs:
        current = deepcopy(config)
        current['train']['epoch'] = epoch
        folder = root if len(epochs) == 1 else root / f'epoch_{epoch}'
        folder.mkdir(exist_ok=True)
        save_source_code(
            str(folder),
            str(config_path),
            current,
            str(Path(__file__).parent),
        )
        values = train_cross_validation(
            current, pairs, labels, splits, folder, device
        )
        for threshold in thresholds:
            evaluate_threshold(values, threshold, epoch, folder)
    print(f'Completed: {root}')
    return root


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--validate-only', action='store_true')
    parser.add_argument(
        '--device',
        help='Override the automatically selected torch device',
    )
    args = parser.parse_args()
    main(args.config, args.validate_only, args.device)


if __name__ == '__main__':
    cli()
