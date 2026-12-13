"""Fine-tune the archived fusion model and evaluate untouched synthetic tests."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from scipy.ndimage import label

from upgrade import Fusion, dataset, hard, inputs, lossfn, metrics, weights


NOISE_MODES = ('fixed', 'mixed', 'novel')
COHORTS = ('regular', 'faint', 'blank')
SPLIT_SEEDS = {'train': 64000, 'validation': 74000, 'test': 84000}
ARCHIVED_CHECKPOINT = Path(__file__).with_name('contrast_model.pt')


def make_cohorts(split, counts, data_offset=0, modes=None):
    if modes is None:
        modes = NOISE_MODES if split == 'test' else NOISE_MODES[:2]
    for mode_index, mode in enumerate(modes):
        for cohort_index, (kind, count) in enumerate(zip(COHORTS, counts)):
            seed = SPLIT_SEEDS[split] + data_offset + 100 * mode_index + 10 * cohort_index
            if kind == 'regular':
                noisy, target = dataset(count, seed, mode)
                objects = None
            else:
                noisy, target, objects = hard(count, seed, mode, null=kind == 'blank')
            features = torch.cat([inputs(batch) for batch in noisy.split(192)])
            print(f'Prepared {split} {mode}/{kind} ({count} images)', flush=True)
            yield mode, kind, features, target, objects


def move_tensors(tensors, device):
    return tuple(t.to(device, memory_format=torch.channels_last) for t in tensors)


def run_batches(net, tensors, batch_size, optimizer=None):
    features, targets, pixel_weights = tensors
    net.train(optimizer is not None)
    total = torch.zeros((), device=features.device)
    indices = torch.randperm(len(features), device=features.device) if optimizer else None
    with torch.set_grad_enabled(optimizer is not None):
        for start in range(0, len(features), batch_size):
            stop = min(start + batch_size, len(features))
            batch = slice(start, stop) if indices is None else indices[start:stop]
            loss = lossfn(net(features[batch]), targets[batch], pixel_weights[batch])
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            total += loss.detach() * (stop - start)
    return total / len(features)


def save_checkpoint(net, path):
    temp = path.with_suffix('.tmp')
    torch.save({name: value.detach().cpu() for name, value in net.state_dict().items()}, temp)
    temp.replace(path)


def fit(args, device, archived):
    training_groups = [
        (features, targets, weights(targets, objects))
        for _, _, features, targets, objects in make_cohorts('train', args.train_counts, args.data_offset)
    ]
    train = move_tensors((torch.cat(group) for group in zip(*training_groups)), device)
    del training_groups
    validation = [
        move_tensors((features, targets, weights(targets, objects)), device)
        for _, _, features, targets, objects in make_cohorts('validation', args.validation_counts, args.data_offset)
    ]

    net = Fusion().to(device, memory_format=torch.channels_last)
    net.load_state_dict(archived)
    optimizer = torch.optim.AdamW(net.parameters(), lr=args.lr)
    schedule = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, factor=0.5, patience=4, threshold=args.min_delta,
        threshold_mode='abs', min_lr=1e-5,
    )

    def validation_score():
        return torch.stack([run_batches(net, group, args.batch_size) for group in validation]).mean().item()

    checkpoint = args.out / 'best.pt'
    save_checkpoint(net, checkpoint)
    best = reference = validation_score()
    best_epoch = last_progress = 0
    stop_reason = 'epoch_limit'
    history = [{'epoch': 0, 'validation_loss': best, 'source': 'archived'}]
    with (args.out / 'epochs.jsonl').open('w', encoding='utf-8') as log:
        for epoch in range(1, args.epochs + 1):
            train_loss = run_batches(net, train, args.batch_size, optimizer).item()
            val_loss = validation_score()
            if not np.isfinite([train_loss, val_loss]).all():
                raise RuntimeError(f'Non-finite loss at epoch {epoch}')
            lr = optimizer.param_groups[0]['lr']
            schedule.step(val_loss)
            if val_loss < best:
                best, best_epoch = val_loss, epoch
                save_checkpoint(net, checkpoint)
            if val_loss < reference - args.min_delta:
                reference, last_progress = val_loss, epoch
            record = {'epoch': epoch, 'train_loss': train_loss, 'validation_loss': val_loss,
                      'lr': lr, 'best_epoch': best_epoch}
            history.append(record)
            print(json.dumps(record), file=log, flush=True)
            print(json.dumps(record), flush=True)
            if epoch - last_progress >= args.patience:
                stop_reason = 'validation_plateau'
                break
    net.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True))
    return net.eval(), history, stop_reason, best_epoch


def faint_recall(prediction, target, masks):
    preserved = []
    for image, clean, mask in zip(prediction, target, masks):
        background = mask == 0
        for object_id in np.unique(mask[~background]):
            obj = mask == object_id
            clean_contrast = clean[obj].mean() - clean[background].mean()
            if abs(clean_contrast) >= 0.02:
                output_contrast = image[obj].mean() - image[background].mean()
                preserved.append(output_contrast / clean_contrast >= 0.5)
    return {'objects': len(preserved), 'objects_at_half_contrast': int(np.count_nonzero(preserved))}


def blank_metrics(prediction):
    false_structures = []
    for image in prediction:
        labels, _ = label(np.abs(image - np.median(image)) >= 0.075)
        false_structures.append(np.any(np.bincount(labels.ravel())[1:] >= 4))
    residual = prediction - prediction.mean(axis=(1, 2), keepdims=True)
    return {'blank_noise_rms': float(np.sqrt(np.mean(residual ** 2))),
            'false_structure_rate': float(np.mean(false_structures))}


def update_benchmark(benchmark, mode, kind, noisy, target, objects):
    benchmark.update(f'{mode}/{kind}'.encode())
    for array in (noisy, target, objects):
        if array is not None:
            benchmark.update(f'{array.dtype}:{array.shape}'.encode())
            benchmark.update(np.ascontiguousarray(array))


def evaluate(net, reference, args, device):
    old = Fusion().to(device, memory_format=torch.channels_last).eval()
    old.load_state_dict(reference)
    reference_name = 'previous' if args.compare else 'archived'
    results = {}
    panels = []
    benchmark = hashlib.sha256()
    with torch.inference_mode():
        for mode, kind, features, target, objects in make_cohorts('test', (args.test_count,) * 3):
            target = target[:, 0].numpy()
            gpu_features, = move_tensors((features,), device)
            outputs = {'noisy': features[:, 0].numpy(), 'ridge': features[:, 4].numpy()}
            update_benchmark(benchmark, mode, kind, outputs['noisy'], target, objects)
            for name, model in ((reference_name, old), ('fine_tuned', net)):
                outputs[name] = torch.cat([model(batch) for batch in gpu_features.split(args.batch_size)])[:, 0].cpu().numpy()
            group_results = results[f'{mode}/{kind}'] = {}
            for name, prediction in outputs.items():
                scores = metrics(prediction, target)
                if kind == 'faint':
                    scores.update(faint_recall(prediction, target, objects))
                if kind == 'blank':
                    scores.update(blank_metrics(prediction))
                group_results[name] = scores
            panels.append((f'{mode}/{kind}', [target[0], *(images[0] for images in outputs.values())]))

    canvas = Image.new('RGB', (100 + 5 * 150, 30 + len(panels) * 115), 'white')
    draw = ImageDraw.Draw(canvas)
    for column, heading in enumerate(('Target', 'Noisy', 'Ridge', reference_name.title(), 'Fine-tuned')):
        draw.text((104 + column * 150, 8), heading, fill='black')
    for row, (group, images) in enumerate(panels):
        draw.text((5, 34 + row * 115), group, fill='black')
        for column, image in enumerate(images):
            tile = Image.fromarray((255 * image.clip(0, 1)).astype(np.uint8))
            canvas.paste(tile.resize((144, 108), Image.Resampling.NEAREST), (104 + column * 150, 30 + row * 115))
    canvas.save(args.out / 'comparison.png')
    return results, benchmark.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    parser.add_argument('--compare', type=Path, help='Previous model for the held-out comparison')
    parser.add_argument('--seed', type=int, default=721, help='PyTorch training seed')
    parser.add_argument('--data-offset', type=int, default=0, help='Training and validation seed block in increments of 100000')
    parser.add_argument('--epochs', type=int, default=140)
    parser.add_argument('--patience', type=int, default=15)
    parser.add_argument('--min-delta', type=float, default=2e-5)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--train-counts', type=int, nargs=3, default=(1200, 600, 400), metavar='N')
    parser.add_argument('--validation-counts', type=int, nargs=3, default=(128, 96, 96), metavar='N')
    parser.add_argument('--test-count', type=int, default=160)
    args = parser.parse_args()
    if min(args.epochs, args.patience, args.batch_size, args.test_count,
           *args.train_counts, *args.validation_counts) <= 0 or args.lr <= 0 or args.min_delta < 0:
        parser.error('counts, epochs, patience, batch size and learning rate must be positive, and min-delta nonnegative')
    if args.device == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA is unavailable in this Python environment')
    if args.data_offset < 0 or args.data_offset % 100000:
        parser.error('data-offset must be a nonnegative multiple of 100000')

    device = torch.device(args.device)
    args.out.mkdir(parents=True)
    started = time.monotonic()
    torch.manual_seed(args.seed)
    archived = torch.load(ARCHIVED_CHECKPOINT, map_location='cpu', weights_only=True)
    reference = torch.load(args.compare, map_location='cpu', weights_only=True) if args.compare else archived
    hardware = torch.cuda.get_device_name(device) if device.type == 'cuda' else 'CPU'
    print(f'Training on {hardware} with PyTorch {torch.__version__}', flush=True)
    net, history, stop_reason, best_epoch = fit(args, device, archived)
    results, benchmark_sha256 = evaluate(net, reference, args, device)
    report = {'device': hardware, 'torch': torch.__version__, 'cuda': torch.version.cuda,
              'train_images': 2 * sum(args.train_counts), 'validation_images': 2 * sum(args.validation_counts),
              'test_images': len(results) * args.test_count, 'seeds': {
                  split: seed + (args.data_offset if split != 'test' else 0)
                  for split, seed in SPLIT_SEEDS.items()},
              'training_seed': args.seed, 'benchmark_sha256': benchmark_sha256,
              'stop_reason': stop_reason, 'best_epoch': best_epoch, 'patience': args.patience,
              'min_delta': args.min_delta, 'initial_lr': args.lr, 'batch_size': args.batch_size,
              'train_counts': args.train_counts, 'validation_counts': args.validation_counts,
              'test_count_per_cohort': args.test_count, 'history': history, 'test': results,
              'elapsed_seconds': time.monotonic() - started}
    if device.type == 'cuda':
        report['peak_vram_mib'] = torch.cuda.max_memory_allocated(device) / 2**20
    (args.out / 'metrics.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print(f'Selected epoch {best_epoch} ({stop_reason}) in {report["elapsed_seconds"]:.1f} seconds', flush=True)


if __name__ == '__main__':
    main()
