"""The paired data, optimization and selection routines used by the preprint."""

import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch

from contrast_fusion.flat_detail_loss import flat_detail_penalty
from contrast_fusion.layer_losses import STRENGTH, layer_losses, make_layer_weights, weighted_penalty

sys.path.insert(0, str(Path(__file__).resolve().parent / 'contrast_fusion'))
from train_early_stop import save_checkpoint
import upgrade

BATCH_SIZE, SHUFFLE, PATIENCE = 64, 1741, 14
MIN_DELTA, LEARNING_RATE = 1.5e-5, 0.0007


def paired_hard(count, seed, mode, blank):
    repeats = []
    rng = np.random.default_rng(seed + 500000)

    def paired(target, random, kind):
        original, sampled = upgrade_corrupt(target, random, kind, repeat_rng=rng, repeats=1)
        repeats.append(sampled[0])
        return original

    upgrade_corrupt = upgrade.corrupt
    with patch.object(upgrade, 'corrupt', paired):
        noisy, target, labels = upgrade.hard(count, seed, mode, blank)
    return noisy, torch.from_numpy(np.stack(repeats))[:, None], target, labels


def features(noisy):
    return torch.cat([upgrade.inputs(chunk) for chunk in noisy.split(160)])


def prepare(counts, seed, device):
    groups = []
    for offset, mode in enumerate(('fixed', 'mixed')):
        noisy, truth = upgrade.dataset(counts[0], seed + offset, mode)
        regular = features(noisy)
        groups.append((regular, regular, truth, upgrade.weights(truth), torch.full_like(truth, -1, dtype=torch.int8)))
        for index, blank in enumerate((False, True), start=1):
            noisy, repeat, truth, labels = paired_hard(counts[index], seed + 100 * index + offset, mode, blank)
            groups.append((features(noisy), features(repeat), truth, upgrade.weights(truth, labels),
                           torch.from_numpy(labels.astype(np.int8))[:, None]))
        print(f'Prepared paired {mode} data for seed {seed}', flush=True)
    return tuple(torch.cat(parts).to(device, memory_format=torch.channels_last) for parts in zip(*groups))


def epoch(net, data, optimizer=None, generator=None, candidate=False, extra_penalty=None):
    image, repeated, target, weights, labels = data
    training = optimizer is not None
    net.train(training)
    order = torch.randperm(len(image), device=image.device, generator=generator) if training else None
    totals = torch.zeros(2, device=image.device)
    with torch.set_grad_enabled(training):
        for start in range(0, len(image), BATCH_SIZE):
            end = min(start + BATCH_SIZE, len(image))
            ids = order[start:end] if training else slice(start, end)
            pred = net(image[ids])
            prior = upgrade.lossfn(pred, target[ids], weights[ids])
            penalty = prior.new_zeros(())
            if candidate or not training:
                layer_weights = make_layer_weights(labels[ids], pred.dtype)
                losses = layer_losses(pred, target[ids], layer_weights, net(repeated[ids]))
                penalty = STRENGTH * weighted_penalty(losses)
            if extra_penalty is not None:
                penalty = penalty + extra_penalty(pred, target[ids], labels[ids])
            if training:
                optimizer.zero_grad(set_to_none=True)
                (prior + penalty).backward()
                optimizer.step()
            totals += (end - start) * torch.stack((prior.detach(), penalty.detach()))
    return (totals / len(image)).tolist()


def fit(name, train, validation, initial, device, output, epochs, *, step_fn=epoch, learning_rate=LEARNING_RATE,
        candidate=None, shuffle_seed=SHUFFLE):
    if candidate is None:
        candidate = name == 'layer_loss'
    net = upgrade.Fusion().to(device, memory_format=torch.channels_last)
    net.load_state_dict(initial)
    optimizer = torch.optim.AdamW(net.parameters(), lr=learning_rate)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=4,
                                                          threshold=MIN_DELTA, threshold_mode='abs', min_lr=1e-5)
    generator = torch.Generator(device=device).manual_seed(shuffle_seed)
    checkpoint = output / ('best.pt' if candidate else 'control.pt')
    save_checkpoint(net, checkpoint)
    prior, auxiliary = step_fn(net, validation)
    best = progress = prior + auxiliary
    best_epoch = last_progress = 0
    history = [{'epoch': 0, 'validation_loss': best, 'validation_base': prior, 'validation_layers': auxiliary}]
    reason = 'epoch_limit'
    for step in range(1, epochs + 1):
        train_base, train_layers = step_fn(net, train, optimizer, generator, candidate=candidate)
        prior, auxiliary = step_fn(net, validation)
        val = prior + auxiliary
        if not np.isfinite([train_base, train_layers, val]).all():
            raise RuntimeError(f'{name} produced a nonfinite loss at epoch {step}')
        lr = optimizer.param_groups[0]['lr']
        scheduler.step(val)
        if val < best:
            best, best_epoch = val, step
            save_checkpoint(net, checkpoint)
        if val < progress - MIN_DELTA:
            last_progress, progress = step, val
        record = {'epoch': step, 'train_loss': train_base + train_layers, 'validation_loss': val,
                  'validation_base': prior, 'validation_layers': auxiliary, 'lr': lr, 'best_epoch': best_epoch}
        history.append(record)
        print(name, json.dumps(record), flush=True)
        if step - last_progress >= PATIENCE:
            reason = 'validation_plateau'
            break
    net.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True))
    return net.eval(), history, best_epoch, reason


def training_step(net, data, optimizer=None, generator=None, candidate=False):
    extra = flat_detail_penalty if optimizer is None or candidate else None
    return epoch(net, data, optimizer, generator, candidate=True, extra_penalty=extra)
