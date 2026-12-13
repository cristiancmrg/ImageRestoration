"""Train new multiscale and paired flat-detail models using locally generated experts."""

import argparse
import json
from pathlib import Path

import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--initial', type=Path, default=Path('contrast_fusion/contrast_model.pt'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    parser.add_argument('--layers', type=int, default=90, help='Multiscale stage epoch limit')
    parser.add_argument('--epochs', type=int, default=70, help='Paired continuation epoch limit')
    args = parser.parse_args()
    if min(args.layers, args.epochs) < 1:
        parser.error('Epoch limits must be positive')
    if not args.initial.is_file():
        parser.error('Generate the two experts, ridge coefficients and fusion weights as described in README.md')
    from training import fit, prepare, training_step

    device = torch.device(args.device)
    args.out.mkdir(parents=True, exist_ok=False)
    initial = torch.load(args.initial, map_location='cpu', weights_only=True)
    layer = args.out / 'multiscale'
    layer.mkdir()
    train = prepare((512, 384, 192), 275000, device)
    validation = prepare((80, 96, 56), 375000, device)
    net, trace, best, reason = fit('layer_loss', train, validation, initial, device, layer, args.layers)
    metadata = {'multiscale': dict(epochs=trace, selected=best, stop_reason=reason)}
    del train, validation
    train = prepare((448, 448, 288), 675000, device)
    validation = prepare((96, 120, 96), 775000, device)
    for name in ('control', 'joint'):
        _, trace, best, reason = fit(name, train, validation, net.state_dict(), device, args.out, args.epochs,
                                     step_fn=training_step, learning_rate=0.0004, candidate=name == 'joint')
        metadata[name] = dict(epochs=trace, selected=best, stop_reason=reason)
    (args.out / 'epochs.json').write_text(json.dumps(metadata, indent=2, allow_nan=False) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
