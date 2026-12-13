"""Inspect how the penalties respond to a missing line and a false stroke. No training required."""

import torch
from contrast_fusion.flat_detail_loss import flat_detail_penalty


def main():
    torch.set_num_threads(1)
    target = torch.full((1, 1, 48, 64), 0.55)
    labels = torch.zeros_like(target, dtype=torch.int64)
    p = torch.arange(9, 32)
    labels[0, 0, p, p] = 1
    target[labels == 1] -= 16 / 255
    erased, artifact = target.clone(), target.clone()
    erased[labels == 1] = 0.55
    artifact[0, 0, p, p + 21] += 16 / 255
    print(f"{'Estimate':<18} {'Flat term':>12} {'Line term':>12}")
    for label, image in [('Exact', target), ('Missing line', erased), ('False stroke', artifact)]:
        flat = flat_detail_penalty(image, target, labels, line_strength=0.0)
        line = flat_detail_penalty(image, target, labels, flat_strength=0.0)
        print(f'{label:<18} {float(flat):>12.7f} {float(line):>12.7f}')


if __name__ == '__main__':
    main()
