# ImageRestoration

Research code for **Constraining false structure in blind grayscale restoration**, Cristian Camargo, preprint 1.0 (2026).

A denoiser can smooth away a thin stroke or draw a plausible one on a blank field. This implementation measures both failures on synthetic grayscale images. It combines two frozen CNNs, a ridge estimate and a two-resolution residual network. Two supervised terms penalize variation in a known background and errors in the local signed contrast of a labeled line.

## Explore the restoration atlas

[Open the interactive atlas](https://cristiancamargo.com/research/image-restoration/atlas/) or [browse its standalone repository](https://github.com/cristiancmrg/image-restoration-atlas). Follow the original network and compare measured microscopy inputs, reconstructions and a 42-frame reference. The [first preprint](https://doi.org/10.5281/zenodo.25163957) and the [repeated-frame follow-up](https://doi.org/10.5281/zenodo.25397957) cover different experiments. The atlas labels the subsequent work as exploratory.

To open the pinned version locally, run `git submodule update --init -- atlas` and open `atlas/index.html`. The Python tests run independently. See [the atlas notices](https://github.com/cristiancmrg/image-restoration-atlas/blob/main/NOTICE) for the separate terms covering code, preprints and FMD-derived material.

## Try the penalties

Use Python 3.12 with [uv](https://docs.astral.sh/uv/). The example and tests run on the CPU without downloaded images or pretrained weights.

```sh
uv sync --locked
uv run --locked python demo.py
uv run --locked python -m unittest -v
```

The demo uses a 48 × 64 tile with one dark diagonal. Removing the line activates the line term. Drawing another stroke on a distant blank region activates the flatness term. The exact image has zero cost for both terms.

## Find the implementation

| Preprint section | Code |
| --- | --- |
| 2–3, scene generator and fixed and mixed noise experts | [train.py](blind_mixed_noise/train.py) |
| 3, ridge calibration and six-channel residual fusion | [fuse.py](blind_mixed_noise/fuse.py) and [upgrade.py](contrast_fusion/upgrade.py) |
| 3.3, separate periodic and weak-detail gates | [gated_restoration.py](contrast_fusion/gated_restoration.py) |
| 4, multiscale terms and native-resolution losses | [layer_losses.py](contrast_fusion/layer_losses.py) and [flat_detail_loss.py](contrast_fusion/flat_detail_loss.py) |
| 5–6, paired training, geometry and resampling | [training.py](training.py), [geometry_metrics.py](contrast_fusion/geometry_metrics.py) and [paired_effects.py](experiments/paired_effects.py) |
| 7.1, known-location observer and notch filter | [operating_points.py](experiments/operating_points.py) and [fourier.py](experiments/fourier.py) |
| 7.2, grayscale Mix objective adapted from [Zhao et al.](https://doi.org/10.1109/TCI.2016.2644865) | [benchmark_losses.py](experiments/benchmark_losses.py) |

## Train from synthetic data

Run these commands in order from the repository root. The first three stages write new weights, coefficients and diagnostic files beside their scripts. A repeated run replaces these generated files. Use fresh output directories for the last two stages. Full training can take considerable time on CPU.

```sh
uv run --locked python blind_mixed_noise/train.py
uv run --locked python blind_mixed_noise/fuse.py
uv run --locked python contrast_fusion/upgrade.py
uv run --locked python contrast_fusion/train_early_stop.py --device cpu --out runs/base
uv run --locked python train_joint.py --initial runs/base/best.pt --out runs/paired
```

The last stage first trains the multiscale checkpoint. It then starts two continuations from that checkpoint with identical examples and shuffle order. Both select epochs by the same joint validation objective. Inspect `runs/paired/epochs.json` for the selected epochs, `control.pt` for the multiscale continuation and `best.pt` for the joint model.

This release supports independent retraining. It omits the original model weights, calibration files and internal experiment history. The paper used archived checkpoints and a different software and hardware environment. Fresh runs can produce different numerical results.

## Optional inference patches

The patches in [incremental.py](contrast_fusion/incremental.py) accept aligned NumPy arrays of shape `(batch, 48, 64)` with intensities in [0, 1]. The three inputs below are the observed image, its joint prediction, and the prediction from the earlier reference fusion network. The paired control trained with the multiscale loss is a different model.

```python
from contrast_fusion.incremental import (
    protect_flat_regions, blend_strong_scenes, correct_half_shift,
)

supported = protect_flat_regions(observed, joint_prediction)
blended = blend_strong_scenes(supported, reference_prediction)
shift_trial = correct_half_shift(observed, blended)
# Alternative route from the same first stage, with a higher contrast threshold
conservative = blend_strong_scenes(supported, reference_prediction, conservative=True)
conservative_trial = correct_half_shift(observed, conservative)
```

Use the returned array at the stage you wish to evaluate. The first step relies on the nominal periodic carriers and 2 × 2 sampling grid. The second requires an additional CNN prediction. The last step tests a positive lower-half offset specific to the synthetic generator. A genuine brightness boundary can look like that offset. The first three stages together lost 1.22 percentage points of dark-line retention on the frozen regression set. The alternative branch raises the blend threshold from 0.21 to 0.40 to protect faint contrasts. All stages are optional and the original checkpoints stay unchanged.

## Reading the results

On the 1,440-image synthetic test, the joint objective reduced blank spatial RMS from 7.36 to 6.83 gray levels and improved dark-line contrast retention from 27.5% to 31.8%. Small connected artifacts became more frequent and overall fidelity declined. For detection at known positions with a 10% false-positive ceiling, the paired 95% interval for the change included zero on both test sets. This observer assumes known position and polarity.

On the final 2,160-image synthetic split, the conservative branch reduced MSE by 13.3% compared with the joint model alone. Blank spatial RMS fell from 6.72 to 5.92 gray levels. Dark-line retention stayed at 32.41%, and bright-line retention fell from 38.29% to 38.07%. These results depend on the simulator and archived weights. The code leaves the choice of patch to the caller.

## Citation and licensing

See [CITATION.cff](CITATION.cff) for the software and preprint citation. Code version 1.1.0 accompanies preprint version 1.0 and adds the optional inference patches to version 1.0.0.

The source is available under the [PolyForm Noncommercial License 1.0.0](LICENSE). See the [required notice](NOTICE). For commercial use outside the permitted purposes, request a separate license directly from [Cristian Camargo Filho](https://cristiancamargo.com/). The paper and its original figures use [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).
