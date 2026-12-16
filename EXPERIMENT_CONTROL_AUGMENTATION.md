# Control-only random masking and paired validation

Branch: `experiment/control-mask-gt-endpoints-random-control`.
Based on `experiment/control-mask-gt-endpoints`. The 148-channel input remains:

`noise48 + direct-control48 + coverage4 + GT-endpoint-condition48`.

## Training

Run `sh scripts/wan2.2_fun/train_control_lora.sh`.

- GPUs: 6,7, two processes; existing model/data paths are retained.
- `--control_random_mask_prob=0.5`: use the existing `get_random_mask` sampler
  on each selected control clip. It includes spatial holes, missing frames,
  first/last-conditioned patterns and fully missing control.
- The same pixel mask removes control RGB and coverage before VAE encoding.
  RGB is black (0 in [0,1], -1 in normalized [-1,1]); coverage becomes 0.
  Existing coverage holes stay missing.
- GT is never passed to this augmentation. GT appearance conditions always
  keep the current sampled clip's first and last frames, and use full-video
  posterior-mode VAE encoding as before.
- The original 10% joint latent control/coverage dropout still applies.
- Set `--control_random_mask_prob=0` to disable additional masking.
- Output: `output_dir_wan2.2_fun_control_mask_gt_endpoints_aug`.
- Learning rate: `2e-5`, intended for continuation from the previous endpoint LoRA.

The script resumes from the existing endpoint LoRA at step6000 (seed41); change this path if needed:

```bash
  --resume_from_checkpoint="output_dir_wan2.2_fun_control_mask_gt_endpoints/checkpoint-6000.safetensors" \
```

PEFT resume uses PEFT's official state-dict key mapping and checks all LoRA keys
and tensor shapes. Saved keys without `.default` therefore restore correctly.
A standalone safetensors checkpoint restores weights and global step, with a
fresh optimizer/scheduler. Directory checkpoints retain the existing state
restore behavior. Epoch/step limits remain total limits; increase them if the
old run has already reached the configured end.

## Exactly two validation cases per validation step

The launch script configures:

```bash
  --external_validation_dir="/mnt/DataPart/jianghongda/VideoX-Fun-dev/test_data/B007_物_3images" \
  --validation_control_random_mask \
```

Each validation selects one training case followed by one external case.
On ordinary DDP only rank0 generates the pair; the other ranks wait.
Sharded modes run matching forwards on all ranks and only rank0 saves.
Repeated epoch/step callbacks at the same global step are deduplicated.

Each external case must contain:

```text
st.jpg
ed.jpg
gs_render.mp4
gs_render_mask.mp4
prompt.txt
```

The two render streams must have matching frame counts and FPS. They are
sampled on a shared time grid. A reverse operation reverses both streams and
swaps st/ed together. The case's own UTF-8 prompt is passed to validation.
External data is only read by validation and never added to training metadata.

Validation control masking uses the same probability/sampler as training.
Remove `--validation_control_random_mask` to test original unmasked controls.
CPU random-mask RNG is temporarily seeded and restored, so validation does not
change subsequent training random masks.

Outputs and same-name JSON metadata are written under `sample/`:

- `sample-STEP-train-idxN.mp4`:
  GT | augmented Control | augmented Coverage | Inpaint GT | Generated.
- `sample-STEP-external-CASE.mp4`:
  augmented Control | augmented Coverage | Inpaint GT | Generated.

External cases have no full GT video, so the renderer is never shown as GT.
Metadata records source case, prompt, seed, reversal, panel order and additional
control removal fraction. Sampling remains 8 steps and CFG=4.5.

## Checks

```bash
python tests/test_control_augmentation.py
```

CPU tests cover shared RGB/mask removal, normalization parity, untouched GT,
validation RNG preservation, the original random-mask sampler, paired video
reading/reversal, and actual PEFT checkpoint-key restoration.
Full GPU training requires the local model and datasets.
