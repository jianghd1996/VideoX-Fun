# Direct control + coverage mask + GT endpoints

Branch: `experiment/control-mask-gt-endpoints`.

This experiment deliberately uses control coverage in the four condition-mask
channels. It is a separate conditioning convention from the original pretrained
GT availability mask.

## Run training

```bash
sh scripts/wan2.2_fun/train_control_lora.sh
```

The script uses GPUs 4,5,6,7 (four processes), with:

- Model: `/mnt/DataPart/jianghongda/Models/Diffusion_Transformer/Wan2.2-Fun-5B-Control`
- Videos: `/mnt/DataPart/jianghongda/dataset/livephoto`
- Metadata: `/mnt/DataPart/jianghongda/VideoX-Fun-dev/VideoX-Fun-Control-mask-adapter/datasets/dataset_single.json`
- Output: `output_dir_wan2.2_fun_control_mask_gt_endpoints`
- Mode: `--train_mode=control_ref --add_inpaint_info --control_mask_gt_endpoints`

Only LoRA parameters train in this mode. The inherited CNN adapter is frozen,
bypassed and excluded from LoRA checkpoints. Start this experiment from the base
model; the launch script does not resume an earlier experiment.

## Signals

After shared video sampling, resizing/cropping and any frame-count truncation:

1. Keep the current GT clip's first and last RGB frames. Normalize RGB to
   [-1, 1] and replace all interior frames with zero in that normalized space.
2. Encode the complete masked video with the frozen VAE's posterior `mode()`,
   matching the inference pipeline's `prepare_mask_latents`. This produces 48
   condition channels over the whole latent timeline. The endpoint frames are
   not encoded separately and then copied into an otherwise zero latent tensor.
3. Encode the control video directly with the VAE's posterior `mode()`: 48
   channels. Pack its coverage mask (0..1) into four channels using the existing
   first-frame repetition, temporal packing and latent-resolution resize.
4. Concatenate in this exact order:

| patch input | channels |
| --- | ---: |
| noisy GT latent | 48 |
| direct control latent | 48 |
| packed control coverage mask | 4 |
| VAE-encoded GT endpoint video | 48 |
| total | 148 |

The temporary GT availability mask is used to construct the VAE input and the
existing Wan5B first-latent anchor/timestep behavior. It is not concatenated into
the main input. The tail is supplied through the complete condition latent, not
hard-clamped as an independently encoded last-frame latent.

The existing 10% joint dropout of control+coverage remains in training. The GT
endpoints are always provided. No additional reference-image tokens are used.
The 100-channel condition bypasses the model's 104-channel CNN adapter path.

## Validation and inference

Validation samples GT, control and coverage on the same time grid, reverses them
together when selected, and only then extracts GT endpoints. It calls
`get_image_to_video_latent` as in
`examples/wan2.2_fun/predict_v2v_control_5b.py`, then invokes:

```python
sample = pipeline(
    prompt,
    num_frames=video_length,
    video=inpaint_video,
    mask_video=inpaint_video_mask,  # 0 at endpoints, 255 inside
    control_video=control_video,
    control_mask=coverage_video,   # [B, 1, F, H, W], 0..1 (or 0..255)
    control_mask_gt_endpoints=True,
    # usual resolution, generator and sampling arguments...
).videos
```

Use the same flag for later inference with the experiment's checkpoints.
The pipeline checks endpoint-mask semantics and the 52+48 condition-channel
layout. It omits the GT mask channels and does not create a separate reference
token prefix. This mode requires a 148-input / 48-output Wan2.2-5B-Control model.

Existing adapter-mode behavior is still selected when the new flag is absent.
