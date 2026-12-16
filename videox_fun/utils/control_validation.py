"""Read paired train/external validation cases without loading diffusion models."""

from pathlib import Path
import random

import cv2
import numpy as np
from PIL import Image
import torch


EXTERNAL_FILES = ("st.jpg", "ed.jpg", "gs_render.mp4", "gs_render_mask.mp4", "prompt.txt")


def discover_external_cases(root):
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"External validation directory not found: {root}")
    cases = [path for path in sorted(root.iterdir()) if path.is_dir()
             and all((path / name).is_file() for name in EXTERNAL_FILES)]
    if not cases:
        raise ValueError(f"No complete external cases under {root}; expected {EXTERNAL_FILES}")
    return cases


def _video_info(path):
    cap = cv2.VideoCapture(str(path))
    try:
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    finally:
        cap.release()
    if count < 1 or min(width, height) < 1:
        raise ValueError(f"No readable video frames: {path}")
    return count, fps if fps > 0 else 1.0, width, height


def _read_frames(path, indices, size, is_mask=False):
    cap = cv2.VideoCapture(str(path))
    frames = []
    try:
        for index in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))
            ok, frame = cap.read()
            if not ok:
                raise ValueError(f"Cannot read frame {index}: {path}")
            if is_mask:
                frame = cv2.resize(frame.max(axis=-1), size, interpolation=cv2.INTER_NEAREST)
            else:
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frame = cv2.resize(frame, size, interpolation=cv2.INTER_LINEAR)
            frames.append(frame)
    finally:
        cap.release()
    values = torch.from_numpy(np.stack(frames)).float() / 255.0
    return values.unsqueeze(0).unsqueeze(0) if is_mask else values.permute(3, 0, 1, 2).unsqueeze(0)


def _load_videos(control_path, mask_path, frames, target_height, align, gt_path=None):
    paths = ([gt_path] if gt_path is not None else []) + [control_path]
    has_mask = bool(mask_path and Path(mask_path).is_file())
    if has_mask:
        paths.append(mask_path)
    infos = [_video_info(path) for path in paths]
    control_info = infos[1 if gt_path is not None else 0]
    width, height = control_info[2:]
    target_h = max(align[0], target_height // align[0] * align[0])
    target_w = max(align[1], int(target_h * width / height) // align[1] * align[1])
    if gt_path is None and has_mask:
        # st/ed refer to the complete render clip, so don't silently truncate it
        # to the duration of an unrelated mask stream.
        if infos[0][:2] != infos[1][:2]:
            raise ValueError("External control and mask must share frame count and FPS")
    duration = min((info[0] - 1) / info[1] for info in infos)
    times = np.linspace(0, duration, frames)
    videos = [_read_frames(path, np.clip(np.rint(times * info[1]).astype(np.int64), 0, info[0] - 1),
                           (target_w, target_h), is_mask=has_mask and index == len(paths) - 1)
              for index, (path, info) in enumerate(zip(paths, infos))]
    gt = videos[0] if gt_path is not None else None
    control = videos[1 if gt_path is not None else 0]
    mask = videos[-1] if has_mask else torch.ones(1, 1, frames, target_h, target_w)
    return gt, control, mask


def _endpoint_image(video, index):
    return Image.fromarray((video[0, :, index].permute(1, 2, 0).numpy() * 255)
                           .round().clip(0, 255).astype(np.uint8))


def load_train_validation_case(dataset, index, frames, target_height, align, reverse=False):
    record = dataset.dataset[index]
    def resolve(key):
        value = record.get(key, "")
        return str(Path(dataset.data_root or "") / value) if value else ""
    gt, control, mask = _load_videos(resolve("control_file_path"), resolve("mask_file_path"),
                                    frames, target_height, align, gt_path=resolve("file_path"))
    if reverse:
        gt, control, mask = [torch.flip(value, [2]) for value in (gt, control, mask)]
    return dict(split="train", name=f"idx{index}", prompt=record.get("text", ""),
                gt=gt, control=control, coverage=mask,
                start=_endpoint_image(gt, 0), end=_endpoint_image(gt, -1),
                reversed=reverse, source=resolve("file_path"))


def load_external_validation_case(case, frames, target_height, align, reverse=False):
    case = Path(case)
    _, control, mask = _load_videos(case / "gs_render.mp4", case / "gs_render_mask.mp4",
                                    frames, target_height, align)
    size = (control.shape[-1], control.shape[-2])
    with Image.open(case / "st.jpg") as image:
        start = image.convert("RGB").resize(size, Image.Resampling.BILINEAR)
    with Image.open(case / "ed.jpg") as image:
        end = image.convert("RGB").resize(size, Image.Resampling.BILINEAR)
    if reverse:
        control, mask = torch.flip(control, [2]), torch.flip(mask, [2])
        start, end = end, start
    return dict(split="external", name=case.name,
                prompt=(case / "prompt.txt").read_text(encoding="utf-8-sig").strip(),
                gt=None, control=control, coverage=mask, start=start, end=end,
                reversed=reverse, source=str(case))


def iter_endpoint_validation_cases(dataset, external_root, frames, target_height,
                                   align, seed, logger):
    """Exactly one readable training case followed by one external case."""
    rng = random.Random(seed)
    train_indices = list(range(len(dataset.dataset)))
    rng.shuffle(train_indices)
    for index in train_indices[:20]:
        try:
            sample = load_train_validation_case(dataset, index, frames, target_height,
                                                align, rng.random() < 0.5)
        except (ValueError, OSError) as error:
            logger.warning(f"Skipping training validation case {index}: {error}")
            continue
        yield sample
        del sample
        break
    else:
        raise ValueError("No readable training validation case in 20 attempts")
    cases = discover_external_cases(external_root)
    rng.shuffle(cases)
    for case in cases:
        try:
            sample = load_external_validation_case(case, frames, target_height,
                                                   align, rng.random() < 0.5)
        except (ValueError, OSError) as error:
            logger.warning(f"Skipping external validation case {case}: {error}")
            continue
        yield sample
        del sample
        break
    else:
        raise ValueError("No readable external validation case")
