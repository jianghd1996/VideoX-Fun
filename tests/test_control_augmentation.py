"""CPU tests for control-only masking, paired validation and PEFT warm starts."""
import ast
from pathlib import Path
from types import SimpleNamespace
import importlib.util
import logging
import random
import tempfile
import unittest

import cv2
import numpy as np
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[1]
def module(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result
condition = module("conditioning", "videox_fun/utils/control_mask_conditioning.py")
validation = module("validation", "videox_fun/utils/control_validation.py")
resume = module("resume", "videox_fun/utils/lora_resume.py")


class ControlTests(unittest.TestCase):
    def test_same_mask_black_rgb_and_zero_coverage_no_gt_mutation(self):
        rgb = torch.rand(2, 3, 5, 8, 12)
        gt = rgb.clone()
        coverage = torch.ones(2, 1, 5, 8, 12)
        coverage[:, :, :, :2] = 0
        original_coverage = coverage.clone()
        def sampler(shape):
            mask = torch.zeros(shape[0], 1, *shape[-2:], dtype=torch.uint8)
            mask[:, :, 2:6, 4:10] = 1
            return mask
        augmented, cov, removed = condition.apply_control_random_mask(
            rgb, coverage, sampler, probability=1)
        normalized, norm_cov, _ = condition.apply_control_random_mask(
            rgb * 2 - 1, coverage, sampler, probability=1, normalized_rgb=True)
        torch.testing.assert_close(normalized, augmented * 2 - 1)
        torch.testing.assert_close(norm_cov, cov)
        self.assertEqual(torch.count_nonzero(augmented[:, :, :, 2:6, 4:10]), 0)
        self.assertEqual(torch.count_nonzero(cov[:, :, :, 2:6, 4:10]), 0)
        torch.testing.assert_close(rgb, gt)
        torch.testing.assert_close(coverage, original_coverage)
        self.assertGreater(removed, 0)
        endpoint, _ = condition.make_endpoint_condition(gt)
        torch.testing.assert_close(endpoint[:, :, 0], gt[:, :, 0])
        torch.testing.assert_close(endpoint[:, :, -1], gt[:, :, -1])
        unchanged, _, removed = condition.apply_control_random_mask(rgb, coverage, sampler, probability=0)
        self.assertIs(unchanged, rgb)
        self.assertEqual(removed, 0)

    def test_seed_reproducible_and_does_not_change_training_rng(self):
        torch.manual_seed(31); np.random.seed(31); random.seed(31)
        before = (torch.get_rng_state().clone(), np.random.get_state(), random.getstate())
        def sample():
            return torch.randint(0, 9, (8,)), np.random.rand(8), random.random()
        with condition.control_mask_seed(123):
            a = sample()
        with condition.control_mask_seed(123):
            b = sample()
        torch.testing.assert_close(a[0], b[0])
        np.testing.assert_array_equal(a[1], b[1]); self.assertEqual(a[2], b[2])
        torch.testing.assert_close(torch.get_rng_state(), before[0])
        np.testing.assert_array_equal(np.random.get_state()[1], before[1][1])
        self.assertEqual(random.getstate(), before[2])

    def test_every_original_random_mask_mode_with_one_and_five_frames(self):
        # Execute the actual sampler without importing the dataset dependencies.
        tree = ast.parse((ROOT / "videox_fun/data/utils.py").read_text())
        node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "get_random_mask")
        scope = dict(torch=torch, np=np, random=random)
        exec(compile(ast.Module(body=[node], type_ignores=[]), "original_get_random_mask", "exec"), scope)
        for frames in (1, 5):
            rgb = torch.rand(1, 3, frames, 32, 32)
            coverage = torch.ones(1, 1, frames, 32, 32)
            for seed in range(50):
                with condition.control_mask_seed(seed):
                    a, c, _ = condition.apply_control_random_mask(
                        rgb, coverage, scope["get_random_mask"], probability=1)
                self.assertEqual(a.shape, rgb.shape)
                self.assertTrue(torch.all(c <= coverage))
                self.assertTrue(torch.all(a[c.expand_as(a) == 0] == 0))


def write_video(path, colors):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 24, (32, 32))
    if not writer.isOpened():
        raise RuntimeError("Test video writer unavailable")
    for value in colors:
        writer.write(np.full((32, 32, 3), value, np.uint8))
    writer.release()


class ValidationTests(unittest.TestCase):
    def test_train_plus_external_and_endpoint_reverse_alignment(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            external = root / "external" / "3张_apple_0"
            external.mkdir(parents=True)
            write_video(root / "gt.mp4", [20, 50, 90, 140, 200])
            write_video(root / "control.mp4", [10, 40, 80, 130, 190])
            write_video(root / "mask.mp4", [255] * 5)
            write_video(external / "gs_render.mp4", [10, 40, 80, 130, 190])
            write_video(external / "gs_render_mask.mp4", [255] * 5)
            Image.new("RGB", (32, 32), (220, 20, 10)).save(external / "st.jpg")
            Image.new("RGB", (32, 32), (10, 20, 220)).save(external / "ed.jpg")
            (external / "prompt.txt").write_text("An apple on a table.", encoding="utf-8")
            dataset = SimpleNamespace(data_root=str(root), dataset=[dict(
                file_path="gt.mp4", control_file_path="control.mp4",
                mask_file_path="mask.mp4", text="training caption")])
            samples = list(validation.iter_endpoint_validation_cases(
                dataset, root / "external", 9, 32, (32, 32), 42, logging.getLogger("test")))
            self.assertEqual([s["split"] for s in samples], ["train", "external"])
            self.assertIsNotNone(samples[0]["gt"]); self.assertIsNone(samples[1]["gt"])
            self.assertEqual(samples[1]["prompt"], "An apple on a table.")
            self.assertEqual(samples[1]["coverage"].shape, (1, 1, 9, 32, 32))
            normal = validation.load_external_validation_case(external, 9, 32, (32, 32))
            reverse = validation.load_external_validation_case(external, 9, 32, (32, 32), True)
            torch.testing.assert_close(reverse["control"], torch.flip(normal["control"], [2]))
            np.testing.assert_array_equal(np.asarray(reverse["start"]), np.asarray(normal["end"]))
            np.testing.assert_array_equal(np.asarray(reverse["end"]), np.asarray(normal["start"]))
            # An incomplete extra folder must not be sampled.
            (root / "external" / "incomplete").mkdir()
            self.assertEqual(validation.discover_external_cases(root / "external"), [external])
            write_video(external / "gs_render_mask.mp4", [255] * 4)
            with self.assertRaisesRegex(ValueError, "frame count"):
                validation.load_external_validation_case(external, 9, 32, (32, 32))


class ResumeTests(unittest.TestCase):
    def test_real_peft_saved_key_names_are_restored(self):
        from peft import LoraConfig, inject_adapter_in_model, get_peft_model_state_dict
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.projection = torch.nn.Linear(4, 3)
        model = inject_adapter_in_model(
            LoraConfig(r=2, lora_alpha=1, target_modules=["projection"]), Model())
        for name, parameter in model.named_parameters():
            if "lora_" in name:
                parameter.data.uniform_(-1, 1)
        state = {key: value.clone() for key, value in get_peft_model_state_dict(model).items()}
        for name, parameter in model.named_parameters():
            if "lora_" in name:
                parameter.data.zero_()
        resume.restore_peft_lora(model, state)
        restored = get_peft_model_state_dict(model)
        for key, value in state.items():
            torch.testing.assert_close(restored[key], value)
        with self.assertRaisesRegex(ValueError, "key mismatch"):
            resume.restore_peft_lora(model, {})


if __name__ == "__main__":
    unittest.main()
