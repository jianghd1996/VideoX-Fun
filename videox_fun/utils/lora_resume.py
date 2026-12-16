"""Restore PEFT checkpoint keys through PEFT's adapter-name mapping."""


def restore_peft_lora(model, state):
    from peft import get_peft_model_state_dict, set_peft_model_state_dict

    expected = get_peft_model_state_dict(model, adapter_name="default")
    expected = {key: value for key, value in expected.items() if "lora_" in key}
    lora = {key.replace(".default.", "."): value
            for key, value in state.items() if "lora_" in key}
    if not expected or set(lora) != set(expected):
        missing, extra = sorted(set(expected) - set(lora)), sorted(set(lora) - set(expected))
        raise ValueError(f"LoRA resume key mismatch; missing={missing}, unexpected={extra}")
    for key in expected:
        if expected[key].shape != lora[key].shape:
            raise ValueError(f"LoRA resume shape mismatch: {key}")
    result = set_peft_model_state_dict(model, lora, adapter_name="default")
    if any("lora_" in key for key in result.unexpected_keys):
        raise ValueError(f"LoRA resume failed: {result.unexpected_keys}")
    auxiliary = {key: value for key, value in state.items() if "lora_" not in key}
    if auxiliary:
        model.load_state_dict(auxiliary, strict=False)
    return result
