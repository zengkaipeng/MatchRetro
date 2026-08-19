# Release configurations

`model_arch/` contains model architecture JSON files passed through `--model_arch_path`, and `ema/` contains EMA scheduler JSON files passed through `--ema_config`.

The shared USPTO-50K architecture is `model_arch/uspto_50k.json`. Reaction-class conditioning is selected at runtime with `--num_class 0` for class-unknown runs or `--num_class 11` for class-known runs.

Both USPTO-50K variants use the shared `ema/uspto_50k.json` schedule.

The USPTO-FULL and USPTO-MIT EMA schedules are retained under `ema/`; their model architecture files will be added with the corresponding release assets.

The runtime `n_words` field is intentionally omitted because training and inference derive it from the loaded tokenizer.
