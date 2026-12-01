#!/usr/bin/env python3
"""Prepare an isolated runtime config for the public Qwen3.8-27B DMTP draft."""

import argparse
import hashlib
import json
from pathlib import Path


def validate_and_normalize(config):
    dflash = config.get("dflash_config", {})
    expected = {
        "mtp_t1_residual_type": "low_rank_linear",
        "mtp_prefix_rank": 256,
        "mtp_prefix_activation": "none",
        "mtp_hidden_only": True,
        "mtp_drop_anchor": False,
        "mtp_t1_fusion": False,
        "known_prefix_tokens": 2,
        "block_size": 8,
        "mtp_t1_input_slot": 1,
        "mtp_hidden_index_relative_to_T1": -2,
        "draft_layer_context_windows": [2048] * 5,
    }
    for key, value in expected.items():
        if dflash.get(key) != value:
            raise ValueError(f"Unexpected checkpoint field {key}: {dflash.get(key)!r}")
    if (config.get("hidden_size") != 5120
            or config.get("num_hidden_layers") != 5
            or config.get("head_dim") != 128
            or config.get("is_causal") is not False
            or config.get("partial_rotary_factor") != 1.0
            or config.get("rope_theta") != 10000000.0):
        raise ValueError("Config does not match the published Qwen3.8-27B DMTP draft")

    derived = {"block_attention": "bidirectional", "target_kv_layer_ids": []}
    for key, value in derived.items():
        if key in dflash and dflash[key] != value:
            raise ValueError(f"Conflicting runtime field {key}: {dflash[key]!r}")
        dflash[key] = value
    return config


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("draft", type=Path, help="Downloaded HF draft directory")
    parser.add_argument("--cache-root", type=Path,
                        default=Path.home() / ".cache/sglang-dmtp/qwen38-27b")
    args = parser.parse_args()

    source = args.draft.expanduser().resolve()
    config_path = source / "config.json"
    if not config_path.is_file():
        raise SystemExit(f"Missing {config_path}")
    original = json.loads(config_path.read_text())
    normalized = validate_and_normalize(original)
    digest = hashlib.sha256(config_path.read_bytes()).hexdigest()[:12]
    output = args.cache_root.expanduser().resolve() / digest
    output.mkdir(parents=True, exist_ok=True)

    for item in source.iterdir():
        if item.name == "config.json":
            continue
        link = output / item.name
        target = item.resolve()
        if link.is_symlink():
            if link.resolve() != target:
                link.unlink()
                link.symlink_to(target, target_is_directory=item.is_dir())
        elif link.exists():
            raise SystemExit(f"Refusing to overwrite existing runtime file: {link}")
        else:
            link.symlink_to(target, target_is_directory=item.is_dir())

    out_config = output / "config.json"
    temporary = output / "config.json.tmp"
    temporary.write_text(json.dumps(normalized, indent=2) + "\n")
    temporary.replace(out_config)
    print(output)


if __name__ == "__main__":
    main()
