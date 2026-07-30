"""
Generate RFT (Rejection Fine-Tuning) data using expert models.

1. Load expert models ETwG and ETwP.
2. For each sample in the data pool, generate N rollouts.
3. Compute rewards using reward models.
4. Categorize into Easy / Normal / Hard.
5. Retain Normal-Level + 5% Easy-Level samples.
"""

import os
import sys
import argparse
import json
import random
from pathlib import Path
from typing import List, Dict

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from model import VisualPrimitiveVLM
from data.datasets_sft import JSONLSFTDataset, MixedSFTDataset
from data.collators import ConversationCollator
from data.transforms import ImageTransform
from rl.reward_models import build_reward_models
from utils.runtime import (
    configure_offline_environment,
    finish_runtime,
    initialize_runtime,
    move_tensors_to_device,
    validate_quantization,
)
from utils.training import validate_nonempty_dataset


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--expert_box", type=str, default="outputs/rl_box/final")
    parser.add_argument("--expert_point", type=str, default="outputs/rl_point/final")
    parser.add_argument("--data_pool", type=str, default="data/sft")
    parser.add_argument(
        "--coco_image_root",
        type=str,
        default="data/coco/val",
        help="Image root for counting records whose image paths are images/*.jpg",
    )
    parser.add_argument("--output", type=str, default="data/rft/rft_data.jsonl")
    parser.add_argument("--num_rollouts", type=int, default=4)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--image_size", type=int, default=336)
    parser.add_argument("--max_new_tokens", type=int, default=512)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--load_in_4bit", action="store_true")
    parser.add_argument(
        "--allow_online",
        action="store_true",
        help="Allow Hugging Face network access (disabled by default)",
    )
    return parser.parse_args()


def load_expert_model(
    path: str,
    device,
    load_in_4bit: bool,
    local_files_only: bool,
):
    model = VisualPrimitiveVLM.from_pretrained(
        path,
        device_map=str(device) if load_in_4bit else None,
        load_in_4bit=load_in_4bit,
        local_files_only=local_files_only,
        attn_implementation="eager" if device.type == "npu" else None,
        gradient_checkpointing=False,
    )
    if not load_in_4bit:
        model.to(device)
    model.eval()
    return model


def generate_rollouts(model, dataloader, num_rollouts: int, max_new_tokens: int):
    """Generate rollouts for all samples in dataloader."""
    all_results = []
    for batch in tqdm(dataloader, desc="Generating rollouts"):
        input_ids = batch["input_ids"].to(model.device)
        attention_mask = batch["attention_mask"].to(model.device)
        pixel_values = batch.get("pixel_values")
        if pixel_values is not None:
            pixel_values = pixel_values.to(model.device)

        batch_size = input_ids.shape[0]
        for _ in range(num_rollouts):
            texts = model.generate(
                pixel_values=pixel_values,
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=0.9,
                top_p=0.95,
            )
            # Split back to per-sample
            for i in range(batch_size):
                all_results.append({
                    "input_ids": input_ids[i].cpu(),
                    "attention_mask": attention_mask[i].cpu(),
                    "pixel_values": pixel_values[i].cpu() if pixel_values is not None else None,
                    "text": texts[i],
                })
    return all_results


def categorize_difficulty(rewards: List[float], num_rollouts: int) -> str:
    """
    Categorize based on number of correct rollouts.
    Easy: all correct; Normal: 1 <= k < N; Hard: all incorrect.
    """
    # Use a threshold to determine "correct"
    threshold = 0.7
    correct_count = sum(1 for r in rewards if r >= threshold)
    if correct_count == num_rollouts:
        return "easy"
    elif correct_count == 0:
        return "hard"
    else:
        return "normal"


def main():
    args = parse_args()
    local_files_only = not args.allow_online
    configure_offline_environment(local_files_only)
    runtime = initialize_runtime(args.device)
    device = runtime.device
    validate_quantization(device, args.load_in_4bit, False)

    # Load experts
    expert_box = load_expert_model(
        args.expert_box,
        device,
        args.load_in_4bit,
        local_files_only,
    )
    expert_point = load_expert_model(
        args.expert_point,
        device,
        args.load_in_4bit,
        local_files_only,
    )

    # Build data pool (all SFT data)
    ds_tasks = []
    for task in ["counting", "spatial", "maze", "path"]:
        jsonl = Path(args.data_pool) / task / f"{task}_data.jsonl"
        img_root = (
            Path(args.coco_image_root)
            if task == "counting"
            else Path(args.data_pool) / task
        )
        if jsonl.exists():
            task_dataset = JSONLSFTDataset(
                jsonl,
                img_root,
                task_type=task,
            )
            validate_nonempty_dataset(task_dataset, f"RFT source dataset {jsonl}")
            ds_tasks.append(task_dataset)

    if not ds_tasks:
        print("No data pool found.")
        finish_runtime(runtime)
        return

    dataset = MixedSFTDataset(ds_tasks, weights=[1.0] * len(ds_tasks), total_samples=5000)
    collator = ConversationCollator(
        tokenizer=expert_box.tokenizer,
        image_transform=ImageTransform(args.image_size),
        max_length=2048,
        local_files_only=local_files_only,
        require_processor=True,
    )
    dataloader = DataLoader(dataset, batch_size=args.batch_size, collate_fn=collator)

    reward_fns = build_reward_models("mixed")

    # Generate with both experts and collect results
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Collect all rollouts grouped by (batch_idx, expert)
    all_records = []  # list of dicts with rollout info
    sample_idx = 0
    for batch in tqdm(dataloader, desc="RFT generation"):
        batch = move_tensors_to_device(batch, device)
        metadata_list = batch.get("metadata", [{}] * args.batch_size)
        batch_size = batch["input_ids"].shape[0]
        extra_generation_inputs = {
            key: value
            for key, value in batch.items()
            if isinstance(value, torch.Tensor)
            and key
            not in {
                "input_ids",
                "attention_mask",
                "pixel_values",
                "labels",
            }
        }

        for expert_name, expert in [("box", expert_box), ("point", expert_point)]:
            # Generate N rollouts per sample
            for rollout_idx in range(args.num_rollouts):
                texts = expert.generate(
                    pixel_values=batch.get("pixel_values"),
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                    max_new_tokens=args.max_new_tokens,
                    do_sample=True,
                    temperature=0.9,
                    top_p=0.95,
                    **extra_generation_inputs,
                )

                for i, text in enumerate(texts):
                    meta = metadata_list[i] if i < len(metadata_list) else {}
                    rewards = [fn(text, meta) for fn in reward_fns]
                    avg_reward = sum(rewards) / len(rewards)

                    all_records.append({
                        "sample_key": f"{sample_idx + i}_{expert_name}",
                        "rollout_idx": rollout_idx,
                        "expert": expert_name,
                        "text": text,
                        "image_path": meta.get("image_path"),
                        "question": meta.get("question"),
                        "rewards": rewards,
                        "avg_reward": avg_reward,
                        "metadata": meta,
                    })

        sample_idx += batch_size

    # Group rollouts by sample_key and categorize difficulty
    from collections import defaultdict
    grouped = defaultdict(list)
    for rec in all_records:
        grouped[rec["sample_key"]].append(rec)

    easy_samples = []
    normal_samples = []
    hard_samples = []

    for key, rollouts in grouped.items():
        rewards = [r["avg_reward"] for r in rollouts]
        difficulty = categorize_difficulty(rewards, args.num_rollouts)
        # Pick the best rollout for each sample
        best_rollout = max(rollouts, key=lambda r: r["avg_reward"])
        best_rollout["difficulty"] = difficulty

        if difficulty == "easy":
            easy_samples.append(best_rollout)
        elif difficulty == "normal":
            normal_samples.append(best_rollout)
        else:
            hard_samples.append(best_rollout)

    # Per paper: retain Normal-Level + 5% Easy-Level
    easy_subsample_size = (
        max(1, int(len(easy_samples) * 0.05))
        if easy_samples
        else 0
    )
    random.shuffle(easy_samples)
    retained = normal_samples + easy_samples[:easy_subsample_size]

    print(f"Difficulty distribution: Easy={len(easy_samples)}, "
          f"Normal={len(normal_samples)}, Hard={len(hard_samples)}")
    print(f"Retained: {len(retained)} samples "
          f"(Normal={len(normal_samples)} + 5% Easy={easy_subsample_size})")

    with open(output_path, "w") as writer:
        for rec in retained:
            writer.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(f"RFT data saved to {output_path}")
    finish_runtime(runtime)


if __name__ == "__main__":
    main()
