"""
train.py — Sci-ImageMiner v3
Model: Qwen2.5-VL-7B-Instruct (stronger than Qwen2-VL-7B)

Key fixes vs v1/v2:
  - Correct collator: tokenizes full convo, masks only prompt tokens with -100
  - Qwen2.5-VL-7B processor API (uses same qwen_vl_utils)
  - WeightedRandomSampler for class imbalance
  - Label smoothing 0.05
  - Proper end-of-epoch evaluation using greedy decode
"""

import json, os, random, time
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, WeightedRandomSampler
from tqdm import tqdm
from transformers import (
    AutoProcessor, Qwen2_5_VLForConditionalGeneration,
    get_cosine_schedule_with_warmup,
)
from peft import LoraConfig, TaskType, get_peft_model

import config
from data_utils import (
    SciImageMinerDataset, build_messages, build_flat_samples,
    collect_class_names, load_annotations,
    normalize_prediction, save_class_names, _crop_subfigure,
)


def set_seed(s):
    random.seed(s); np.random.seed(s)
    torch.manual_seed(s); torch.cuda.manual_seed_all(s)


# ─────────────────────────────────────────────────────────────────────────────
# Collator — correct label masking
# ─────────────────────────────────────────────────────────────────────────────

class Collator:
    """
    Builds model inputs where labels=-100 for all prompt tokens,
    and the target class name tokens carry real cross-entropy loss.

    Strategy:
      1. Tokenize [prompt + answer] → full_ids  (length L_full)
      2. Tokenize [prompt only]     → prompt_ids (length L_prompt)
      3. labels = full_ids.clone(); labels[:, :L_prompt] = -100
    """
    def __init__(self, processor, class_names, max_seq_len):
        self.processor   = processor
        self.class_names = class_names
        self.max_seq_len = max_seq_len

    def __call__(self, batch: List[Dict]) -> Dict:
        full_texts, prompt_texts, images = [], [], []

        for s in batch:
            img, lbl, summ, target = (
                s["image"], s["label"], s["summarization"], s["target_class"])

            # Full conversation: user turn + assistant answer
            msgs_full = build_messages(img, lbl, summ, self.class_names)
            msgs_full.append({
                "role": "assistant",
                "content": [{"type": "text", "text": target}]
            })

            # Prompt-only: just the user turn (to measure prompt length)
            msgs_prompt = build_messages(img, lbl, summ, self.class_names)

            full_texts.append(self.processor.apply_chat_template(
                msgs_full,   tokenize=False, add_generation_prompt=False))
            prompt_texts.append(self.processor.apply_chat_template(
                msgs_prompt, tokenize=False, add_generation_prompt=True))
            images.append(img)

        # Tokenize both sets WITH the same images so lengths are consistent
        full_enc = self.processor(
            text=full_texts, images=images,
            return_tensors="pt", padding=True,
            truncation=True, max_length=self.max_seq_len,
        )
        prompt_enc = self.processor(
            text=prompt_texts, images=images,
            return_tensors="pt", padding=True,
            truncation=True, max_length=self.max_seq_len,
        )

        labels = full_enc["input_ids"].clone()
        for i in range(len(batch)):
            # Number of real (non-pad) tokens in the prompt
            prompt_len = int(prompt_enc["attention_mask"][i].sum().item())
            labels[i, :prompt_len] = -100          # mask prompt
        labels[full_enc["attention_mask"] == 0] = -100  # mask padding

        out = {
            "input_ids":      full_enc["input_ids"],
            "attention_mask": full_enc["attention_mask"],
            "labels":         labels,
        }
        if "pixel_values"   in full_enc: out["pixel_values"]   = full_enc["pixel_values"]
        if "image_grid_thw" in full_enc: out["image_grid_thw"] = full_enc["image_grid_thw"]
        # Qwen2.5-VL may also return rope_deltas; pass through if present
        if "rope_deltas"    in full_enc: out["rope_deltas"]    = full_enc["rope_deltas"]
        return out


# ─────────────────────────────────────────────────────────────────────────────
# Model
# ─────────────────────────────────────────────────────────────────────────────

def load_base_model_and_processor():
    print(f"[train] Loading {config.MODEL_NAME}")
    attn = "flash_attention_2" if config.USE_FLASH_ATTN else "eager"
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        config.MODEL_NAME,
        torch_dtype=torch.bfloat16,
        attn_implementation=attn,
        device_map="cuda",
    )
    processor = AutoProcessor.from_pretrained(
        config.MODEL_NAME,
        min_pixels=config.MIN_PIXELS,
        max_pixels=config.MAX_PIXELS,
    )
    # CRITICAL: left-padding required for decoder-only generation
    # Right-padding causes the model to generate garbage (Chinese chars, etc.)
    processor.tokenizer.padding_side = "left"
    total = sum(p.numel() for p in model.parameters()) / 1e9
    print(f"[train] Loaded. Params: {total:.2f}B")
    return model, processor


def apply_lora(model):
    cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=config.LORA_RANK,
        lora_alpha=config.LORA_ALPHA,
        lora_dropout=config.LORA_DROPOUT,
        target_modules=config.LORA_TARGET_MODULES,
        bias="none",
        inference_mode=False,
    )
    model = get_peft_model(model, cfg)
    model.print_trainable_parameters()
    return model


# ─────────────────────────────────────────────────────────────────────────────
# Label smoothed loss
# ─────────────────────────────────────────────────────────────────────────────

def smooth_loss(logits, labels, smoothing=0.05):
    V = logits.size(-1)
    sl = logits[..., :-1, :].contiguous().view(-1, V)
    tl = labels[..., 1:].contiguous().view(-1)
    ce = F.cross_entropy(sl, tl, ignore_index=-100, reduction="mean")
    if smoothing == 0:
        return ce
    mask = tl != -100
    if mask.sum() == 0:
        return ce
    lp   = F.log_softmax(sl[mask], dim=-1)
    unif = -lp.mean()
    return (1 - smoothing) * ce + smoothing * unif


# ─────────────────────────────────────────────────────────────────────────────
# Evaluation
# ─────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def evaluate(model, processor, dev_samples, class_names):
    model.eval()
    correct, total = 0, 0
    bs = config.INFERENCE_BATCH_SIZE

    for i in tqdm(range(0, len(dev_samples), bs), desc="[eval]", leave=False):
        batch = dev_samples[i:i+bs]
        images, labels, summs, gts = [], [], [], []
        for s in batch:
            try:
                img = Image.open(s["img_path"]).convert("RGB")
                if s["bbox"]: img = _crop_subfigure(img, s["bbox"])
            except Exception:
                img = Image.new("RGB", (224, 224), (255, 255, 255))
            images.append(img)
            labels.append(s["label"])
            summs.append(s["summarization"])
            gts.append(s["target_class"])

        texts = [
            processor.apply_chat_template(
                build_messages(img, lbl, summ, class_names),
                tokenize=False, add_generation_prompt=True)
            for img, lbl, summ in zip(images, labels, summs)
        ]
        inputs = processor(
            text=texts, images=images,
            return_tensors="pt", padding=True,
            truncation=True, max_length=config.MAX_SEQ_LEN,
        ).to("cuda")

        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model.generate(
                **inputs,
                max_new_tokens=config.MAX_NEW_TOKENS,
                do_sample=False,
                pad_token_id=processor.tokenizer.pad_token_id,
                eos_token_id=processor.tokenizer.eos_token_id,
            )

        pl   = inputs["input_ids"].shape[1]
        preds = processor.batch_decode(out[:, pl:], skip_special_tokens=True)
        for p, summ, gt in zip(preds, summs, gts):
            if not gt: continue
            total += 1
            if normalize_prediction(p, class_names, summ).lower() == gt.lower():
                correct += 1

    return correct / total if total > 0 else 0.0


# ─────────────────────────────────────────────────────────────────────────────
# Training
# ─────────────────────────────────────────────────────────────────────────────

def train():
    set_seed(config.SEED)
    os.makedirs(config.OUTPUT_DIR, exist_ok=True)

    # Data
    train_anns  = load_annotations(config.TRAIN_SPLIT)
    dev_anns    = load_annotations(config.DEV_SPLIT)
    class_names = collect_class_names(train_anns)
    assert class_names, "No class names found — check DATASET_ROOT"
    print(f"[train] {len(class_names)} classes")
    save_class_names(class_names, os.path.join(config.OUTPUT_DIR, "class_names.json"))

    train_ds = SciImageMinerDataset(config.TRAIN_SPLIT, class_names, train_anns)
    dev_ds   = SciImageMinerDataset(config.DEV_SPLIT,   class_names, dev_anns)

    # Model
    model, processor = load_base_model_and_processor()
    model = apply_lora(model)
    model.train()

    collator = Collator(processor, class_names, config.MAX_SEQ_LEN)

    # Weighted sampler
    weights = train_ds.get_class_weights()
    sampler = WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)
    print("[train] WeightedRandomSampler enabled")

    train_loader = DataLoader(
        train_ds, batch_size=config.PER_DEVICE_TRAIN_BATCH,
        sampler=sampler, num_workers=config.DATALOADER_WORKERS,
        collate_fn=collator, pin_memory=True, drop_last=True,
    )

    # Optimiser
    optimizer    = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=config.LEARNING_RATE, weight_decay=config.WEIGHT_DECAY,
    )
    total_steps  = (len(train_loader) // config.GRADIENT_ACCUMULATION) * config.NUM_TRAIN_EPOCHS
    warmup_steps = int(total_steps * config.WARMUP_RATIO)
    scheduler    = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)
    print(f"[train] {total_steps} steps | {config.NUM_TRAIN_EPOCHS} epochs | warmup {warmup_steps}")

    best_acc    = 0.0
    global_step = 0
    t0          = time.time()

    for epoch in range(config.NUM_TRAIN_EPOCHS):
        model.train()
        run_loss = 0.0
        optimizer.zero_grad()
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{config.NUM_TRAIN_EPOCHS}")

        for step, batch in enumerate(pbar):
            ids  = batch["input_ids"].cuda()
            mask = batch["attention_mask"].cuda()
            lbl  = batch["labels"].cuda()
            pv   = batch.get("pixel_values")
            gt   = batch.get("image_grid_thw")
            rd   = batch.get("rope_deltas")

            kw = dict(input_ids=ids, attention_mask=mask)
            if pv  is not None: kw["pixel_values"]   = pv.cuda()
            if gt  is not None: kw["image_grid_thw"] = gt.cuda()
            if rd  is not None: kw["rope_deltas"]    = rd.cuda()

            with torch.autocast("cuda", dtype=torch.bfloat16):
                outputs = model(**kw)
                loss    = smooth_loss(outputs.logits, lbl,
                                      smoothing=config.LABEL_SMOOTHING
                          ) / config.GRADIENT_ACCUMULATION

            loss.backward()
            run_loss += loss.item() * config.GRADIENT_ACCUMULATION

            if (step + 1) % config.GRADIENT_ACCUMULATION == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), config.MAX_GRAD_NORM)
                optimizer.step(); scheduler.step(); optimizer.zero_grad()
                global_step += 1

                if global_step % config.LOGGING_STEPS == 0:
                    mins = (time.time() - t0) / 60
                    pbar.set_postfix(
                        loss=f"{run_loss/(step+1):.4f}",
                        lr=f"{scheduler.get_last_lr()[0]:.1e}",
                        mins=f"{mins:.0f}",
                    )

                if global_step % config.SAVE_STEPS == 0:
                    ck = os.path.join(config.OUTPUT_DIR, f"step_{global_step}")
                    model.save_pretrained(ck); processor.save_pretrained(ck)
                    print(f"\n[ckpt] → {ck}")

                if global_step % config.EVAL_STEPS == 0:
                    acc = evaluate(model, processor, dev_ds.samples, class_names)
                    print(f"\n[eval] step {global_step} | acc {acc:.4f}")
                    model.train()
                    if acc > best_acc:
                        best_acc = acc
                        model.save_pretrained(os.path.join(config.OUTPUT_DIR, "best"))
                        processor.save_pretrained(os.path.join(config.OUTPUT_DIR, "best"))
                        print(f"[eval] ★ new best {acc:.4f}")

        # End-of-epoch eval
        acc  = evaluate(model, processor, dev_ds.samples, class_names)
        mins = (time.time() - t0) / 60
        print(f"\n[epoch {epoch+1}] acc={acc:.4f}  best={best_acc:.4f}  {mins:.0f} min elapsed")
        model.train()
        if acc > best_acc:
            best_acc = acc
            model.save_pretrained(os.path.join(config.OUTPUT_DIR, "best"))
            processor.save_pretrained(os.path.join(config.OUTPUT_DIR, "best"))
            print(f"[epoch {epoch+1}] ★ new best {acc:.4f}")

    print(f"\n[train] Done. Best dev acc: {best_acc:.4f}")
    model.save_pretrained(os.path.join(config.OUTPUT_DIR, "final"))
    processor.save_pretrained(os.path.join(config.OUTPUT_DIR, "final"))


if __name__ == "__main__":
    train()