"""
predict.py — Sci-ImageMiner v3

  python predict.py                   → test → submissions/submission.zip  ✅
  python predict.py --split dev       → dev accuracy only, NEVER touches zip
"""

import argparse, json, os, zipfile
from collections import defaultdict
from typing import Dict, List

import torch
from PIL import Image
from tqdm import tqdm
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
from peft import PeftModel

import config
from data_utils import (
    _crop_subfigure, build_messages, load_annotations,
    load_class_names, normalize_prediction, build_flat_samples,
)


def load_model(ckpt: str):
    print(f"[predict] Loading {ckpt}")
    attn  = "flash_attention_2" if config.USE_FLASH_ATTN else "eager"
    base  = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        config.MODEL_NAME, torch_dtype=torch.bfloat16,
        attn_implementation=attn, device_map="cuda",
    )
    model = PeftModel.from_pretrained(base, ckpt).merge_and_unload()
    model.eval()
    proc  = AutoProcessor.from_pretrained(
        ckpt, min_pixels=config.MIN_PIXELS, max_pixels=config.MAX_PIXELS)
    # CRITICAL: left-padding required for decoder-only generation
    proc.tokenizer.padding_side = "left"
    print("[predict] Loaded + LoRA merged.")
    return model, proc


@torch.no_grad()
def predict_batch(model, proc, images, labels, summs, class_names):
    texts = [
        proc.apply_chat_template(
            build_messages(img, lbl, summ, class_names),
            tokenize=False, add_generation_prompt=True)
        for img, lbl, summ in zip(images, labels, summs)
    ]
    inputs = proc(
        text=texts, images=images,
        return_tensors="pt", padding=True,
        truncation=True, max_length=config.MAX_SEQ_LEN,
    ).to("cuda")

    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = model.generate(
            **inputs,
            max_new_tokens=config.MAX_NEW_TOKENS,
            do_sample=False,
            pad_token_id=proc.tokenizer.pad_token_id,
            eos_token_id=proc.tokenizer.eos_token_id,
        )

    pl    = inputs["input_ids"].shape[1]
    raws  = proc.batch_decode(out[:, pl:], skip_special_tokens=True)
    return [normalize_prediction(r, class_names, s) for r, s in zip(raws, summs)]


def run_inference(model, proc, split: str, class_names: List[str]) -> List[Dict]:
    anns    = load_annotations(split)
    samples = build_flat_samples(split, anns, skip_empty_target=False)
    print(f"[predict] {len(samples)} sub-figure tasks in '{split}'")

    results: Dict[str, Dict[str, str]] = defaultdict(dict)
    bs = config.INFERENCE_BATCH_SIZE

    for i in tqdm(range(0, len(samples), bs), desc=f"[{split}]"):
        batch  = samples[i:i+bs]
        images, labels, summs, sids = [], [], [], []
        for s in batch:
            try:
                img = Image.open(s["img_path"]).convert("RGB")
                if s["bbox"]: img = _crop_subfigure(img, s["bbox"])
            except Exception:
                img = Image.new("RGB", (224, 224), (255, 255, 255))
            images.append(img); labels.append(s["label"])
            summs.append(s["summarization"]); sids.append(s["sample_id"])

        preds = predict_batch(model, proc, images, labels, summs, class_names)
        for sid, lbl, pred in zip(sids, labels, preds):
            results[sid][lbl] = pred

    # Preserve order
    submission, seen = [], set()
    for ann in anns:
        sid = ann["sample_id"]
        if sid not in seen:
            seen.add(sid)
            submission.append({"sample_id": sid, "classification": results.get(sid, {})})
    return submission


def save_submission(preds: List[Dict]):
    """Writes prediction_data.json + submission.zip. TEST ONLY."""
    os.makedirs(config.SUBMISSION_DIR, exist_ok=True)
    jp = os.path.join(config.SUBMISSION_DIR, "prediction_data.json")
    zp = os.path.join(config.SUBMISSION_DIR, "submission.zip")
    with open(jp, "w") as f: json.dump(preds, f, indent=2)
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.write(jp, arcname="prediction_data.json")
    print(f"[predict] {len(preds)} predictions → {zp}")
    print("✅  Upload  submissions/submission.zip  to CodaBench!")


def eval_dev(model, proc, class_names):
    """Dev accuracy — NEVER writes submission.zip."""
    print("\n[eval] Dev set (submission.zip unchanged)…")
    preds  = run_inference(model, proc, config.DEV_SPLIT, class_names)
    anns   = load_annotations(config.DEV_SPLIT)
    gt_map = {a["sample_id"]: a.get("classification", {}) for a in anns}
    correct, total, errs = 0, 0, []

    for p in preds:
        for lbl, pv in p["classification"].items():
            gv = (gt_map.get(p["sample_id"], {}).get(lbl) or "").strip().lower()
            if gv:
                total += 1
                if pv.lower() == gv: correct += 1
                elif len(errs) < 6: errs.append((p["sample_id"], lbl, pv, gv))

    acc = correct / total if total > 0 else 0.0
    print(f"[eval] {correct}/{total} = {acc:.4f} ({acc*100:.2f}%)")
    for sid, lbl, pv, gv in errs:
        print(f"  [{lbl}] pred='{pv}'  gt='{gv}'  ({sid})")

    os.makedirs(config.SUBMISSION_DIR, exist_ok=True)
    with open(os.path.join(config.SUBMISSION_DIR, "dev_predictions.json"), "w") as f:
        json.dump(preds, f, indent=2)
    print("[eval] Saved dev_predictions.json (submission.zip untouched)")
    return acc


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default=os.path.join(config.OUTPUT_DIR, "best"))
    parser.add_argument("--split", default=config.TEST_SPLIT,
                        choices=[config.TEST_SPLIT, config.DEV_SPLIT])
    args = parser.parse_args()

    class_names = load_class_names(os.path.join(config.OUTPUT_DIR, "class_names.json"))
    model, proc = load_model(args.checkpoint)

    if args.split == config.TEST_SPLIT:
        save_submission(run_inference(model, proc, config.TEST_SPLIT, class_names))
    else:
        eval_dev(model, proc, class_names)


if __name__ == "__main__":
    main()