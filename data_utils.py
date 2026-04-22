"""
data_utils.py — Sci-ImageMiner v3
"""

import json
import os
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional

from PIL import Image
from torch.utils.data import Dataset
from tqdm import tqdm

import config


# ─────────────────────────────────────────────────────────────────────────────
# Image helpers
# ─────────────────────────────────────────────────────────────────────────────

def _sample_id_to_image_path(sample_id: str, split: str) -> Optional[Path]:
    """
    "atomic-layer-deposition/experimental-usecase/12/fig_2"
      → dataset/{split}/.../12/images/fig_2.png
    """
    parts    = Path(sample_id).parts
    fig_stem = parts[-1]
    dir_rel  = Path(*parts[:-1])
    img_dir  = Path(config.DATASET_ROOT) / split / dir_rel / "images"
    for ext in (".png", ".jpg", ".jpeg", ".tif", ".tiff"):
        p = img_dir / f"{fig_stem}{ext}"
        if p.exists():
            return p
    return None


def _crop_subfigure(img: Image.Image, bbox: Dict) -> Image.Image:
    x, y, w, h = bbox["x"], bbox["y"], bbox["width"], bbox["height"]
    x1, y1 = max(0, x),          max(0, y)
    x2, y2 = min(img.width, x+w), min(img.height, y+h)
    if x2 <= x1 or y2 <= y1:
        return img
    return img.crop((x1, y1, x2, y2))


# ─────────────────────────────────────────────────────────────────────────────
# Annotation loading
# ─────────────────────────────────────────────────────────────────────────────

def load_annotations(split: str) -> List[Dict]:
    split_dir  = Path(config.DATASET_ROOT) / split
    if not split_dir.exists():
        raise FileNotFoundError(f"Not found: {split_dir}")

    json_files = sorted(split_dir.rglob("images/*.json"))
    json_files = [p for p in json_files
                  if "vscode" not in str(p).lower()
                  and p.name.lower() != "settings.json"]

    print(f"[data] {len(json_files)} figure JSONs in '{split}'")
    anns, errors = [], 0
    for jf in json_files:
        try:
            with open(jf, encoding="utf-8") as f:
                d = json.load(f)
            if d.get("sample_id"):
                anns.append({
                    "sample_id":      d["sample_id"],
                    "classification": d.get("classification", {}),
                    "bbox":           d.get("bbox", {}),
                    "summarization":  d.get("summarization", {}),
                })
        except Exception:
            errors += 1
    if errors:
        print(f"  [warn] {errors} JSONs failed")
    print(f"[data] Loaded {len(anns)} annotations from '{split}'")
    return anns


# ─────────────────────────────────────────────────────────────────────────────
# Class utilities
# ─────────────────────────────────────────────────────────────────────────────

def _normalise_cls(s: str) -> str:
    return " ".join(s.strip().lower().split())


def collect_class_names(annotations: List[Dict]) -> List[str]:
    classes = set()
    for ann in annotations:
        for cls in ann.get("classification", {}).values():
            if cls and isinstance(cls, str):
                classes.add(_normalise_cls(cls))
    return sorted(classes)


def save_class_names(class_names: List[str], path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(class_names, f, indent=2)
    print(f"[data] Saved {len(class_names)} class names → {path}")


def load_class_names(path: str) -> List[str]:
    with open(path) as f:
        return json.load(f)


# ─────────────────────────────────────────────────────────────────────────────
# Flat sample builder  (shared by Dataset + predict.py)
# ─────────────────────────────────────────────────────────────────────────────

def build_flat_samples(split: str, annotations: List[Dict],
                       skip_empty_target: bool = True) -> List[Dict]:
    """
    Returns one dict per sub-figure:
      { sample_id, label, img_path, bbox, summarization, target_class }

    skip_empty_target=True  → training/dev (drop unlabelled sub-figures)
    skip_empty_target=False → test (keep everything)
    """
    samples, missing = [], 0
    for ann in tqdm(annotations, desc=f"  Indexing {split}", leave=False):
        sid            = ann["sample_id"]
        classification = ann.get("classification", {})
        bboxes         = ann.get("bbox", {})
        summarization  = ann.get("summarization", {})

        img_path = _sample_id_to_image_path(sid, split)
        if img_path is None:
            missing += 1
            continue

        # Determine sub-figure labels
        # For train/dev: use classification keys (always present with values)
        # For test:      classification keys exist with empty string values → still use them
        #                fall back to bbox keys, then "whole"
        if classification:
            labels = list(classification.keys())
        elif bboxes:
            labels = list(bboxes.keys())
        else:
            labels = ["whole"]

        for label in labels:
            target = _normalise_cls(classification.get(label, ""))
            if skip_empty_target and not target:
                continue
            samples.append({
                "sample_id":    sid,
                "label":        label,
                "img_path":     str(img_path),
                "bbox":         bboxes.get(label),
                "summarization": (summarization.get(label) or "").strip(),
                "target_class": target,
            })

    print(f"  → {len(samples)} sub-figure samples ({missing} figures image-missing)")
    return samples


# ─────────────────────────────────────────────────────────────────────────────
# Dataset
# ─────────────────────────────────────────────────────────────────────────────

class SciImageMinerDataset(Dataset):
    def __init__(self, split: str, class_names: List[str],
                 annotations: Optional[List[Dict]] = None):
        self.class_names = class_names
        anns  = annotations or load_annotations(split)
        is_test = (split == config.TEST_SPLIT)
        self.samples = build_flat_samples(split, anns,
                                          skip_empty_target=not is_test)

    def get_class_weights(self) -> List[float]:
        counts = Counter(s["target_class"] for s in self.samples if s["target_class"])
        total, n_cls = sum(counts.values()), len(counts)
        return [total / (n_cls * counts[s["target_class"]])
                if s["target_class"] and counts[s["target_class"]] > 0 else 1.0
                for s in self.samples]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict:
        s = self.samples[idx]
        try:
            img = Image.open(s["img_path"]).convert("RGB")
            if s["bbox"] is not None:
                img = _crop_subfigure(img, s["bbox"])
        except Exception as e:
            print(f"[warn] {s['img_path']}: {e}")
            img = Image.new("RGB", (224, 224), (255, 255, 255))
        return {
            "sample_id":    s["sample_id"],
            "label":        s["label"],
            "image":        img,
            "summarization": s["summarization"],
            "target_class": s["target_class"],
        }


# ─────────────────────────────────────────────────────────────────────────────
# Prompt helpers
# ─────────────────────────────────────────────────────────────────────────────

def build_prompt(label: str, summarization: str, class_names: List[str]) -> str:
    class_list = "\n".join(class_names)   # no bullet — cleaner for generation
    summ       = summarization[:800] if summarization else "Not available."
    return config.CLASSIFY_PROMPT_TEMPLATE.format(
        label=label, summarization=summ, class_list=class_list)


def build_messages(image: Image.Image, label: str,
                   summarization: str, class_names: List[str]) -> List[Dict]:
    return [{
        "role": "user",
        "content": [
            {"type": "image", "image": image},
            {"type": "text",  "text": build_prompt(label, summarization, class_names)},
        ],
    }]


# ─────────────────────────────────────────────────────────────────────────────
# Prediction normalisation  (with summarization keyword fallback)
# ─────────────────────────────────────────────────────────────────────────────

def normalize_prediction(raw: str, class_names: List[str],
                         summarization: str = "") -> str:
    cleaned = raw.strip().lstrip("-• ").strip().lower()
    cleaned = " ".join(cleaned.split())   # normalise whitespace

    # 1. Exact
    for c in class_names:
        if c == cleaned:
            return c
    # 2. Class name is a substring of model output
    for c in class_names:
        if c in cleaned:
            return c
    # 3. Model output is a substring of class name
    for c in class_names:
        if len(cleaned) > 4 and cleaned in c:
            return c
    # 4. Summarization keyword fallback
    if summarization:
        sl = summarization.lower()
        best, best_score = None, 0
        for c in class_names:
            # score = fraction of multi-char words in class name found in summarization
            words = [w for w in c.split() if len(w) > 3]
            if not words:
                continue
            score = sum(1 for w in words if w in sl) / len(words)
            if score > best_score:
                best_score, best = score, c
        if best and best_score >= 0.5:
            return best
    print(f"[warn] unmatched: '{raw}' → '{cleaned}'")
    return cleaned
