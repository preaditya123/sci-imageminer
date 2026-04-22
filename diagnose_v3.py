"""
diagnose_v3.py — Finds exactly where errors come from and what the ceiling is.
Run: python diagnose_v3.py
Takes ~2 minutes, no GPU needed.
"""

import json
from pathlib import Path
from collections import Counter, defaultdict

DATASET_ROOT = "./dataset"

# ── Load class names ──────────────────────────────────────────────────────────
train_dir   = Path(DATASET_ROOT) / "train"
train_jsons = sorted(p for p in train_dir.rglob("images/*.json")
                     if "vscode" not in str(p).lower())
class_names = set()
class_counts = Counter()
for jf in train_jsons:
    d = json.load(open(jf))
    for v in d.get("classification", {}).values():
        if v:
            cn = " ".join(v.strip().lower().split())
            class_names.add(cn)
            class_counts[cn] += 1
class_names = sorted(class_names)
print(f"Classes: {len(class_names)}")
print(f"Train samples: {sum(class_counts.values())}")

# ── Dev annotations ───────────────────────────────────────────────────────────
dev_dir   = Path(DATASET_ROOT) / "dev"
dev_jsons = sorted(p for p in dev_dir.rglob("images/*.json")
                   if "vscode" not in str(p).lower())

dev_samples = []
for jf in dev_jsons:
    d = json.load(open(jf))
    sid   = d.get("sample_id", "")
    gt    = d.get("classification", {})
    summ  = d.get("summarization", {})
    bbox  = d.get("bbox", {})
    for lbl, cls in gt.items():
        if not cls: continue
        dev_samples.append({
            "sid":   sid, "label": lbl,
            "gt":    " ".join(cls.strip().lower().split()),
            "summ":  (summ.get(lbl) or "").strip(),
            "bbox":  bbox.get(lbl),
        })

print(f"Dev sub-figures: {len(dev_samples)}\n")

# ── 1. Summarization coverage ─────────────────────────────────────────────────
print("=" * 65)
print("1. SUMMARIZATION COVERAGE")
print("=" * 65)
has_summ = sum(1 for s in dev_samples if s["summ"])
no_summ  = sum(1 for s in dev_samples if not s["summ"])
print(f"  Has summarization : {has_summ} ({has_summ/len(dev_samples)*100:.0f}%)")
print(f"  No  summarization : {no_summ}  ({no_summ/len(dev_samples)*100:.0f}%)")

# ── 2. Keyword-only accuracy ──────────────────────────────────────────────────
def keyword_predict(summ, class_names):
    sl = summ.lower()
    best, best_score = None, -1
    for c in class_names:
        words = [w for w in c.split() if len(w) > 3]
        if not words: continue
        score = sum(1 for w in words if w in sl) / len(words)
        if score > best_score:
            best_score, best = score, c
    return best or class_names[0]

print("\n" + "=" * 65)
print("2. KEYWORD-ONLY ACCURACY (no model, just summarization text)")
print("=" * 65)
kw_correct, kw_total = 0, 0
kw_errors = []
for s in dev_samples:
    if not s["summ"]: continue
    pred = keyword_predict(s["summ"], class_names)
    kw_total += 1
    if pred == s["gt"]: kw_correct += 1
    else: kw_errors.append((s["gt"], pred, s["summ"][:80]))

kw_acc = kw_correct / kw_total if kw_total > 0 else 0
print(f"  Accuracy: {kw_correct}/{kw_total} = {kw_acc:.3f} ({kw_acc*100:.1f}%)")

print("\n  Top confused pairs:")
confusion = Counter((e[0], e[1]) for e in kw_errors)
for (gt, pred), cnt in confusion.most_common(10):
    print(f"    {cnt:3d}x  '{gt}'  →  '{pred}'")

# ── 3. Exact class name in summarization ──────────────────────────────────────
print("\n" + "=" * 65)
print("3. EXACT CLASS NAME APPEARS IN SUMMARIZATION TEXT")
print("=" * 65)
exact, total_with_summ = 0, 0
for s in dev_samples:
    if not s["summ"]: continue
    total_with_summ += 1
    if s["gt"] in s["summ"].lower():
        exact += 1
print(f"  {exact}/{total_with_summ} = {exact/total_with_summ*100:.1f}% of sub-figures")
print(f"  → If model just reads the summarization, it can get {exact/total_with_summ*100:.0f}% correct")

# ── 4. Test summarization coverage ────────────────────────────────────────────
print("\n" + "=" * 65)
print("4. TEST SET SUMMARIZATION COVERAGE")
print("=" * 65)
test_dir   = Path(DATASET_ROOT) / "test"
test_jsons = sorted(p for p in test_dir.rglob("images/*.json")
                    if "vscode" not in str(p).lower())
test_has, test_no = 0, 0
for jf in test_jsons:
    d = json.load(open(jf))
    for lbl in d.get("classification", {}).keys():
        summ = (d.get("summarization", {}).get(lbl) or "").strip()
        if summ: test_has += 1
        else:    test_no  += 1
print(f"  Has summarization: {test_has} ({test_has/(test_has+test_no)*100:.0f}%)")
print(f"  No  summarization: {test_no}  ({test_no/(test_has+test_no)*100:.0f}%)")

# ── 5. Class distribution: train vs dev ───────────────────────────────────────
print("\n" + "=" * 65)
print("5. HARDEST CLASSES (lowest train frequency)")
print("=" * 65)
dev_gt_counts = Counter(s["gt"] for s in dev_samples)
print(f"  {'Class':<35} {'Train':>7}  {'Dev':>5}")
print(f"  {'-'*35} {'-'*7}  {'-'*5}")
for cls in class_names:
    tr = class_counts.get(cls, 0)
    dv = dev_gt_counts.get(cls, 0)
    flag = " ← RARE" if tr <= 5 else ""
    print(f"  {cls:<35} {tr:>7}  {dv:>5}{flag}")

# ── 6. Ceiling analysis ───────────────────────────────────────────────────────
print("\n" + "=" * 65)
print("6. CEILING ANALYSIS")
print("=" * 65)
print(f"  Keyword-only (summ text):  {kw_acc*100:.1f}%")
print(f"  Your current test score:   72.0%")
gap = kw_acc - 0.72
print(f"  Gap (keyword - current):   {gap*100:+.1f}%")
print()
if kw_acc > 0.80:
    print("  ★ INSIGHT: Summarization text alone beats your model.")
    print("    → Use summarization-first prediction: read text, fallback to model.")
elif kw_acc > 0.65:
    print("  ★ INSIGHT: Model and keyword approach are comparable.")
    print("    → Ensemble both for best results.")
else:
    print("  ★ INSIGHT: Model is doing better than keywords alone.")
    print("    → Focus on more training / better prompts.")
