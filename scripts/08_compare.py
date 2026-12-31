"""Collect the cross-validated summaries of all experiments into one Markdown table."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
exp_names = {"unet_convnext_s": "U-Net ConvNeXt-S + boundary heatmaps (main)", "unet_r34": "U-Net ResNet-34 + boundary heatmaps",
             "ablate_nohm": "U-Net ResNet-34, no boundary head", "unet_swin_t": "U-Net Swin-T + boundary heatmaps"}
um = 3.87
rows = ["| model | boundary error vs grader 1 (px / µm) | vs grader 2 (px) | mean layer Dice | fluid Dice | 10-fold ensemble (px, optimistic) |",
        "|---|---|---|---|---|---|"]
ref = None
for exp, label in exp_names.items():
    p = ROOT / "results" / "eval" / f"{exp}_summary.json"
    if not p.exists():
        continue
    s = json.load(open(p))
    if ref is None and "io" in s:
        ref = s
        rows.append(f"| *inter-observer (grader 1 vs 2)* | *{s['io']['mean']:.2f} ± {s['io']['sd']:.2f} / {s['io']['mean_um']:.1f}* | | | | |")
        if "auto" in s:
            rows.append(f"| *Duke GTDP algorithm (Chiu 2015)* | *{s['auto']['mean']:.2f} ± {s['auto']['sd']:.2f} / {s['auto']['mean_um']:.1f}* | | | | |")
    dice = [v["mean"] for k, v in s.items() if k.startswith("dice_") and k != "dice_FLUID"]
    fluid = s.get("dice_FLUID", {}).get("mean", float("nan"))
    ens = s.get("ensemble_g1", {}).get("mean", float("nan"))
    rows.append(f"| {label} | **{s['mad_g1']['mean']:.2f}** ± {s['mad_g1']['sd']:.2f} / {s['mad_g1']['mean_um']:.1f} | "
                f"{s['mad_g2']['mean']:.2f} | {sum(dice) / len(dice):.3f} | {fluid:.2f} | {ens:.2f} |")
text = "\n".join(rows)
print(text)
(ROOT / "results" / "eval" / "model_comparison.md").write_text(text + "\n")
