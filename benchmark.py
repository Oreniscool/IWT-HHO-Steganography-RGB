import argparse
import csv
import json
import os
from dataclasses import asdict
from typing import Dict, List, Optional, Tuple

import numpy as np
import matplotlib.pyplot as plt

import impl
import evaluate
from skimage import data, transform, img_as_ubyte
from PIL import Image

# Common images from skimage.data commonly used in papers/demos
COMMON_RGB = ["astronaut", "coffee", "rocket", "chelsea", "camera"]

# Greyscale counterparts: convert the RGB ones inside evaluate


def load_cover_by_name(name: str, size: Tuple[int, int]) -> np.ndarray:
    # Load known skimage images; convert to RGB if needed, then resize
    name = name.lower()
    if name == "astronaut":
        img = data.astronaut()  # RGB
    elif name == "coffee":
        img = data.coffee()  # RGB
    elif name == "rocket":
        img = data.rocket()  # RGB
    elif name == "chelsea":
        img = data.chelsea()  # RGB (cat)
    elif name == "camera":
        img = data.camera()  # grayscale 512x512
        img = np.stack([img, img, img], axis=2)  # promote to RGB for consistency
    else:
        img = data.astronaut()
    img_resized = transform.resize(img, size, anti_aliasing=True)
    return img_as_ubyte(img_resized)


def run_benchmark(
    names: List[str],
    cover_size: int,
    secret_size: int,
    k: int,
    search_agents: int,
    max_iter: int,
    trials: int,
    seed: Optional[int],
    out_dir: str,
    csv_out: str,
    json_out: str,
):
    os.makedirs(out_dir, exist_ok=True)

    rows: List[Dict] = []
    summary: Dict[str, Dict[str, float]] = {}

    for name in names:
        cover_rgb = load_cover_by_name(name, (cover_size, cover_size))
        # Evaluate directly on this cover array to ensure exact image selection
        res = evaluate.evaluate_on_cover_array(
            cover_rgb=cover_rgb,
            secret_color_path=None,
            secret_gray_path=None,
            secret_size=secret_size,
            k=k,
            search_agents=search_agents,
            max_iter=max_iter,
            trials=trials,
            seed=seed,
            save_images=True,
            report_out=os.path.join("artifacts/reports", f"report_{name}.json"),
            save_root="artifacts/images",
            image_label=name,
        )

        # Add identifier for plotting
        g = res["summary"]["grayscale"]
        r = res["summary"]["rgb"]
        summary[name] = {
            "gray_psnr": g["psnr_avg"],
            "rgb_psnr": r["psnr_avg"],
            "gray_ssim": g["ssim_avg"],
            "rgb_ssim": r["ssim_avg"],
            "gray_bpp": g["payload_bpp_avg"],
            "rgb_bpp": r["payload_bpp_avg"],
            "gray_time": g["total_time_sec_avg"],
            "rgb_time": r["total_time_sec_avg"],
            "rgb_dE_mean": r.get("deltaE_mean_avg", float("nan")),
        }

        # Also flatten per-trial for CSV
        for trial in res["trials"]:
            rows.append({
                "image": name,
                "trial": trial["trial"],
                "mode": "grayscale",
                **trial["grayscale"]["metrics"],
            })
            rows.append({
                "image": name,
                "trial": trial["trial"],
                "mode": "rgb",
                **trial["rgb"]["metrics"],
            })

    # Write CSV
    impl._ensure_parent_dir(csv_out)
    with open(csv_out, "w", newline="") as f:
        fieldnames = [
            "image", "trial", "mode", "psnr", "ssim", "mse", "payload_bits",
            "payload_bpp", "exact_match", "pixel_accuracy", "bit_accuracy",
            "embed_time_sec", "extract_time_sec", "total_time_sec",
            "deltaE_mean", "deltaE_max", "deltaE_p95",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)

    # Write JSON summary
    impl._ensure_parent_dir(json_out)
    with open(json_out, "w") as f:
        json.dump(summary, f, indent=2)

    # Create bar charts
    # 1) PSNR comparison
    labels = names
    x = np.arange(len(labels))
    width = 0.35
    fig, ax = plt.subplots(figsize=(10, 5))
    gray_vals = [summary[n]["gray_psnr"] for n in labels]
    rgb_vals = [summary[n]["rgb_psnr"] for n in labels]
    ax.bar(x - width/2, gray_vals, width, label="Grayscale")
    ax.bar(x + width/2, rgb_vals, width, label="RGB")
    ax.set_ylabel("PSNR (dB)")
    ax.set_title("PSNR by image and mode")
    ax.set_xticks(x, labels)
    ax.legend()
    plt.tight_layout()
    impl._ensure_parent_dir(os.path.join("artifacts/graphs", "dummy"))
    plt.savefig(os.path.join("artifacts/graphs", "psnr_bar.png"))
    plt.close(fig)

    # 2) SSIM comparison
    fig, ax = plt.subplots(figsize=(10, 5))
    gray_vals = [summary[n]["gray_ssim"] for n in labels]
    rgb_vals = [summary[n]["rgb_ssim"] for n in labels]
    ax.bar(x - width/2, gray_vals, width, label="Grayscale")
    ax.bar(x + width/2, rgb_vals, width, label="RGB")
    ax.set_ylabel("SSIM")
    ax.set_title("SSIM by image and mode")
    ax.set_xticks(x, labels)
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join("artifacts/graphs", "ssim_bar.png"))
    plt.close(fig)

    # 3) ΔE mean for RGB (visual fidelity)
    fig, ax = plt.subplots(figsize=(10, 5))
    rgb_vals = [summary[n]["rgb_dE_mean"] for n in labels]
    ax.bar(x, rgb_vals, width, color="#4e79a7")
    ax.set_ylabel("ΔE (mean)")
    ax.set_title("RGB ΔE (Lab) by image")
    ax.set_xticks(x, labels)
    plt.tight_layout()
    plt.savefig(os.path.join("artifacts/graphs", "deltaE_bar.png"))
    plt.close(fig)

    # 4) Runtime comparison
    fig, ax = plt.subplots(figsize=(10, 5))
    gray_vals = [summary[n]["gray_time"] for n in labels]
    rgb_vals = [summary[n]["rgb_time"] for n in labels]
    ax.bar(x - width/2, gray_vals, width, label="Grayscale")
    ax.bar(x + width/2, rgb_vals, width, label="RGB")
    ax.set_ylabel("Total time (s)")
    ax.set_title("Runtime by image and mode")
    ax.set_xticks(x, labels)
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join("artifacts/graphs", "runtime_bar.png"))
    plt.close(fig)

    print(f"Graphs written to: artifacts/graphs\nCSV: {csv_out}\nJSON summary: {json_out}")



def build_parser():
    p = argparse.ArgumentParser(description="Benchmark grayscale vs RGB across multiple images and plot bar charts")
    p.add_argument("--images", nargs="*", default=["astronaut", "coffee", "rocket", "chelsea", "camera"], help="Image names from skimage: astronaut, coffee, rocket, chelsea, camera")
    p.add_argument("--cover-size", type=int, default=512)
    p.add_argument("--secret-size", type=int, default=128)
    p.add_argument("--k", type=int, default=4)
    p.add_argument("--search-agents", type=int, default=10)
    p.add_argument("--max-iter", type=int, default=2)
    p.add_argument("--trials", type=int, default=1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out-dir", default="artifacts/bench")
    p.add_argument("--csv-out", default="artifacts/reports/benchmark.csv")
    p.add_argument("--json-out", default="artifacts/reports/benchmark_summary.json")
    return p


def main():
    args = build_parser().parse_args()
    run_benchmark(
        names=args.images,
        cover_size=args.cover_size,
        secret_size=args.secret_size,
        k=args.k,
        search_agents=args.search_agents,
        max_iter=args.max_iter,
        trials=args.trials,
        seed=args.seed,
        out_dir=args.out_dir,
        csv_out=args.csv_out,
        json_out=args.json_out,
    )


if __name__ == "__main__":
    main()
