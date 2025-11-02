import argparse
import json
import time
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

import impl

try:
    from skimage.metrics import structural_similarity as ssim
    from skimage import color
except Exception as e:
    raise SystemExit("scikit-image is required. Install it with: pip install scikit-image")


@dataclass
class ModeConfig:
    mode: str  # "rgb" or "grayscale"
    k: int
    search_agents: int
    max_iter: int


@dataclass
class Metrics:
    psnr: float
    ssim: float
    mse: float
    payload_bits: int
    payload_bpp: float
    exact_match: bool
    pixel_accuracy: float
    bit_accuracy: float
    embed_time_sec: float
    extract_time_sec: float
    total_time_sec: float
    # Color-only
    deltaE_mean: Optional[float] = None
    deltaE_max: Optional[float] = None
    deltaE_p95: Optional[float] = None


def _bits_equal_rate(a: np.ndarray, b: np.ndarray) -> float:
    abits = impl.image_to_bits(impl.ensure_uint8(a))
    bbits = impl.image_to_bits(impl.ensure_uint8(b))
    n = min(len(abits), len(bbits))
    if n == 0:
        return 0.0
    eq = sum(1 for i in range(n) if abits[i] == bbits[i])
    return eq / n


def _compute_metrics_grayscale(cover: np.ndarray, stego: np.ndarray, secret: np.ndarray, extracted: np.ndarray, payload_bits: int) -> Dict[str, Any]:
    # PSNR
    ps = impl.psnr(cover, stego)
    # SSIM
    ss = float(ssim(cover, stego, data_range=255))
    # MSE
    mse_val = float(np.mean((cover.astype(float) - stego.astype(float)) ** 2))
    # payload bpp relative to cover pixels
    bpp = payload_bits / float(cover.shape[0] * cover.shape[1])
    # extraction accuracy
    exact = bool(np.array_equal(secret, extracted))
    pix_acc = float(np.mean(secret == extracted))
    bit_acc = float(_bits_equal_rate(secret, extracted))
    return {
        "psnr": float(ps),
        "ssim": ss,
        "mse": mse_val,
        "payload_bits": int(payload_bits),
        "payload_bpp": float(bpp),
        "exact_match": exact,
        "pixel_accuracy": pix_acc,
        "bit_accuracy": bit_acc,
    }


def _compute_metrics_rgb(cover: np.ndarray, stego: np.ndarray, secret: np.ndarray, extracted: np.ndarray, payload_bits: int) -> Dict[str, Any]:
    # PSNR (color)
    ps = impl.psnr_color(cover, stego)
    # SSIM (color)
    ss = float(ssim(cover, stego, data_range=255, channel_axis=2))
    # MSE
    mse_val = float(np.mean((cover.astype(float) - stego.astype(float)) ** 2))
    # payload bpp relative to cover pixels
    bpp = payload_bits / float(cover.shape[0] * cover.shape[1])
    # deltaE in Lab
    cover_lab = color.rgb2lab(impl.ensure_uint8(cover))
    stego_lab = color.rgb2lab(impl.ensure_uint8(stego))
    dE = color.deltaE_cie76(cover_lab, stego_lab)
    dE_mean = float(np.mean(dE))
    dE_max = float(np.max(dE))
    dE_p95 = float(np.percentile(dE, 95))
    # extraction accuracy
    exact = bool(np.array_equal(secret, extracted))
    pix_acc = float(np.mean(secret == extracted))
    bit_acc = float(_bits_equal_rate(secret, extracted))
    return {
        "psnr": float(ps),
        "ssim": ss,
        "mse": mse_val,
        "payload_bits": int(payload_bits),
        "payload_bpp": float(bpp),
        "exact_match": exact,
        "pixel_accuracy": pix_acc,
        "bit_accuracy": bit_acc,
        "deltaE_mean": dE_mean,
        "deltaE_max": dE_max,
        "deltaE_p95": dE_p95,
    }


def run_trial(
    *,
    cover_rgb: np.ndarray,
    secret_gray: np.ndarray,
    secret_rgb: np.ndarray,
    cfg: ModeConfig,
    save_images: bool = False,
    save_root: Optional[str] = None,
    image_label: Optional[str] = None,
    trial_index: int = 1,
) -> Tuple[Metrics, Dict[str, Any]]:
    H, W = cover_rgb.shape[:2]
    # prepare mode-specific inputs
    if cfg.mode == "grayscale":
        cover = np.array(Image.fromarray(impl.ensure_uint8(cover_rgb)).convert("L"))
        secret = impl.ensure_uint8(secret_gray)
        payload_bits = int(secret.shape[0] * secret.shape[1] * 8)
        t0 = time.time()
        ev = impl.find_ev_grayscale(cover, secret, cfg.k, cfg.search_agents, cfg.max_iter)
        stego = impl.embed_grayscale(cover, secret, ev, cfg.k)
        t1 = time.time()
        extracted = impl.extract_grayscale(stego, ev, secret.shape, cfg.k)
        t2 = time.time()
        metrics_dict = _compute_metrics_grayscale(cover, stego, secret, extracted, payload_bits)
    else:
        cover = impl.ensure_uint8(cover_rgb)
        secret = impl.ensure_uint8(secret_rgb)
        payload_bits = int(secret.shape[0] * secret.shape[1] * 3 * 8)
        t0 = time.time()
        ev = impl.find_ev_rgb(cover, secret, cfg.k, cfg.search_agents, cfg.max_iter)
        stego = impl.embed_rgb(cover, secret, ev, cfg.k)
        t1 = time.time()
        extracted = impl.extract_rgb(stego, ev, secret.shape, cfg.k)
        t2 = time.time()
        metrics_dict = _compute_metrics_rgb(cover, stego, secret, extracted, payload_bits)

    # Optional saving of artifacts per image/mode
    if save_images and save_root and image_label:
        subdir = f"{save_root}/{image_label}/trial_{trial_index}/{cfg.mode}"
        impl.save_image_array(cover, f"{subdir}/cover.png")
        impl.save_image_array(secret, f"{subdir}/secret.png")
        impl.save_image_array(stego, f"{subdir}/stego.png")
        impl.save_image_array(extracted, f"{subdir}/extracted.png")

    metrics = Metrics(
        psnr=metrics_dict["psnr"],
        ssim=metrics_dict["ssim"],
        mse=metrics_dict["mse"],
        payload_bits=metrics_dict["payload_bits"],
        payload_bpp=metrics_dict["payload_bpp"],
        exact_match=metrics_dict["exact_match"],
        pixel_accuracy=metrics_dict["pixel_accuracy"],
        bit_accuracy=metrics_dict["bit_accuracy"],
        embed_time_sec=(t1 - t0),
        extract_time_sec=(t2 - t1),
        total_time_sec=(t2 - t0),
        deltaE_mean=metrics_dict.get("deltaE_mean"),
        deltaE_max=metrics_dict.get("deltaE_max"),
        deltaE_p95=metrics_dict.get("deltaE_p95"),
    )

    artifacts = {
        "cover_shape": list(cover.shape),
        "secret_shape": list(secret.shape),
        "stego_shape": list(stego.shape),
        "ev_len": int(len(ev)),
    }
    return metrics, artifacts


def evaluate(
    *,
    cover_path: Optional[str],
    cover_size: int,
    secret_color_path: Optional[str],
    secret_gray_path: Optional[str],
    secret_size: int,
    k: int,
    search_agents: int,
    max_iter: int,
    trials: int,
    seed: Optional[int],
    save_images: bool,
    report_out: str,
) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)

    # Load cover as RGB once
    cover_rgb = impl.load_cover_image(cover_path, "rgb", (cover_size, cover_size))

    # Prepare base grayscale cover
    cover_gray = np.array(Image.fromarray(impl.ensure_uint8(cover_rgb)).convert("L"))

    results: Dict[str, Any] = {
        "config": {
            "cover_path": cover_path,
            "cover_size": cover_size,
            "secret_color_path": secret_color_path,
            "secret_gray_path": secret_gray_path,
            "secret_size": secret_size,
            "k": k,
            "search_agents": search_agents,
            "max_iter": max_iter,
            "trials": trials,
            "seed": seed,
        },
        "trials": [],
        "summary": {},
    }

    # Pre-load secrets if provided
    def load_secret_from_path(path: str, mode: str, size: Tuple[int, int]) -> np.ndarray:
        img = Image.open(path)
        if mode == "rgb":
            img = img.convert("RGB")
        else:
            img = img.convert("L")
        img = img.resize(size, impl.resample_filter)
        return np.array(img, dtype=np.uint8)

    for t in range(trials):
        # Choose consistent crop location for fair comparison when secrets are not provided
        H, W = cover_rgb.shape[:2]
        S = secret_size
        if secret_color_path:
            secret_rgb = load_secret_from_path(secret_color_path, "rgb", (S, S))
        else:
            # random crop from cover_rgb
            top = int(rng.integers(0, H - S + 1))
            left = int(rng.integers(0, W - S + 1))
            secret_rgb = cover_rgb[top : top + S, left : left + S, :]

        if secret_gray_path:
            secret_gray = load_secret_from_path(secret_gray_path, "grayscale", (S, S))
        else:
            # use same region for grayscale
            if secret_color_path:
                # if color secret supplied externally, just crop grayscale from cover center
                top_g = int(rng.integers(0, H - S + 1))
                left_g = int(rng.integers(0, W - S + 1))
            else:
                top_g, left_g = top, left  # align with color crop
            secret_gray = cover_gray[top_g : top_g + S, left_g : left_g + S]

        # Grayscale trial
        gray_cfg = ModeConfig(mode="grayscale", k=k, search_agents=search_agents, max_iter=max_iter)
        gray_metrics, gray_artifacts = run_trial(
            cover_rgb=cover_rgb,
            secret_gray=secret_gray,
            secret_rgb=secret_rgb,
            cfg=gray_cfg,
        )

        # Color trial
        rgb_cfg = ModeConfig(mode="rgb", k=k, search_agents=search_agents, max_iter=max_iter)
        rgb_metrics, rgb_artifacts = run_trial(
            cover_rgb=cover_rgb,
            secret_gray=secret_gray,
            secret_rgb=secret_rgb,
            cfg=rgb_cfg,
        )

        trial_record = {
            "trial": t + 1,
            "grayscale": {"metrics": asdict(gray_metrics), "artifacts": gray_artifacts},
            "rgb": {"metrics": asdict(rgb_metrics), "artifacts": rgb_artifacts},
        }
        results["trials"].append(trial_record)

    # Aggregate summary across trials
    def agg(key: str, mode: str) -> float:
        vals: List[float] = [trial[mode]["metrics"][key] for trial in results["trials"]]
        return float(np.mean(vals)) if vals else float("nan")

    def agg_bool_rate(key: str, mode: str) -> float:
        vals: List[bool] = [trial[mode]["metrics"][key] for trial in results["trials"]]
        return float(np.mean([1.0 if v else 0.0 for v in vals])) if vals else 0.0

    summary = {
        "grayscale": {
            "psnr_avg": agg("psnr", "grayscale"),
            "ssim_avg": agg("ssim", "grayscale"),
            "mse_avg": agg("mse", "grayscale"),
            "payload_bpp_avg": agg("payload_bpp", "grayscale"),
            "exact_match_rate": agg_bool_rate("exact_match", "grayscale"),
            "pixel_accuracy_avg": agg("pixel_accuracy", "grayscale"),
            "bit_accuracy_avg": agg("bit_accuracy", "grayscale"),
            "embed_time_sec_avg": agg("embed_time_sec", "grayscale"),
            "extract_time_sec_avg": agg("extract_time_sec", "grayscale"),
            "total_time_sec_avg": agg("total_time_sec", "grayscale"),
        },
        "rgb": {
            "psnr_avg": agg("psnr", "rgb"),
            "ssim_avg": agg("ssim", "rgb"),
            "mse_avg": agg("mse", "rgb"),
            "payload_bpp_avg": agg("payload_bpp", "rgb"),
            "exact_match_rate": agg_bool_rate("exact_match", "rgb"),
            "pixel_accuracy_avg": agg("pixel_accuracy", "rgb"),
            "bit_accuracy_avg": agg("bit_accuracy", "rgb"),
            "deltaE_mean_avg": agg("deltaE_mean", "rgb"),
            "deltaE_max_avg": agg("deltaE_max", "rgb"),
            "deltaE_p95_avg": agg("deltaE_p95", "rgb"),
            "embed_time_sec_avg": agg("embed_time_sec", "rgb"),
            "extract_time_sec_avg": agg("extract_time_sec", "rgb"),
            "total_time_sec_avg": agg("total_time_sec", "rgb"),
        },
    }

    results["summary"] = summary

    impl._ensure_parent_dir(report_out)
    impl._ensure_parent_dir(report_out)
    with open(report_out, "w") as f:
        json.dump(results, f, indent=2)

    return results


def evaluate_on_cover_array(
    *,
    cover_rgb: np.ndarray,
    secret_color_path: Optional[str],
    secret_gray_path: Optional[str],
    secret_size: int,
    k: int,
    search_agents: int,
    max_iter: int,
    trials: int,
    seed: Optional[int],
    save_images: bool,
    report_out: str,
    save_root: Optional[str] = None,
    image_label: Optional[str] = None,
) -> Dict[str, Any]:
    """Evaluate using a provided RGB cover array; mirrors evaluate() but skips loading cover from disk."""
    rng = np.random.default_rng(seed)

    cover_rgb = impl.ensure_uint8(cover_rgb)
    cover_size = cover_rgb.shape[0]
    cover_gray = np.array(Image.fromarray(cover_rgb).convert("L"))

    results: Dict[str, Any] = {
        "config": {
            "cover_path": None,
            "cover_size": cover_size,
            "secret_color_path": secret_color_path,
            "secret_gray_path": secret_gray_path,
            "secret_size": secret_size,
            "k": k,
            "search_agents": search_agents,
            "max_iter": max_iter,
            "trials": trials,
            "seed": seed,
        },
        "trials": [],
        "summary": {},
    }

    def load_secret_from_path(path: str, mode: str, size: Tuple[int, int]) -> np.ndarray:
        img = Image.open(path)
        if mode == "rgb":
            img = img.convert("RGB")
        else:
            img = img.convert("L")
        img = img.resize(size, impl.resample_filter)
        return np.array(img, dtype=np.uint8)

    for t in range(trials):
        H, W = cover_rgb.shape[:2]
        S = secret_size
        if secret_color_path:
            secret_rgb = load_secret_from_path(secret_color_path, "rgb", (S, S))
        else:
            top = int(rng.integers(0, H - S + 1))
            left = int(rng.integers(0, W - S + 1))
            secret_rgb = cover_rgb[top : top + S, left : left + S, :]

        if secret_gray_path:
            secret_gray = load_secret_from_path(secret_gray_path, "grayscale", (S, S))
        else:
            if secret_color_path:
                top_g = int(rng.integers(0, H - S + 1))
                left_g = int(rng.integers(0, W - S + 1))
            else:
                top_g, left_g = top, left
            secret_gray = cover_gray[top_g : top_g + S, left_g : left_g + S]

        gray_cfg = ModeConfig(mode="grayscale", k=k, search_agents=search_agents, max_iter=max_iter)
        gray_metrics, gray_artifacts = run_trial(
            cover_rgb=cover_rgb,
            secret_gray=secret_gray,
            secret_rgb=secret_rgb,
            cfg=gray_cfg,
            save_images=save_images,
            save_root=save_root,
            image_label=image_label,
            trial_index=t + 1,
        )

        rgb_cfg = ModeConfig(mode="rgb", k=k, search_agents=search_agents, max_iter=max_iter)
        rgb_metrics, rgb_artifacts = run_trial(
            cover_rgb=cover_rgb,
            secret_gray=secret_gray,
            secret_rgb=secret_rgb,
            cfg=rgb_cfg,
            save_images=save_images,
            save_root=save_root,
            image_label=image_label,
            trial_index=t + 1,
        )

        trial_record = {
            "trial": t + 1,
            "grayscale": {"metrics": asdict(gray_metrics), "artifacts": gray_artifacts},
            "rgb": {"metrics": asdict(rgb_metrics), "artifacts": rgb_artifacts},
        }
        results["trials"].append(trial_record)

    def agg(key: str, mode: str) -> float:
        vals: List[float] = [trial[mode]["metrics"][key] for trial in results["trials"]]
        return float(np.mean(vals)) if vals else float("nan")

    def agg_bool_rate(key: str, mode: str) -> float:
        vals: List[bool] = [trial[mode]["metrics"][key] for trial in results["trials"]]
        return float(np.mean([1.0 if v else 0.0 for v in vals])) if vals else 0.0

    summary = {
        "grayscale": {
            "psnr_avg": agg("psnr", "grayscale"),
            "ssim_avg": agg("ssim", "grayscale"),
            "mse_avg": agg("mse", "grayscale"),
            "payload_bpp_avg": agg("payload_bpp", "grayscale"),
            "exact_match_rate": agg_bool_rate("exact_match", "grayscale"),
            "pixel_accuracy_avg": agg("pixel_accuracy", "grayscale"),
            "bit_accuracy_avg": agg("bit_accuracy", "grayscale"),
            "embed_time_sec_avg": agg("embed_time_sec", "grayscale"),
            "extract_time_sec_avg": agg("extract_time_sec", "grayscale"),
            "total_time_sec_avg": agg("total_time_sec", "grayscale"),
        },
        "rgb": {
            "psnr_avg": agg("psnr", "rgb"),
            "ssim_avg": agg("ssim", "rgb"),
            "mse_avg": agg("mse", "rgb"),
            "payload_bpp_avg": agg("payload_bpp", "rgb"),
            "exact_match_rate": agg_bool_rate("exact_match", "rgb"),
            "pixel_accuracy_avg": agg("pixel_accuracy", "rgb"),
            "bit_accuracy_avg": agg("bit_accuracy", "rgb"),
            "deltaE_mean_avg": agg("deltaE_mean", "rgb"),
            "deltaE_max_avg": agg("deltaE_max", "rgb"),
            "deltaE_p95_avg": agg("deltaE_p95", "rgb"),
            "embed_time_sec_avg": agg("embed_time_sec", "rgb"),
            "extract_time_sec_avg": agg("extract_time_sec", "rgb"),
            "total_time_sec_avg": agg("total_time_sec", "rgb"),
        },
    }

    results["summary"] = summary

    with open(report_out, "w") as f:
        json.dump(results, f, indent=2)

    return results


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Evaluate grayscale vs RGB steganography pipelines with metrics")
    p.add_argument("--cover", default=None, help="Path to cover image (default: astronaut)")
    p.add_argument("--cover-size", type=int, default=512, help="Cover size (square)")
    p.add_argument("--secret-color", default=None, help="Path to color secret (optional)")
    p.add_argument("--secret-gray", default=None, help="Path to grayscale secret (optional)")
    p.add_argument("--secret-size", type=int, default=128, help="Secret size (square)")
    p.add_argument("--k", type=int, default=4, help="Embedding parameter (bits per coefficient)")
    p.add_argument("--search-agents", type=int, default=10, help="HHO search agents")
    p.add_argument("--max-iter", type=int, default=2, help="HHO max iterations")
    p.add_argument("--trials", type=int, default=1, help="Number of trials to average metrics")
    p.add_argument("--seed", type=int, default=None, help="Random seed for reproducibility")
    p.add_argument("--report-out", default="artifacts/reports/evaluation_report.json", help="Output JSON report path")
    p.add_argument("--save-images", action="store_true", help="(Reserved) Save stego/extracted images per trial")
    return p


def main():
    args = build_parser().parse_args()
    res = evaluate(
        cover_path=args.cover,
        cover_size=args.cover_size,
        secret_color_path=args.secret_color,
        secret_gray_path=args.secret_gray,
        secret_size=args.secret_size,
        k=args.k,
        search_agents=args.search_agents,
        max_iter=args.max_iter,
        trials=args.trials,
        seed=args.seed,
        save_images=args.save_images,
        report_out=args.report_out,
    )
    # Compact console summary
    print("\n=== Evaluation Summary ===")
    for mode in ("grayscale", "rgb"):
        s = res["summary"][mode]
        print(f"{mode.upper():>10} | PSNR: {s['psnr_avg']:.2f} dB | SSIM: {s['ssim_avg']:.4f} | bpp: {s['payload_bpp_avg']:.4f} | Exact: {s['exact_match_rate']:.2f} | Time: {s['total_time_sec_avg']:.3f}s")
        if mode == "rgb":
            print(f"           ΔE mean: {s['deltaE_mean_avg']:.3f} | ΔE p95: {s['deltaE_p95_avg']:.3f} | ΔE max: {s['deltaE_max_avg']:.3f}")
    print(f"Report written to: {args.report_out}")


if __name__ == "__main__":
    main()
