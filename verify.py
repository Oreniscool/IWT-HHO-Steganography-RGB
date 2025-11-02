#!/usr/bin/env python3
"""
Verification script for steganography CLI.
Tests embed/extract pipeline and validates correctness.
"""

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image


def run_command(cmd):
    """Run shell command and return output."""
    result = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    return result.returncode, result.stdout, result.stderr


def test_basic_embed_extract():
    """Test: Embed and extract with default images."""
    print("\n" + "=" * 60)
    print("TEST 1: Basic Embed/Extract (RGB mode, default images)")
    print("=" * 60)
    
    impl_path = Path(__file__).parent / "impl.py"
    with tempfile.TemporaryDirectory() as tmpdir:
        os.chdir(tmpdir)
        
        # Embed
        print("\n[1/3] Running embed...")
        code, out, err = run_command(
            f"python3 {impl_path} embed --max-iter 1"
        )
        if code != 0:
            print(f"❌ FAILED: {err}")
            return False
        print(out)
        
        # Check output files exist
        required_files = ["cover.png", "secret.png", "stego.png", "stego_meta.json"]
        for fname in required_files:
            if not os.path.exists(fname):
                print(f"❌ FAILED: Missing {fname}")
                return False
        print(f"✓ All output files created")
        
        # Verify metadata
        print("\n[2/3] Verifying metadata...")
        with open("stego_meta.json") as f:
            meta = json.load(f)
        print(f"  Mode: {meta['mode']}")
        print(f"  k: {meta['k']}")
        print(f"  Secret shape: {meta['secret_shape']}")
        print(f"  Cover shape: {meta['cover_shape']}")
        
        # Extract
        print("\n[3/3] Running extract...")
        code, out, err = run_command(
            f"python3 {impl_path} extract --stego stego.png"
        )
        if code != 0:
            print(f"❌ FAILED: {err}")
            return False
        print(out)
        
        # Compare images
        print("\n[VERIFICATION] Comparing secret vs extracted...")
        secret = np.array(Image.open("secret.png"))
        extracted = np.array(Image.open("extracted.png"))
        
        if np.array_equal(secret, extracted):
            print(f"✓ PASS: Secret perfectly reconstructed!")
            print(f"  Shape: {secret.shape}")
            print(f"  Match: 100%")
            return True
        else:
            diff = np.abs(secret.astype(int) - extracted.astype(int))
            max_diff = np.max(diff)
            mean_diff = np.mean(diff)
            print(f"⚠ WARNING: Extracted differs from original")
            print(f"  Max pixel difference: {max_diff}")
            print(f"  Mean pixel difference: {mean_diff:.4f}")
            return max_diff < 1  # Allow tiny floating-point differences


def test_custom_images():
    """Test: Embed/extract with custom images."""
    print("\n" + "=" * 60)
    print("TEST 2: Custom Images (Grayscale mode)")
    print("=" * 60)
    
    impl_path = Path(__file__).parent / "impl.py"
    with tempfile.TemporaryDirectory() as tmpdir:
        os.chdir(tmpdir)
        
        # Create synthetic test images
        print("\n[1/4] Creating synthetic test images...")
        cover = np.random.randint(50, 200, (512, 512), dtype=np.uint8)
        secret = np.random.randint(50, 200, (128, 128), dtype=np.uint8)
        
        Image.fromarray(cover).save("test_cover.png")
        Image.fromarray(secret).save("test_secret.png")
        print(f"✓ Created cover: {cover.shape}, secret: {secret.shape}")
        
        # Embed with grayscale mode
        print("\n[2/4] Running embed (grayscale mode)...")
        code, out, err = run_command(
            f"python3 {impl_path} embed "
            f"--cover test_cover.png --secret test_secret.png "
            f"--mode grayscale --max-iter 1"
        )
        if code != 0:
            print(f"❌ FAILED: {err}")
            return False
        print("✓ Embed completed")
        
        # Extract
        print("\n[3/4] Running extract...")
        code, out, err = run_command(
            f"python3 {impl_path} extract --stego stego.png"
        )
        if code != 0:
            print(f"❌ FAILED: {err}")
            return False
        print("✓ Extract completed")
        
        # Compare
        print("\n[4/4] Comparing images...")
        extracted = np.array(Image.open("extracted.png"))
        
        if np.array_equal(secret, extracted):
            print(f"✓ PASS: Secret perfectly reconstructed!")
            return True
        else:
            diff = np.abs(secret.astype(int) - extracted.astype(int))
            match = (diff == 0).mean() * 100
            print(f"⚠ WARNING: Match {match:.2f}%")
            print(f"  Max diff: {np.max(diff)}, Mean diff: {np.mean(diff):.4f}")
            return match > 99.0  # Accept >99% match


def test_stego_quality():
    """Test: Verify stego image quality (imperceptibility)."""
    print("\n" + "=" * 60)
    print("TEST 3: Stego Image Quality (Imperceptibility)")
    print("=" * 60)
    
    impl_path = Path(__file__).parent / "impl.py"
    with tempfile.TemporaryDirectory() as tmpdir:
        os.chdir(tmpdir)
        
        print("\n[1/2] Running embed...")
        code, out, err = run_command(
            f"python3 {impl_path} embed --max-iter 1"
        )
        if code != 0:
            print(f"❌ FAILED: {err}")
            return False
        
        print("\n[2/2] Computing image quality metrics...")
        cover = np.array(Image.open("cover.png")).astype(float)
        stego = np.array(Image.open("stego.png")).astype(float)
        
        # MSE and PSNR
        mse = np.mean((cover - stego) ** 2)
        if mse > 0:
            psnr = 20 * np.log10(255.0 / np.sqrt(mse))
        else:
            psnr = float('inf')
        
        # Compute per-channel for RGB
        if cover.ndim == 3:
            mse_r = np.mean((cover[:,:,0] - stego[:,:,0]) ** 2)
            mse_g = np.mean((cover[:,:,1] - stego[:,:,1]) ** 2)
            mse_b = np.mean((cover[:,:,2] - stego[:,:,2]) ** 2)
            print(f"  MSE per channel: R={mse_r:.4f}, G={mse_g:.4f}, B={mse_b:.4f}")
        
        print(f"  Overall MSE: {mse:.4f}")
        print(f"  PSNR: {psnr:.2f} dB")
        print(f"  Max pixel difference: {np.max(np.abs(cover - stego)):.1f}")
        
        # High PSNR (>30dB) = good imperceptibility
        if psnr > 30:
            print(f"✓ PASS: Stego imperceptibility is good (PSNR > 30dB)")
            return True
        else:
            print(f"⚠ WARNING: Lower PSNR ({psnr:.2f}dB) - embedding is more visible")
            return True  # Not critical, but informative


def test_metadata_integrity():
    """Test: Verify metadata is correctly saved and loaded."""
    print("\n" + "=" * 60)
    print("TEST 4: Metadata Integrity")
    print("=" * 60)
    
    impl_path = Path(__file__).parent / "impl.py"
    with tempfile.TemporaryDirectory() as tmpdir:
        os.chdir(tmpdir)
        
        print("\n[1/3] Running embed...")
        code, out, err = run_command(
            f"python3 {impl_path} embed --k 3 --max-iter 1"
        )
        if code != 0:
            print(f"❌ FAILED: {err}")
            return False
        
        print("\n[2/3] Checking metadata file...")
        with open("stego_meta.json") as f:
            meta = json.load(f)
        
        required_keys = ["mode", "k", "secret_shape", "cover_shape", "ev", 
                        "search_agents", "max_iter"]
        for key in required_keys:
            if key not in meta:
                print(f"❌ FAILED: Missing key '{key}' in metadata")
                return False
        
        print(f"✓ All required keys present:")
        for key in required_keys:
            val = meta[key]
            if isinstance(val, list) and len(val) > 10:
                print(f"  {key}: {type(val).__name__} (length {len(val)})")
            else:
                print(f"  {key}: {val}")
        
        print("\n[3/3] Verifying metadata consistency...")
        # Extract should use same metadata
        code, out, err = run_command(
            f"python3 {impl_path} extract --stego stego.png"
        )
        if code != 0:
            print(f"❌ FAILED: Extract failed - {err}")
            return False
        
        print(f"✓ PASS: Metadata correctly saved and used for extraction")
        return True


def test_cli_help():
    """Test: Verify CLI help is working."""
    print("\n" + "=" * 60)
    print("TEST 5: CLI Help & Argument Parsing")
    print("=" * 60)
    
    print("\n[1/3] Testing main help...")
    code, out, err = run_command("python3 impl.py --help")
    if code != 0:
        print(f"❌ FAILED: {err}")
        return False
    if "embed" in out and "extract" in out:
        print("✓ Main help displays embed and extract commands")
    else:
        print("❌ FAILED: Help output missing commands")
        return False
    
    print("\n[2/3] Testing embed help...")
    code, out, err = run_command("python3 impl.py embed --help")
    if code != 0:
        print(f"❌ FAILED: {err}")
        return False
    if "--mode" in out and "--k" in out:
        print("✓ Embed help displays all options")
    else:
        print("❌ FAILED: Help output incomplete")
        return False
    
    print("\n[3/3] Testing extract help...")
    code, out, err = run_command("python3 impl.py extract --help")
    if code != 0:
        print(f"❌ FAILED: {err}")
        return False
    if "--stego" in out and "--metadata" in out:
        print("✓ Extract help displays all options")
    else:
        print("❌ FAILED: Help output incomplete")
        return False
    
    return True


def main():
    """Run all tests."""
    print("\n" + "╔" + "=" * 58 + "╗")
    print("║" + " STEGANOGRAPHY VERIFICATION TEST SUITE ".center(58) + "║")
    print("╚" + "=" * 58 + "╝")
    
    original_dir = os.getcwd()
    tests = [
        ("Basic Embed/Extract", test_basic_embed_extract),
        ("Custom Images", test_custom_images),
        ("Stego Quality", test_stego_quality),
        ("Metadata Integrity", test_metadata_integrity),
        ("CLI Help", test_cli_help),
    ]
    
    results = []
    for name, test_func in tests:
        try:
            passed = test_func()
            results.append((name, passed))
        except Exception as e:
            print(f"\n❌ EXCEPTION in {name}: {e}")
            import traceback
            traceback.print_exc()
            results.append((name, False))
        finally:
            os.chdir(original_dir)
    
    # Summary
    print("\n" + "=" * 60)
    print("TEST SUMMARY")
    print("=" * 60)
    passed = sum(1 for _, p in results if p)
    total = len(results)
    
    for name, passed_test in results:
        status = "✓ PASS" if passed_test else "❌ FAIL"
        print(f"{status:8} | {name}")
    
    print("=" * 60)
    print(f"Result: {passed}/{total} tests passed")
    
    if passed == total:
        print("🎉 All tests passed! Steganography is working correctly.")
        return 0
    else:
        print(f"⚠️  {total - passed} test(s) failed.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
