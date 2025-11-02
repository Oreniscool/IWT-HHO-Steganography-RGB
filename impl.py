import argparse
import os
import json
import math
import random
import sys
import time

import numpy as np
from PIL import Image

MAX_ITER = 1

class solution:
    def __init__(self):
        self.best = 0
        self.bestIndividual = []
        self.convergence = []
        self.optimizer = ""
        self.objfname = ""
        self.startTime = ""
        self.endTime = ""
        self.executionTime = 0

def HHO(objf, lb, ub, dim, SearchAgents_no, Max_iter):
    Rabbit_Location = np.zeros(dim)
    Rabbit_Energy = float("inf")

    if not isinstance(lb, list):
        lb = [lb] * dim
    if not isinstance(ub, list):
        ub = [ub] * dim
    lb = np.asarray(lb)
    ub = np.asarray(ub)

    X = np.asarray([np.random.uniform(0, 1, dim) * (ub - lb) + lb for _ in range(SearchAgents_no)])

    convergence_curve = np.zeros(Max_iter)

    s = solution()
    timerStart = time.time()
    s.startTime = time.strftime("%Y-%m-%d-%H-%M-%S")

    t = 0
    while t < Max_iter:
        print(f"HHO iteration {t}/{Max_iter}")
        for i in range(SearchAgents_no):
            X[i, :] = np.clip(X[i, :], lb, ub)
            fitness = objf(X[i, :])
            if fitness < Rabbit_Energy:
                Rabbit_Energy = fitness
                Rabbit_Location = X[i, :].copy()

        E1 = 2 * (1 - (t / Max_iter))

        for i in range(SearchAgents_no):
            E0 = 2 * random.random() - 1
            Escaping_Energy = E1 * E0

            if abs(Escaping_Energy) >= 1:
                q = random.random()
                rand_Hawk_index = math.floor(SearchAgents_no * random.random())
                X_rand = X[rand_Hawk_index, :]
                if q < 0.5:
                    X[i, :] = X_rand - random.random() * abs(X_rand - 2 * random.random() * X[i, :])
                else:
                    X[i, :] = (Rabbit_Location - np.mean(X, axis=0)) - random.random() * ((ub - lb) * random.random() + lb)
            else:
                r = random.random()
                if r >= 0.5 and abs(Escaping_Energy) < 0.5:
                    X[i, :] = Rabbit_Location - Escaping_Energy * abs(Rabbit_Location - X[i, :])
                if r >= 0.5 and abs(Escaping_Energy) >= 0.5:
                    Jump_strength = 2 * (1 - random.random())
                    X[i, :] = (Rabbit_Location - X[i, :]) - Escaping_Energy * abs(Jump_strength * Rabbit_Location - X[i, :])
                if r < 0.5 and abs(Escaping_Energy) >= 0.5:
                    Jump_strength = 2 * (1 - random.random())
                    X1 = Rabbit_Location - Escaping_Energy * abs(Jump_strength * Rabbit_Location - X[i, :])
                    X1 = np.clip(X1, lb, ub)
                    if objf(X1) < fitness:
                        X[i, :] = X1.copy()
                    else:
                        X2 = Rabbit_Location - Escaping_Energy * abs(Jump_strength * Rabbit_Location - X[i, :]) + np.random.randn(dim) * Levy(dim)
                        X2 = np.clip(X2, lb, ub)
                        if objf(X2) < fitness:
                            X[i, :] = X2.copy()
                if r < 0.5 and abs(Escaping_Energy) < 0.5:
                    Jump_strength = 2 * (1 - random.random())
                    X1 = Rabbit_Location - Escaping_Energy * abs(Jump_strength * Rabbit_Location - np.mean(X, axis=0))
                    X1 = np.clip(X1, lb, ub)
                    if objf(X1) < fitness:
                        X[i, :] = X1.copy()
                    else:
                        X2 = Rabbit_Location - Escaping_Energy * abs(Jump_strength * Rabbit_Location - np.mean(X, axis=0)) + np.random.randn(dim) * Levy(dim)
                        X2 = np.clip(X2, lb, ub)
                        if objf(X2) < fitness:
                            X[i, :] = X2.copy()

        convergence_curve[t] = Rabbit_Energy
        t += 1

    timerEnd = time.time()
    s.endTime = time.strftime("%Y-%m-%d-%H-%M-%S")
    s.executionTime = timerEnd - timerStart
    s.convergence = convergence_curve
    s.optimizer = "HHO"
    s.objfname = objf.__name__
    s.best = Rabbit_Energy
    s.bestIndividual = Rabbit_Location
    return s

def Levy(dim):
    beta = 1.5
    sigma = (math.gamma(1 + beta) * math.sin(math.pi * beta / 2) / (math.gamma((1 + beta) / 2) * beta * 2**((beta - 1) / 2))) ** (1 / beta)
    u = 0.01 * np.random.randn(dim) * sigma
    v = np.random.randn(dim)
    zz = np.power(np.absolute(v), (1 / beta))
    step = np.divide(u, zz)
    return step

# Integer Wavelet Transform (Haar lifting scheme)
def iwt1d(x):
    x = x.astype(int)
    n = len(x)
    l = np.zeros(n//2, dtype=int)
    h = np.zeros(n//2, dtype=int)
    for i in range(n//2):
        even = x[2*i]
        odd = x[2*i + 1]
        h[i] = odd - even
        l[i] = even + (h[i] // 2)
    return l, h

def idwt1d(l, h):
    l = l.astype(int)
    h = h.astype(int)
    n = len(l)
    x = np.zeros(2*n, dtype=int)
    for i in range(n):
        even = l[i] - (h[i] // 2)
        odd = even + h[i]
        x[2*i] = even
        x[2*i + 1] = odd
    return x

def iwt2d(img):
    img = img.astype(int)
    rows, cols = img.shape
    temp = np.zeros((rows, cols), dtype=int)
    for r in range(rows):
        l, h = iwt1d(img[r, :])
        temp[r, :cols//2] = l
        temp[r, cols//2:] = h
    ll = np.zeros((rows//2, cols//2), dtype=int)
    lh = np.zeros((rows//2, cols//2), dtype=int)
    hl = np.zeros((rows//2, cols//2), dtype=int)
    hh = np.zeros((rows//2, cols//2), dtype=int)
    for c in range(cols//2):
        l_col, h_col = iwt1d(temp[:, c])
        ll[:, c] = l_col
        hl[:, c] = h_col
    for c in range(cols//2, cols):
        l_col, h_col = iwt1d(temp[:, c])
        lh[:, c - cols//2] = l_col
        hh[:, c - cols//2] = h_col
    return ll, lh, hl, hh

def idwt2d(ll, lh, hl, hh):
    ll = ll.astype(int)
    lh = lh.astype(int)
    hl = hl.astype(int)
    hh = hh.astype(int)
    rows, cols = ll.shape
    temp = np.zeros((rows*2, cols*2), dtype=int)
    for c in range(cols):
        temp[:, c] = idwt1d(ll[:, c], hl[:, c])
        temp[:, c + cols] = idwt1d(lh[:, c], hh[:, c])
    reconstructed = np.zeros((rows*2, cols*2), dtype=int)
    for r in range(rows*2):
        reconstructed[r, :] = idwt1d(temp[r, :cols], temp[r, cols:])
    return reconstructed

# OPAP function for a coeff, orig, embedded, k
def opap(coeff_new, coeff_orig, k):
    candidates = [coeff_new, coeff_new - (1 << k), coeff_new + (1 << k)]
    diffs = [abs(c - coeff_orig) for c in candidates]
    min_idx = np.argmin(diffs)
    return candidates[min_idx]

# Fisher Yates keyed shuffle
def fisher_yates_shuffle(ev, pk1, pk2):
    n = len(ev)
    for w in range(n-1, 0, -1):
        i = math.ceil(pk1 * pk2 * w) % (w + 1)
        ev[w], ev[i] = ev[i], ev[w]
    return ev

# Image to bitstring
def image_to_bits(img):
    flat = img.flatten()
    bits = ''.join(f'{int(p):08b}' for p in flat)
    return bits

# Bits to image, assume size known
def bits_to_image(bits, shape):
    flat = []
    for i in range(0, len(bits), 8):
        p = int(bits[i:i+8], 2)
        flat.append(p)
    arr = np.array(flat, dtype=np.uint8)
    # If color shape provided (H,W,3), reshape accordingly; else grayscale (H,W)
    if len(shape) == 3 and shape[2] == 3:
        h, w, c = shape
        return arr.reshape((h, w, c))
    else:
        h, w = shape[:2]
        return arr.reshape((h, w))

# PSNR
def psnr(img1, img2):
    img1 = img1.astype(float)
    img2 = img2.astype(float)
    mse = np.mean((img1 - img2) ** 2)
    if mse == 0:
        return float('inf')
    return 20 * math.log10(255.0 / math.sqrt(mse))

# Color PSNR
def psnr_color(img1, img2):
    img1 = img1.astype(float)
    img2 = img2.astype(float)
    mse_r = np.mean((img1[:,:,0] - img2[:,:,0]) ** 2)
    mse_g = np.mean((img1[:,:,1] - img2[:,:,1]) ** 2)
    mse_b = np.mean((img1[:,:,2] - img2[:,:,2]) ** 2)
    mse = (mse_r + mse_g + mse_b) / 3
    if mse == 0:
        return float('inf')
    return 20 * math.log10(255.0 / math.sqrt(mse))

# RGB to YCoCg
def rgb_to_ycocg(img):
    img = img.astype(int)
    r = img[:,:,0]
    g = img[:,:,1]
    b = img[:,:,2]
    co = r - b
    t = b + (co // 2)
    cg = g - t
    y = t + (cg // 2)
    return y, co, cg

# YCoCg to RGB
def ycocg_to_rgb(y, co, cg):
    y = y.astype(int)
    co = co.astype(int)
    cg = cg.astype(int)
    t = y - (cg // 2)
    g = cg + t
    b = t - (co // 2)
    r = co + b
    return np.stack((r, g, b), axis=2)

# Objective for grayscale
def objective_grayscale(pk, cover, secret_bits, k):
    pk1, pk2 = pk
    n = 1 << k
    ev = np.arange(n)
    ev = fisher_yates_shuffle(ev.copy(), pk1, pk2)
    M = np.zeros((n, n), dtype=int)
    for i in range(n):
        M[i, ev[i]] = 1
    num_groups = len(secret_bits) // k
    S_groups = [int(secret_bits[i*k:(i+1)*k], 2) for i in range(num_groups)]
    es_groups = [np.argwhere(M[:, s])[0][0] for s in S_groups]
    es_bits = ''.join(f'{e:0{k}b}' for e in es_groups)
    ll, lh, hl, hh = iwt2d(cover)
    high_freq = np.concatenate((lh.flatten(), hl.flatten(), hh.flatten()))
    embedded = high_freq.copy()
    for i in range(num_groups):
        coeff_orig = high_freq[i]
        bits_group = es_bits[i*k:(i+1)*k]
        coeff_new = (coeff_orig // (1<<k)) * (1<<k) + int(bits_group, 2)
        coeff_new = opap(coeff_new, coeff_orig, k)
        embedded[i] = coeff_new
    size = cover.shape[0] // 2
    lh_e = embedded[:size**2].reshape((size, size))
    hl_e = embedded[size**2:2*size**2].reshape((size, size))
    hh_e = embedded[2*size**2:].reshape((size, size))
    stego = idwt2d(ll, lh_e, hl_e, hh_e)
    p = psnr(cover, stego)
    return -p

# Find Ev for grayscale
def find_ev_grayscale(cover, secret, k, SearchAgents_no=30, Max_iter=MAX_ITER):
    secret_bits = image_to_bits(secret)
    lb = [1e-4, 1]
    ub = [1, 10000]
    dim = 2
    def objf(pk):
        return objective_grayscale(pk, cover, secret_bits, k)
    s = HHO(objf, lb, ub, dim, SearchAgents_no, Max_iter)
    pk1, pk2 = s.bestIndividual
    n = 1 << k
    ev = np.arange(n)
    ev = fisher_yates_shuffle(ev.copy(), pk1, pk2)
    return ev

# Embed grayscale
def embed_grayscale(cover, secret, ev, k):
    secret_bits = image_to_bits(secret)
    n = 1 << k
    M = np.zeros((n, n), dtype=int)
    for i in range(n):
        M[i, ev[i]] = 1
    num_groups = len(secret_bits) // k
    S_groups = [int(secret_bits[i*k:(i+1)*k], 2) for i in range(num_groups)]
    es_groups = [np.argwhere(M[:, s])[0][0] for s in S_groups]
    es_bits = ''.join(f'{e:0{k}b}' for e in es_groups)
    ll, lh, hl, hh = iwt2d(cover)
    high_freq = np.concatenate((lh.flatten(), hl.flatten(), hh.flatten()))
    embedded = high_freq.copy()
    for i in range(num_groups):
        coeff_orig = high_freq[i]
        bits_group = es_bits[i*k:(i+1)*k]
        coeff_new = (coeff_orig // (1<<k)) * (1<<k) + int(bits_group, 2)
        coeff_new = opap(coeff_new, coeff_orig, k)
        embedded[i] = coeff_new
    size = cover.shape[0] // 2
    lh_e = embedded[:size**2].reshape(size, size)
    hl_e = embedded[size**2:2*size**2].reshape(size, size)
    hh_e = embedded[2*size**2:].reshape(size, size)
    stego = idwt2d(ll, lh_e, hl_e, hh_e)
    return stego

# Extract grayscale
def extract_grayscale(stego, ev, secret_shape, k):
    n = 1 << k
    M = np.zeros((n, n), dtype=int)
    for i in range(n):
        M[i, ev[i]] = 1
    ll, lh, hl, hh = iwt2d(stego)
    high_freq = np.concatenate((lh.flatten(), hl.flatten(), hh.flatten()))
    num_groups = (secret_shape[0] * secret_shape[1] * 8) // k
    es_bits = ''
    for i in range(num_groups):
        coeff = high_freq[i]
        val = coeff & ((1<<k) - 1)
        bits_group = f'{val:0{k}b}'
        es_bits += bits_group
    es_groups = [int(es_bits[i*k:(i+1)*k], 2) for i in range(num_groups)]
    s_groups = [np.argwhere(M[es, :])[0][0] for es in es_groups]
    s_bits = ''.join(f'{s:0{k}b}' for s in s_groups)
    secret_rec = bits_to_image(s_bits, secret_shape)
    return secret_rec

# For RGB
def objective_rgb(pk, cover_rgb, secret_bits, k):
    pk1, pk2 = pk
    n = 1 << k
    ev = np.arange(n)
    ev = fisher_yates_shuffle(ev.copy(), pk1, pk2)
    M = np.zeros((n, n), dtype=int)
    for i in range(n):
        M[i, ev[i]] = 1
    num_groups = len(secret_bits) // k
    S_groups = [int(secret_bits[i*k:(i+1)*k], 2) for i in range(num_groups)]
    es_groups = [np.argwhere(M[:, s])[0][0] for s in S_groups]
    es_bits = ''.join(f'{e:0{k}b}' for e in es_groups)
    # Split bits interleave
    es_co = ''
    es_cg = ''
    for i, bit in enumerate(es_bits):
        if i % 2 == 0:
            es_co += bit
        else:
            es_cg += bit
    # To groups for each
    num_groups_co = len(es_co) // k
    num_groups_cg = len(es_cg) // k
    # YCoCg
    y, co, cg = rgb_to_ycocg(cover_rgb)
    ll_co, lh_co, hl_co, hh_co = iwt2d(co)
    ll_cg, lh_cg, hl_cg, hh_cg = iwt2d(cg)
    high_co = np.concatenate((lh_co.flatten(), hl_co.flatten(), hh_co.flatten()))
    high_cg = np.concatenate((lh_cg.flatten(), hl_cg.flatten(), hh_cg.flatten()))
    embedded_co = high_co.copy()
    embedded_cg = high_cg.copy()
    # Embed co
    for i in range(num_groups_co):
        coeff_orig = high_co[i]
        bits_group = es_co[i*k:(i+1)*k]
        coeff_new = (coeff_orig // (1<<k)) * (1<<k) + int(bits_group, 2)
        coeff_new = opap(coeff_new, coeff_orig, k)
        embedded_co[i] = coeff_new
    # Embed cg
    for i in range(num_groups_cg):
        coeff_orig = high_cg[i]
        bits_group = es_cg[i*k:(i+1)*k]
        coeff_new = (coeff_orig // (1<<k)) * (1<<k) + int(bits_group, 2)
        coeff_new = opap(coeff_new, coeff_orig, k)
        embedded_cg[i] = coeff_new
    size = co.shape[0] // 2
    lh_co_e = embedded_co[:size**2].reshape(size, size)
    hl_co_e = embedded_co[size**2:2*size**2].reshape(size, size)
    hh_co_e = embedded_co[2*size**2:].reshape(size, size)
    lh_cg_e = embedded_cg[:size**2].reshape(size, size)
    hl_cg_e = embedded_cg[size**2:2*size**2].reshape(size, size)
    hh_cg_e = embedded_cg[2*size**2:].reshape(size, size)
    co_e = idwt2d(ll_co, lh_co_e, hl_co_e, hh_co_e)
    cg_e = idwt2d(ll_cg, lh_cg_e, hl_cg_e, hh_cg_e)
    stego_rgb = ycocg_to_rgb(y, co_e, cg_e)
    p = psnr_color(cover_rgb, stego_rgb)
    return -p

# Find Ev for RGB
def find_ev_rgb(cover_rgb, secret, k, SearchAgents_no=30, Max_iter=MAX_ITER):
    secret_bits = image_to_bits(secret)
    lb = [1e-4, 1]
    ub = [1, 10000]
    dim = 2
    def objf(pk):
        return objective_rgb(pk, cover_rgb, secret_bits, k)
    s = HHO(objf, lb, ub, dim, SearchAgents_no, Max_iter)
    pk1, pk2 = s.bestIndividual
    n = 1 << k
    ev = np.arange(n)
    ev = fisher_yates_shuffle(ev.copy(), pk1, pk2)
    return ev

# Embed RGB
def embed_rgb(cover_rgb, secret, ev, k):
    secret_bits = image_to_bits(secret)
    n = 1 << k
    M = np.zeros((n, n), dtype=int)
    for i in range(n):
        M[i, ev[i]] = 1
    num_groups = len(secret_bits) // k
    S_groups = [int(secret_bits[i*k:(i+1)*k], 2) for i in range(num_groups)]
    es_groups = [np.argwhere(M[:, s])[0][0] for s in S_groups]
    es_bits = ''.join(f'{e:0{k}b}' for e in es_groups)
    es_co = ''
    es_cg = ''
    for i, bit in enumerate(es_bits):
        if i % 2 == 0:
            es_co += bit
        else:
            es_cg += bit
    num_groups_co = len(es_co) // k
    num_groups_cg = len(es_cg) // k
    y, co, cg = rgb_to_ycocg(cover_rgb)
    ll_co, lh_co, hl_co, hh_co = iwt2d(co)
    ll_cg, lh_cg, hl_cg, hh_cg = iwt2d(cg)
    high_co = np.concatenate((lh_co.flatten(), hl_co.flatten(), hh_co.flatten()))
    high_cg = np.concatenate((lh_cg.flatten(), hl_cg.flatten(), hh_cg.flatten()))
    embedded_co = high_co.copy()
    embedded_cg = high_cg.copy()
    for i in range(num_groups_co):
        coeff_orig = high_co[i]
        bits_group = es_co[i*k:(i+1)*k]
        coeff_new = (coeff_orig // (1<<k)) * (1<<k) + int(bits_group, 2)
        coeff_new = opap(coeff_new, coeff_orig, k)
        embedded_co[i] = coeff_new
    for i in range(num_groups_cg):
        coeff_orig = high_cg[i]
        bits_group = es_cg[i*k:(i+1)*k]
        coeff_new = (coeff_orig // (1<<k)) * (1<<k) + int(bits_group, 2)
        coeff_new = opap(coeff_new, coeff_orig, k)
        embedded_cg[i] = coeff_new
    size = co.shape[0] // 2
    lh_co_e = embedded_co[:size**2].reshape(size, size)
    hl_co_e = embedded_co[size**2:2*size**2].reshape(size, size)
    hh_co_e = embedded_co[2*size**2:].reshape(size, size)
    lh_cg_e = embedded_cg[:size**2].reshape(size, size)
    hl_cg_e = embedded_cg[size**2:2*size**2].reshape(size, size)
    hh_cg_e = embedded_cg[2*size**2:].reshape(size, size)
    co_e = idwt2d(ll_co, lh_co_e, hl_co_e, hh_co_e)
    cg_e = idwt2d(ll_cg, lh_cg_e, hl_cg_e, hh_cg_e)
    stego_rgb = ycocg_to_rgb(y, co_e, cg_e)
    return stego_rgb

# Extract RGB
def extract_rgb(stego_rgb, ev, secret_shape, k):
    n = 1 << k
    M = np.zeros((n, n), dtype=int)
    for i in range(n):
        M[i, ev[i]] = 1
    y, co, cg = rgb_to_ycocg(stego_rgb)
    ll_co, lh_co, hl_co, hh_co = iwt2d(co)
    ll_cg, lh_cg, hl_cg, hh_cg = iwt2d(cg)
    high_co = np.concatenate((lh_co.flatten(), hl_co.flatten(), hh_co.flatten()))
    high_cg = np.concatenate((lh_cg.flatten(), hl_cg.flatten(), hh_cg.flatten()))
    # Support color secrets by accounting for channel count
    channels = secret_shape[2] if len(secret_shape) == 3 else 1
    num_bits = secret_shape[0] * secret_shape[1] * channels * 8
    num_groups = num_bits // k
    needed_co = (num_bits + 1) // 2
    needed_cg = num_bits // 2
    es_co = ''
    es_cg = ''
    for i in range(len(high_co)):
        coeff = high_co[i]
        val = coeff & ((1<<k) - 1)
        bits_group = f'{val:0{k}b}'
        es_co += bits_group
        if len(es_co) >= needed_co:
            break
    for i in range(len(high_cg)):
        coeff = high_cg[i]
        val = coeff & ((1<<k) - 1)
        bits_group = f'{val:0{k}b}'
        es_cg += bits_group
        if len(es_cg) >= needed_cg:
            break
    es_co = es_co[:needed_co]
    es_cg = es_cg[:needed_cg]
    es_bits = ''
    for i in range(len(es_co)):
        es_bits += es_co[i]
        if i < len(es_cg):
            es_bits += es_cg[i]
    es_groups = [int(es_bits[i*k:(i+1)*k], 2) for i in range(num_groups)]
    s_groups = [np.argwhere(M[es, :])[0][0] for es in es_groups]
    s_bits = ''.join(f'{s:0{k}b}' for s in s_groups)
    secret_rec = bits_to_image(s_bits, secret_shape)
    return secret_rec

# # Example usage
# cover = np.random.randint(0,256,(512,512))  # gray
# secret = np.random.randint(0,256,(128,128))
# k = 4
# ev = find_ev_grayscale(cover, secret, k)
# stego = embed_grayscale(cover, secret, ev, k)
# extracted = extract_grayscale(stego, ev, (128,128), k)
# print(np.array_equal(secret, extracted))
#
# # For RGB
# cover_rgb = np.random.randint(0,256,(512,512,3))
# ev_rgb = find_ev_rgb(cover_rgb, secret, k)
# stego_rgb = embed_rgb(cover_rgb, secret, ev_rgb, k)
# extracted_rgb = extract_rgb(stego_rgb, ev_rgb, (128,128), k)
# print(np.array_equal(secret, extracted_rgb))

# choose resample filter compatibly across PIL versions
try:
    resample_filter = Image.Resampling.LANCZOS
except AttributeError:
    resample_filter = Image.LANCZOS

# use skimage for built-in test images
try:
    from skimage import data, transform, img_as_ubyte
except ImportError:
    print("scikit-image is required for the default cover image. Install it with:\n    pip install scikit-image")
    sys.exit(1)

def get_skimage_cover(kind="astronaut", size=(512, 512)):
    if kind == "astronaut":
        img = data.astronaut()  # RGB, usually 512x512
    elif kind == "coffee":
        img = data.coffee()
    else:
        img = data.astronaut()
    img_resized = transform.resize(img, size, anti_aliasing=True)
    return img_as_ubyte(img_resized)

def ensure_uint8(arr):
    arr = np.asarray(arr)
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    return arr

def _ensure_parent_dir(path: str):
    d = os.path.dirname(path)
    if d:
        os.makedirs(d, exist_ok=True)

def save_image_array(arr, path):
    arr = ensure_uint8(arr)
    _ensure_parent_dir(path)
    Image.fromarray(arr).save(path)
    print(f"✓ Saved: {path}")

def save_metadata(metadata, path):
    _ensure_parent_dir(path)
    with open(path, 'w') as f:
        json.dump(metadata, f, indent=2)
    print(f"✓ Saved metadata: {path}")

def load_metadata(path):
    with open(path, 'r') as f:
        return json.load(f)

def load_cover_image(cover_path, mode, size):
    """Load cover image or use default."""
    if cover_path:
        img = Image.open(cover_path)
        img = img.convert("RGB") if mode == "rgb" else img.convert("L")
        img = img.resize(size, resample_filter)
        arr = np.array(img)
        print(f"✓ Loaded cover: {cover_path} -> {size}")
    else:
        cover = get_skimage_cover("astronaut", size)
        if mode == "grayscale":
            cover = np.array(Image.fromarray(cover).convert("L"))
        print(f"✓ Using default astronaut cover ({size})")
        arr = cover
    return ensure_uint8(arr)

def prepare_secret_image(secret_path, size, cover_array, mode):
    """Load secret image or extract random crop from cover. Honors mode for color vs grayscale."""
    if secret_path:
        img = Image.open(secret_path)
        if mode == "rgb":
            img = img.convert("RGB")
        else:
            img = img.convert("L")
        img = img.resize(size, resample_filter)
        secret = np.array(img)
        print(f"✓ Loaded secret: {secret_path} -> {size} ({'RGB' if mode=='rgb' else 'grayscale'})")
    else:
        h, w = cover_array.shape[:2]
        if h < size[0] or w < size[1]:
            raise ValueError(f"Cover {cover_array.shape} too small for secret crop {size}")
        top = random.randint(0, h - size[0])
        left = random.randint(0, w - size[1])
        if mode == "rgb" and cover_array.ndim == 3:
            secret = cover_array[top:top + size[0], left:left + size[1], :]
        else:
            source = cover_array[..., 0] if cover_array.ndim == 3 else cover_array
            secret = source[top:top + size[0], left:left + size[1]]
        print(f"✓ Using random {size} crop from cover at ({top}, {left})")
    return ensure_uint8(secret)

def embed_command(args):
    """Embed secret image into cover."""
    print("\n=== Embedding ===")
    cover_size = (args.cover_size, args.cover_size)
    secret_size = (args.secret_size, args.secret_size)
    k = args.k
    
    cover = load_cover_image(args.cover, args.mode, cover_size)
    secret = prepare_secret_image(args.secret, secret_size, cover, args.mode)
    
    print(f"  Mode: {args.mode} | k={k} | SearchAgents={args.search_agents} | MaxIter={args.max_iter}")
    
    if args.mode == "rgb":
        if cover.ndim != 3 or cover.shape[2] != 3:
            raise ValueError("RGB mode requires 3-channel cover image")
        print("  Running HHO optimization for RGB...")
        # Use the secret as-is; if it is color, bits across channels are embedded.
        ev = find_ev_rgb(cover, secret, k, args.search_agents, args.max_iter)
        stego = embed_rgb(cover, secret, ev, k)
        extracted = None
        if not args.skip_verify:
            extracted = extract_rgb(stego, ev, secret.shape, k)
    else:
        cover_gray = cover if cover.ndim == 2 else np.array(Image.fromarray(cover).convert("L"))
        print("  Running HHO optimization for grayscale...")
        ev = find_ev_grayscale(cover_gray, secret, k, args.search_agents, args.max_iter)
        stego = embed_grayscale(cover_gray, secret, ev, k)
        extracted = None
        if not args.skip_verify:
            extracted = extract_grayscale(stego, ev, secret.shape, k)
    
    save_image_array(cover, args.cover_out)
    save_image_array(secret, args.secret_out)
    save_image_array(stego, args.stego_out)
    if extracted is not None:
        save_image_array(extracted, args.extracted_out)
        match = np.array_equal(secret, extracted)
        print(f"  Verification: extracted == original? {match}")
    
    metadata = {
        "mode": args.mode,
        "k": k,
        # Store the true secret shape (grayscale or color)
        "secret_shape": list(secret.shape),
        "cover_shape": list(cover.shape),
        "ev": ev.tolist(),
        "search_agents": args.search_agents,
        "max_iter": args.max_iter,
    }
    save_metadata(metadata, args.metadata_out)
    print(f"✓ Embedding complete: {args.stego_out}")

def extract_command(args):
    """Extract secret from stego image."""
    print("\n=== Extracting ===")
    
    metadata = load_metadata(args.metadata)
    mode = metadata["mode"]
    k = metadata["k"]
    # Prefer color secret shape if available; otherwise fall back to stored grayscale mapping shape
    color_shape = metadata.get("color_secret_shape")
    secret_shape = tuple(color_shape) if color_shape else tuple(metadata["secret_shape"])
    ev = np.array(metadata["ev"], dtype=int)
    
    print(f"  Metadata: mode={mode}, k={k}, secret_shape={secret_shape}")
    
    stego_img = Image.open(args.stego)
    if mode == "rgb":
        stego_arr = ensure_uint8(np.array(stego_img.convert("RGB")))
        extracted = extract_rgb(stego_arr, ev, secret_shape, k)
    else:
        stego_arr = ensure_uint8(np.array(stego_img.convert("L")))
        extracted = extract_grayscale(stego_arr, ev, secret_shape, k)
    
    save_image_array(extracted, args.secret_out)
    print(f"✓ Extraction complete: {args.secret_out}")

def build_parser():
    """Build argparse parser with embed/extract subcommands."""
    parser = argparse.ArgumentParser(
        prog="impl.py",
        description="Steganography CLI: embed and extract secret images using wavelet-based methods"
    )
    subparsers = parser.add_subparsers(dest="command", help="Available commands")
    
    # Embed command
    embed_p = subparsers.add_parser("embed", help="Embed secret into cover image")
    embed_p.add_argument("--cover", default=None, help="Path to cover image (default: astronaut)")
    embed_p.add_argument("--secret", default=None, help="Path to secret image (default: random crop)")
    embed_p.add_argument("--mode", choices=["rgb", "grayscale"], default="rgb", help="Embedding mode")
    embed_p.add_argument("--cover-size", type=int, default=512, help="Cover image size (square)")
    embed_p.add_argument("--secret-size", type=int, default=128, help="Secret image size (square)")
    embed_p.add_argument("--k", type=int, default=4, help="Embedding parameter (bits per coefficient)")
    embed_p.add_argument("--search-agents", type=int, default=30, help="HHO search agents")
    embed_p.add_argument("--max-iter", type=int, default=MAX_ITER, help="HHO max iterations")
    embed_p.add_argument("--cover-out", default="artifacts/images/cover.png", help="Output cover image path")
    embed_p.add_argument("--secret-out", default="artifacts/images/secret.png", help="Output secret image path")
    embed_p.add_argument("--stego-out", default="artifacts/images/stego.png", help="Output stego image path")
    embed_p.add_argument("--extracted-out", default="artifacts/images/extracted.png", help="Output extracted image path")
    embed_p.add_argument("--metadata-out", default="artifacts/metadata/stego_meta.json", help="Output metadata file")
    embed_p.add_argument("--skip-verify", action="store_true", help="Skip verification step")
    embed_p.set_defaults(func=embed_command)
    
    # Extract command
    extract_p = subparsers.add_parser("extract", help="Extract secret from stego image")
    extract_p.add_argument("--stego", required=True, help="Path to stego image")
    extract_p.add_argument("--metadata", default="artifacts/metadata/stego_meta.json", help="Path to metadata file")
    extract_p.add_argument("--secret-out", default="artifacts/images/extracted.png", help="Output secret image path")
    extract_p.set_defaults(func=extract_command)
    
    return parser

def demo():
    """Run demo (backward compatibility): embed with defaults and extract."""
    print("\n=== Demo Mode ===")
    cover = get_skimage_cover("astronaut", (512, 512))
    h, w, _ = cover.shape
    top = random.randint(0, h - 128)
    left = random.randint(0, w - 128)
    secret = cover[top:top + 128, left:left + 128, 0]
    
    cover = ensure_uint8(cover)
    secret = ensure_uint8(secret)
    
    save_image_array(cover, "cover.png")
    Image.fromarray(secret).save("secret.png")
    print("Saved: secret.png")
    
    k = 4
    try:
        ev = find_ev_rgb(cover, secret, k)
        stego = embed_rgb(cover, secret, ev, k)
        extracted = extract_rgb(stego, ev, secret.shape, k)
        save_image_array(stego, "stego.png")
        save_image_array(extracted, "extracted.png")
        print("Used RGB embedding functions.")
        print("Embedding successful?", np.array_equal(secret, extracted))
    except NameError:
        print("RGB embedding functions not found. Falling back to grayscale functions.")
        cover_gray = np.array(Image.fromarray(cover).convert("L"))
        ev = find_ev_grayscale(cover_gray, secret, k)
        stego_gray = embed_grayscale(cover_gray, secret, ev, k)
        extracted = extract_grayscale(stego_gray, ev, secret.shape, k)
        stego_gray = ensure_uint8(stego_gray)
        save_image_array(stego_gray, "stego.png")
        save_image_array(extracted, "extracted.png")
        print("Saved: stego.png (grayscale) and extracted.png")
        print("Embedding successful?", np.array_equal(secret, extracted))

def main():
    """Main CLI entry point."""
    parser = build_parser()
    args = parser.parse_args()
    
    if not args.command:
        demo()
    else:
        args.func(args)

if __name__ == "__main__":
    main()
