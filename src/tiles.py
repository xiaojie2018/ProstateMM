"""Raw slide adapter and the frozen regional feature map for models B and E."""

import hashlib
import tempfile
from pathlib import Path
import numpy as np
from scipy.special import softmax
from analysis import WEIGHTS, arrays, obj

REVISION = "f9e44c814b77203eaa57a6bdbbd535f21ede1415"
WEIGHT = "d73036b56966966d07975d696bde331762f37297e2f095de8cea0040c3aa0841"


def probability(x, det):
    z = x.astype("float32", copy=True)
    z -= det["mean"]
    z /= det["scale"]
    return 1 - softmax(z @ det["coef"].T + det["intercept"], axis=1)[:, 0]


def pool(x, xy, det):
    assert x.shape == (len(xy), 768) and len(x) > 0 and np.isfinite(x).all()
    assert xy.shape == (len(x), 2) and len(np.unique(xy, axis=0)) == len(x)
    span = np.ptp(xy.astype(float), axis=0)
    z = (xy - xy.min(0)) / np.maximum(1, span)
    z[:, span == 0] = 0.5
    ij = np.clip(np.floor(4 * z).astype(int), 0, 3)
    grid = ij[:, 0] + 4 * ij[:, 1]
    counts = np.bincount(grid, minlength=16)
    mass = np.zeros(16)
    v = np.zeros((16, 2, 768))
    for i in range(0, len(x), 2048):
        a = x[i : i + 2048].astype("float32")
        w = probability(a, det)
        cells = grid[i : i + len(a)]
        for j in np.unique(cells):
            keep = cells == j
            sub = a[keep].astype(float)
            mass[j] += w[keep].sum()
            v[j, 0] += sub.sum(0)
            v[j, 1] += w[keep] @ sub
    v[:, 0] /= np.maximum(1, counts[:, None])
    v[:, 1] /= np.maximum(1e-12, mass[:, None])
    return counts, mass, v.astype("float32")


def blocks(d, out):
    det = arrays(WEIGHTS / "bcr/tissue_probe.npz")
    owner = []
    features = []
    for i, r in enumerate(obj(d / "patients.json")):
        for key in r["slides"]:
            a = arrays(d / "tiles" / (key + ".npz"))
            features.append(pool(a["features"], a["coords"], det))
            owner.append(i)
    c, m, v = map(np.stack, zip(*features))
    print("slides", len(owner), "tiles", c.sum())
    if len(owner) != 441 or c.sum() != 5310252:
        raise ValueError(
            "Slide or tile count differs from the study. Review inclusion and coordinates."
        )
    if (out / "histology_blocks.npz").exists():
        # The archive orders slides by source. Match within patient, never by row number.
        original = arrays(out / "histology_blocks.npz")
        available = set(range(len(owner)))
        for i, who in enumerate(owner):
            possible = [
                j
                for j in np.flatnonzero(original["patient"] == who)
                if j in available
                and np.array_equal(c[i], original["count"][j])
                and np.allclose(v[i], original["dino"][j], atol=2e-6, rtol=1e-6)
            ]
            if not possible:
                raise ValueError("Regional descriptor mismatch")
            j = possible[0]
            np.testing.assert_allclose(m[i], original["mass"][j], rtol=1e-6, atol=2e-6)
            available.remove(j)
        assert not available
        print("Matched all blocks by patient and regional counts")
        return
    with (out / "histology_blocks.npz").open("xb") as f:
        np.savez_compressed(f, patient=owner, count=c, mass=m, dino=v)


def geometry(slide, record):
    mpp = [
        float(record.get("mpp_" + k, slide.properties.get("openslide.mpp-" + k, "nan")))
        for k in "xy"
    ]
    assert np.isfinite(mpp).all() and min(mpp) > 0 and abs(mpp[0] / mpp[1] - 1) <= 0.02
    level = slide.get_best_level_for_downsample(max(1.0, 0.5 / mpp[0]))
    pitch = mpp[0] * slide.level_downsamples[level]
    size = round(128 / pitch)
    assert abs(size * pitch - 128) <= 2
    return level, size


def grid(wsi, level, size, folder):
    import h5py

    wsi.segmentTissue(
        seg_level=wsi.wsi.get_best_level_for_downsample(64),
        sthresh=8,
        mthresh=7,
        close=4,
        use_otsu=True,
        filter_params={"a_t": 100, "a_h": 16, "max_n_holes": 8},
    )
    if not wsi.contours_tissue:
        raise ValueError("No contours")
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        wsi.process_contours(
            tmp,
            patch_level=level,
            patch_size=size,
            step_size=size,
            contour_fn="four_pt",
            use_padding=False,
        )
        (file,) = Path(tmp).glob("*.h5")
        with h5py.File(file) as f:
            return f["coords"][:]


def passes(image):
    import cv2

    pixels = np.asarray(image)
    hsv = cv2.cvtColor(pixels, cv2.COLOR_RGB2HSV)
    gray = cv2.cvtColor(pixels, cv2.COLOR_RGB2GRAY)
    return (
        np.mean((hsv[:, :, 1] > 8) & (hsv[:, :, 2] < 245)) >= 0.5
        and cv2.Laplacian(gray, cv2.CV_64F).var() >= 20
    )


def encoder(device):
    import torch
    from huggingface_hub import hf_hub_download
    from transformers import AutoModel, AutoImageProcessor

    repo = "facebook/dinov2-base"
    source = hf_hub_download(repo, "model.safetensors", revision=REVISION)
    if hashlib.sha256(Path(source).read_bytes()).hexdigest() != WEIGHT:
        raise ValueError("Encoder digest")
    proc = AutoImageProcessor.from_pretrained(repo, revision=REVISION, use_fast=False)
    net = AutoModel.from_pretrained(repo, revision=REVISION, use_safetensors=True).to(device).eval()

    def encode(batch):
        x = proc(images=batch, return_tensors="pt").pixel_values.to(device)
        with torch.inference_mode(), torch.autocast(
            "cuda", dtype=torch.bfloat16, enabled=str(device).startswith("cuda")
        ):
            a = net(pixel_values=x).last_hidden_state[:, 0].float().cpu().numpy()
        assert a.shape == (len(batch), 768) and np.isfinite(a).all()
        return a

    return encode


def extract(d, device):
    from PIL import Image
    import openslide

    spec = obj(d / "slide_index.json")
    folder = d / "tiles"
    folder.mkdir(exist_ok=True)
    encode = encoder(device)
    for key, s in spec.items():
        target = folder / (key + ".npz")
        if target.exists():
            packet = arrays(target)
            assert packet["features"].shape == (len(packet["coords"]), 768)
            continue
        locked = bool(s.get("coords"))
        if locked:
            slide = openslide.OpenSlide(s["svs"])
            coords = np.load(s["coords"], allow_pickle=False)
        else:
            from wsi_core.WholeSlideImage import WholeSlideImage

            wsi = WholeSlideImage(s["svs"])
            slide = wsi.wsi
        try:
            level, size = geometry(slide, s)
            if not locked:
                coords = grid(wsi, level, size, folder)
            batch = []
            values = []
            kept = []
            for point in coords:
                image = (
                    slide.read_region(tuple(map(int, point)), level, (size, size))
                    .convert("RGB")
                    .resize((256, 256), Image.Resampling.BILINEAR)
                )
                if not locked and not passes(image):
                    continue
                kept.append(point)
                batch.append(image)
                if len(batch) == 32:
                    values.append(encode(batch))
                    batch = []
            if batch:
                values.append(encode(batch))
            if not kept:
                raise ValueError("No retained tiles")
            with tempfile.NamedTemporaryFile(dir=folder, delete=False) as f:
                np.savez_compressed(
                    f, features=np.vstack(values), coords=np.asarray(kept, np.int64)
                )
            Path(f.name).rename(target)
        finally:
            slide.close()
        print(key, len(kept), flush=True)
