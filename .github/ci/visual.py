"""Image and table work of the visual comparison job (visual.sh; CI only, throwaway branch).

  visual.py case <case-dir> <out-dir>         the PNGs and case.json of one case of part A
  visual.py thumbs <full.ppm> <name> <dir>    the 256/512/1024 px thumbnails of one photograph
  visual.py thumbstats <tsv> <md> <cpu> <nproc>
  visual.py merge <work-dir> <pkg-dir> <refs.txt> <summary.md>

No metadata is read or written: every image comes from a PPM that `encq refppm` wrote.
"""
import hashlib
import json
import math
import os
import re
import sys

import numpy as np
from PIL import Image, ImageDraw

RES = getattr(Image, "Resampling", Image)
LANCZOS, NEAREST = RES.LANCZOS, RES.NEAREST
WIN, STRIDE, BLOCK = 128, 16, 8
LEGEND = 36
STOPS = [0, 64, 128, 192, 255]
COLS = [(0, 0, 0), (60, 0, 130), (200, 0, 60), (255, 160, 0), (255, 255, 170)]
LUT = np.stack([np.interp(np.arange(256), STOPS, [c[k] for c in COLS]) for k in range(3)], 1).astype(np.uint8)


def read_ppm(path):
    d = open(path, "rb").read()
    m = re.match(rb"P6\s+(\d+)\s+(\d+)\s+(\d+)\s", d)
    w, h, mx = (int(g) for g in m.groups())
    a = np.frombuffer(d, dtype=">u2" if mx > 255 else np.uint8, offset=m.end(), count=w * h * 3)
    return a.reshape(h, w, 3).astype(np.uint16), mx


def read_raw(path, n, bd):
    return np.fromfile(path, dtype=np.uint8 if bd == 8 else "<u2", count=n).astype(np.int32)


def save(arr, path):
    Image.fromarray(arr).save(path, optimize=True)


def native(a, bd):
    """R'G'B' at the depth of the encode: the 16-bit source and the decoder's 16-bit output are
    both rounded to 10 bit with the same scale, so they are exactly comparable."""
    if bd == 10:
        return np.rint(a.astype(np.float64) * 1023.0 / 65535.0).astype(np.int32)
    return a.astype(np.int32)


def checker_composite(plane, bd, w, h):
    chk = np.where(((np.arange(h)[:, None] // 16 + np.arange(w)[None, :] // 16) % 2) == 0, 204.0, 136.0)
    a = plane / float((1 << bd) - 1)
    g = np.clip(np.rint(a * 255.0 + (1.0 - a) * chk), 0, 255).astype(np.uint8)
    return np.stack([g, g, g], -1)


def heat(diff, title, unit):
    """(RGB image with a legend strip, gain, code values at 255): |diff| x G, the 99.9th
    percentile of |diff| mapped to 255 and clipped above."""
    p = float(np.percentile(diff, 99.9))
    if p <= 0:
        p = float(diff.max()) or 1.0
    g = 255.0 / p
    body = LUT[np.clip(np.rint(diff * g), 0, 255).astype(np.uint8)]
    h, w = diff.shape
    img = Image.new("RGB", (w, h + LEGEND), (0, 0, 0))
    img.paste(Image.fromarray(body), (0, 0))
    ramp = LUT[np.linspace(0, 255, w).astype(int)][None].repeat(8, 0)
    img.paste(Image.fromarray(ramp), (0, h + 2))
    d = ImageDraw.Draw(img)
    d.text((4, h + 12), f"|diff| x {g:.3f}, 255 = {p:.3f} code values ({unit}) [p99.9]", fill=(255, 255, 255))
    d.text((4, h + 24), title, fill=(255, 255, 255))
    return np.asarray(img), g, p


def worst_window(d):
    h, w = d.shape
    ii = np.zeros((h + 1, w + 1))
    ii[1:, 1:] = d.cumsum(0).cumsum(1)
    ya = np.arange(0, h - WIN + 1, STRIDE)[:, None]
    xa = np.arange(0, w - WIN + 1, STRIDE)[None, :]
    s = ii[ya + WIN, xa + WIN] - ii[ya, xa + WIN] - ii[ya + WIN, xa] + ii[ya, xa]
    i, j = np.unravel_index(np.argmax(s), s.shape)
    return int(xa[0, j]), int(ya[i, 0]), float(s[i, j])


def worst_block(d):
    h, w = d.shape
    hh, ww = h // BLOCK * BLOCK, w // BLOCK * BLOCK
    m = d[:hh, :ww].reshape(hh // BLOCK, BLOCK, ww // BLOCK, BLOCK).mean(axis=(1, 3))
    i, j = np.unravel_index(np.argmax(m), m.shape)
    return {"x": int(j * BLOCK), "y": int(i * BLOCK), "w": BLOCK, "h": BLOCK, "mean_abs_diff": float(m[i, j])}


def do_case(c, out):
    kv = dict(l.rstrip("\n").split("\t", 1) for l in open(f"{c}/case.tsv"))
    enc = [l.rstrip("\n").split("\t") for l in open(f"{c}/encodes.tsv")]
    name, bd, w, h = kv["name"], int(kv["bd"]), int(kv["w"]), int(kv["h"])
    mono = kv["kind"] == "400"
    unit = f"{bd}-bit"
    os.makedirs(out, exist_ok=True)
    files = {}

    def put(key, arr):
        save(arr, f"{out}/{key}")
        files[key] = f"{name}/{key}"

    # variant -> (metric plane, display RGB, grey alpha plane or None)
    variants = {}

    def add(label, plane=None, rgb=None):
        if mono:
            variants[label] = (plane.astype(np.float64), checker_composite(plane, bd, w, h),
                               (plane >> (bd - 8)).astype(np.uint8))
        else:
            luma = rgb[..., 0] * 0.299 + rgb[..., 1] * 0.587 + rgb[..., 2] * 0.114
            variants[label] = (luma, (rgb >> (bd - 8)).astype(np.uint8), None)

    if mono:
        add("source", plane=read_raw(f"{c}/src.yuv", w * h, bd).reshape(h, w))
        for e in enc:
            add(e[0], plane=read_raw(e[6], w * h, bd).reshape(h, w))
    else:
        add("source", rgb=native(read_ppm(f"{c}/ref.ppm")[0], bd))
        for e in enc:
            add(e[0], rgb=native(read_ppm(e[6])[0], bd))

    # The full photograph, 1600 px wide, with the test crop drawn on it.
    fa, fmx = read_ppm(f"{c}/full.ppm")
    fh, fw = fa.shape[:2]
    tw = min(1600, fw)
    th = max(1, round(fh * tw / fw))
    chans = []
    for k in range(3):
        im = Image.fromarray(fa[:, :, k].astype(np.float32)).resize((tw, th), LANCZOS)
        chans.append(np.clip(np.rint(np.asarray(im) * (255.0 / fmx)), 0, 255).astype(np.uint8))
    full = Image.fromarray(np.stack(chans, -1))
    cx, cy = (fw - w) // 2, (fh - h) // 2
    s = tw / fw
    ImageDraw.Draw(full).rectangle([cx * s, cy * s, (cx + w) * s, (cy + h) * s], outline=(255, 0, 0), width=3)
    put("source_full.png", np.asarray(full))
    del fa, chans, full

    base, worst = enc[0][0], enc[-1][0]
    wx, wy, wsum = worst_window(np.abs(variants[worst][0] - variants[base][0]))
    blk = worst_block(np.abs(variants[worst][0] - variants[base][0]))
    for v, (_, rgb, grey) in variants.items():
        put(f"{v}_crop.png", rgb)
        put(f"{v}_zoom.png", np.asarray(Image.fromarray(rgb[wy:wy + WIN, wx:wx + WIN]).resize((2 * WIN, 2 * WIN), NEAREST)))
        if grey is not None:
            put(f"{v}_plane.png", grey)
            put(f"{v}_plane_zoom.png", np.asarray(Image.fromarray(grey[wy:wy + WIN, wx:wx + WIN]).resize((2 * WIN, 2 * WIN), NEAREST)))
    what = "alpha" if mono else "luma"
    heats = {}

    def put_heat(v, ref):
        img, g, p = heat(np.abs(variants[v][0] - variants[ref][0]), f"{v} vs {ref}, {what}", unit)
        key = f"heat_{v}_vs_{ref}.png"
        put(key, img)
        heats[key] = {"gain": g, "code_values_at_255": p, "unit": unit}

    for e in enc[1:]:
        put_heat(e[0], base)
    for e in enc:
        put_heat(e[0], "source")

    if mono:
        mapping = (f"Alpha plane at its native {bd} bit. Shown as grey = plane >> {bd - 8}; _crop/_zoom are white over a "
                   "16 px checkerboard (204 / 136) with alpha = plane / max. Heat maps and the worst window use |diff| of the "
                   f"plane in {bd}-bit code values.")
    else:
        mapping = ("R'G'B' = dav1d decode, inverse BT.601 full range (encq torgb), as scored. "
                   + ("10-bit: the 16-bit source is rounded to 10 bit (round(v * 1023 / 65535)) and all R'G'B' are shown as "
                      "R'G'B' >> 2 (plain shift, no tone curve). " if bd == 10 else "8-bit: shown as is. ")
                   + f"Heat maps and the worst window use |diff| of Y' = 0.299 R' + 0.587 G' + 0.114 B' in {bd}-bit code values "
                   "(before any shift).")
    case = {
        "name": name, "corpus_name": kv["corpus"], "licence": kv["licence"], "source_page": kv["page"],
        "bit_depth": bd, "layout": {"444": "4:4:4", "420": "4:2:0", "400": "Mono"}[kv["kind"]], "quality": int(kv["quality"]),
        "source_note": ("alpha = the luma (encq luma) of this photograph" if mono else "colour"),
        "crop": {"x": cx, "y": cy, "w": w, "h": h}, "full_size": [fw, fh],
        "encodes": [{"label": e[0], "commit": e[1], "git_ref": e[2], "speed": e[3], "bytes": int(e[4]),
                     "score": float(e[5]), "score_kind": "PSNR dB" if mono else "SSIMULACRA2"} for e in enc],
        "baseline": base, "variant": worst,
        "worst_window": {"x": wx, "y": wy, "w": WIN, "h": WIN, "stride": STRIDE, "sum_abs_diff": wsum,
                         "metric": f"{what} |{worst} - {base}| ({unit} code values)"},
        "worst_block_8x8": blk, "heat": heats, "mapping": mapping, "files": files,
    }
    json.dump(case, open(f"{c}/case.json", "w"), indent=1)


def thumbs(ppm, name, out):
    a, mx = read_ppm(ppm)
    h, w = a.shape[:2]
    long_side = max(w, h)
    planes = [a[:, :, k].astype(np.float32) for k in range(3)]
    for size in (256, 512, 1024):
        if long_side < size:
            print(f"skip {name} {size}: image is {w}x{h}", file=sys.stderr)
            continue
        f = size / long_side
        ev = lambda x: max(2, 2 * round(x / 2))
        tw, th = (size, ev(h * f)) if w >= h else (ev(w * f), size)
        chans = [np.clip(np.rint(np.asarray(Image.fromarray(p).resize((tw, th), LANCZOS)) * (255.0 / mx)), 0, 255).astype(np.uint8)
                 for p in planes]
        Image.fromarray(np.stack(chans, -1)).save(f"{out}/{name}.{size}.png", compress_level=1)
        print(name, size, tw, th)


def rank(v, num, den):
    """Nearest rank: the ceil(n * num / den)-th lowest."""
    v = sorted(v)
    return v[max(1, math.ceil(len(v) * num / den)) - 1]


def thumbstats(tsv, md, cpu, nproc):
    rows = [l.rstrip("\n").split("\t") for l in open(tsv)][1:]
    R = {}
    for p, size, sp, q, w, h, b, ms, sc in rows:
        R.setdefault((int(size), int(q), sp), {})[p] = (int(w) * int(h), int(b), float(ms), float(sc))
    o = [f"# Thumbnail tiers (part B)", "",
         f"CPU: {cpu}; nproc: {nproc}.", "",
         "Photographs: every image of tests/parity/enc-corpus.txt, the FULL image (not the crop) downscaled with Lanczos "
         "(Pillow, per channel in float; 16-bit sources scaled to 8 bit after the filter) to a long side of 256, 512 and "
         "1024 px (even dimensions, no upscaling), encoded as 8-bit 4:2:0 at quality 85 and 70 by main `Speed::Default` "
         "and main with `Speed::Fast`. Threads: 1 (`Limits { max_threads: 1 }` in the CI copy of examples/encq.rs, which "
         "times only the `encode()` call, not the PNG read or the conversion). ms = the minimum of 3 runs, run serially. "
         "Score: SSIMULACRA2 of the dav1d decode vs the thumbnail itself. Medians and percentiles are nearest-rank.", "",
         "| size | quality | speed | n | median ms | total ms | median bytes | bits/px | p5 score | median score |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for (size, q, sp), d in sorted(R.items()):
        v = list(d.values())
        o.append(f"| {size} | {q} | {sp} | {len(v)} | {rank([x[2] for x in v], 1, 2):.1f} | {sum(x[2] for x in v):.0f} | "
                 f"{rank([x[1] for x in v], 1, 2)} | {8 * sum(x[1] for x in v) / sum(x[0] for x in v):.3f} | "
                 f"{rank([x[3] for x in v], 5, 100):.2f} | {rank([x[3] for x in v], 1, 2):.2f} |")
    o += ["", "### Fast / Default (the images present in both)", "",
          "| size | quality | n | time: total | time: median of per-image ratios | bytes: total | bytes: median of per-image ratios | median score delta | p5 score delta |",
          "|---|---|---|---|---|---|---|---|---|"]
    for (size, q, sp), d in sorted(R.items()):
        if sp != "default" or (size, q, "fast") not in R:
            continue
        f = R[(size, q, "fast")]
        ks = sorted(set(d) & set(f))
        if not ks:
            continue
        tr = [f[k][2] / d[k][2] for k in ks]
        br = [f[k][1] / d[k][1] for k in ks]
        ds = [d[k][3] for k in ks]
        fs = [f[k][3] for k in ks]
        o.append(f"| {size} | {q} | {len(ks)} | {sum(f[k][2] for k in ks) / sum(d[k][2] for k in ks):.3f} | {rank(tr, 1, 2):.3f} | "
                 f"{sum(f[k][1] for k in ks) / sum(d[k][1] for k in ks):.3f} | {rank(br, 1, 2):.3f} | "
                 f"{rank(fs, 1, 2) - rank(ds, 1, 2):+.2f} | {rank(fs, 5, 100) - rank(ds, 5, 100):+.2f} |")
    open(md, "w").write("\n".join(o) + "\n")


def merge(work, pkg, refs, summary):
    names = [l.split()[0] for l in open(f"{work}/cases.txt")]
    cases = [json.load(open(f"{work}/{n}/case.json")) for n in names]
    seen = {}  # identical files (the same photograph in two cases) are kept once
    for c in cases:
        for k, rel in list(c["files"].items()):
            h = hashlib.sha256(open(f"{pkg}/{rel}", "rb").read()).hexdigest()
            if h in seen:
                os.unlink(f"{pkg}/{rel}")
                c["files"][k] = seen[h]
            else:
                seen[h] = rel
    builds = {}
    for l in open(refs):
        label, sha, ref, speed = l.rstrip("\n").split("\t")
        builds[label] = {"commit": sha, "git_ref": ref, "speed": speed}
    builds["fast"]["note"] = "the main commit with `speed: Speed::Fast` in EncodeOptions::default() (src/enc/api.rs, one line, by sed)"
    index = {
        "about": "Visual comparison of encoder builds (throwaway branch visual-cmp-5d1a). All builds: examples/encq.rs from main "
                 "patched to 1 thread and an encode timer (output bytes do not depend on threads). Crop 512 central (ENCQ_CROP), "
                 "quality = the default (85), Y'CbCr BT.601 full range, scores as tests/parity/enc-quality.sh.",
        "builds": builds, "cases": cases,
        "part_b": {"files": ["thumbs.tsv", "thumbs.md"]},
    }
    json.dump(index, open(f"{pkg}/index.json", "w"), indent=1)
    open(f"{pkg}/README.txt", "w").write("""visual-compare: encoder visual comparison (throwaway job visual.yml)
index.json     every number: per case the encodes (git ref, commit, speed, bytes, score), crop, worst window/block, heat gains, file list.
<case>/source_full.png   the whole photograph, 1600 px wide, the 512x512 test crop in red (identical files are stored once; see index.json).
<case>/source_crop.png   the 512x512 test region at 1:1; <label>_crop.png the same for each encode.
<case>/<label>_zoom.png  2x nearest-neighbour zoom of the worst 128x128 window (same window for source and every encode).
<case>/heat_<v>_vs_<b>.png  |v - b| luma (alpha for alpha cases) x gain, 255 = the 99.9th percentile; the legend is burned in.
<case>/heat_<v>_vs_source.png  the same against the source (absolute error).
Alpha cases also have <label>_plane.png (the alpha plane as grey); _crop/_zoom are white over a 16 px checkerboard with that alpha.
10-bit images are shown as R'G'B' >> 2 (the 16-bit source is first rounded to 10 bit); see "mapping" in index.json.
thumbs.tsv / thumbs.md   part B: speed, bytes and score of Default vs Fast on 256/512/1024 px thumbnails, 1 thread.
Licences and source pages of every photograph are in index.json (CC0-1.0 or public domain only).
""")
    o = ["## Visual comparison (part A)", "", "| case | encode | speed | commit | bytes | score |", "|---|---|---|---|---|---|"]
    for c in cases:
        for e in c["encodes"]:
            o.append(f"| {c['name']} | {e['label']} | {e['speed']} | {e['commit'][:7]} | {e['bytes']} | {e['score']:.2f} {e['score_kind']} |")
    o += ["", open(f"{pkg}/thumbs.md").read()]
    open(summary, "w").write("\n".join(o))


if __name__ == "__main__":
    a = sys.argv[1:]
    {"case": do_case, "thumbs": thumbs, "thumbstats": thumbstats, "merge": merge}[a[0]](*a[1:])
