#!/usr/bin/env python3
"""Benchmark baidu/Unlimited-SVG served over OpenAI /v1/chat/completions (sequential or concurrent).

Preprocesses each image with Baidu's exact 2048x2048 letterbox pad (color 127,127,127, JPEG q=95),
sends it to the endpoint with prompt "SVG:", validates the extracted <svg> XML, and prints latency
and token throughput (both single-request and multi-image parallel batch).

    python scripts/bench_unlimited_svg.py --base https://xxx.trycloudflare.com/v1 --key sk-... img1.jpg img2.jpg
    python scripts/bench_unlimited_svg.py --base http://127.0.0.1:3020/v1 --key sk-local --concurrency 4 img1.jpg img2.jpg
"""
from __future__ import annotations

import argparse
import base64
import concurrent.futures
import io
import json
import re
import sys
import time
import urllib.request
from pathlib import Path
from xml.etree import ElementTree


def preprocess_jpeg_b64(image_path: Path, size: int = 2048) -> tuple[str, tuple[int, int]]:
    from PIL import Image, ImageOps

    with Image.open(image_path) as im:
        orig = im.size
        im = ImageOps.exif_transpose(im)
        if im.mode in ("RGBA", "LA", "PA") or "transparency" in im.info:
            rgba = im.convert("RGBA")
            white = Image.new("RGB", rgba.size, (255, 255, 255))
            white.paste(rgba, mask=rgba.getchannel("A"))
            rgb = white
        else:
            rgb = im.convert("RGB")
        padded = ImageOps.pad(rgb, (size, size), method=Image.Resampling.BICUBIC, color=(127, 127, 127))
    buf = io.BytesIO()
    padded.save(buf, format="JPEG", quality=95)
    return base64.b64encode(buf.getvalue()).decode("ascii"), orig


def run_one(base: str, key: str, model: str, image_path: Path, *,
            size: int = 2048, max_tokens: int = 16000, temperature: float = 0.0,
            out_dir: Path | None = None) -> dict:
    t_prep = time.time()
    b64, orig = preprocess_jpeg_b64(image_path, size=size)
    prep_s = time.time() - t_prep

    payload = {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                    {"type": "text", "text": "SVG:"},
                ],
            }
        ],
        "temperature": temperature,
        "top_p": 1.0,
        "max_tokens": max_tokens,
    }
    req = urllib.request.Request(
        base.rstrip("/") + "/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"},
        method="POST",
    )
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=300) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    elapsed_s = time.time() - t0

    raw = ((data.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
    usage = data.get("usage") or {}
    ptok = int(usage.get("prompt_tokens") or 0)
    ctok = int(usage.get("completion_tokens") or 0)
    m = re.search(r"<svg\b.*?</svg>", raw, re.DOTALL)
    svg = m.group() if m else None
    xml_ok, parse_err = False, None
    if svg:
        try:
            ElementTree.fromstring(svg)
            xml_ok = True
        except Exception as exc:
            parse_err = str(exc)
    out_path = None
    if svg and out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"{image_path.stem}.svg"
        out_path.write_text(svg, encoding="utf-8")

    return {
        "image": image_path.name,
        "orig_size": list(orig),
        "prep_s": round(prep_s, 3),
        "elapsed_s": round(elapsed_s, 2),
        "prompt_tokens": ptok,
        "completion_tokens": ctok,
        "tok_per_s": round(ctok / elapsed_s, 1) if elapsed_s > 0 else 0.0,
        "svg_chars": len(svg) if svg else 0,
        "xml_ok": xml_ok,
        "parse_err": parse_err,
        "out_svg": str(out_path) if out_path else None,
    }


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description="Benchmark Unlimited-SVG over OpenAI /v1/chat/completions")
    ap.add_argument("--base", required=True, help="Base URL ending in /v1")
    ap.add_argument("--key", default="sk-local", help="Bearer API key")
    ap.add_argument("--model", default="unlimited-svg", help="Served model name")
    ap.add_argument("--image-size", type=int, default=2048)
    ap.add_argument("--max-tokens", type=int, default=16000)
    ap.add_argument("--concurrency", type=int, default=1, help="Number of concurrent image requests")
    ap.add_argument("--out-dir", help="Optional directory to save generated .svg files")
    ap.add_argument("images", nargs="+", help="Image file paths")
    args = ap.parse_args(argv)

    paths = [Path(p) for p in args.images]
    out_dir = Path(args.out_dir) if args.out_dir else None
    t_wall = time.time()
    results = []
    if args.concurrency <= 1:
        for p in paths:
            r = run_one(args.base, args.key, args.model, p, size=args.image_size,
                        max_tokens=args.max_tokens, out_dir=out_dir)
            results.append(r)
            print(json.dumps(r, ensure_ascii=False), flush=True)
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as ex:
            futs = [ex.submit(run_one, args.base, args.key, args.model, p, size=args.image_size,
                              max_tokens=args.max_tokens, out_dir=out_dir) for p in paths]
            for fut in concurrent.futures.as_completed(futs):
                r = fut.result()
                results.append(r)
                print(json.dumps(r, ensure_ascii=False), flush=True)
    wall_s = time.time() - t_wall
    total_ctok = sum(r["completion_tokens"] for r in results)
    ok_n = sum(1 for r in results if r["xml_ok"])
    print(json.dumps({
        "summary": True,
        "count": len(results),
        "xml_ok": ok_n,
        "concurrency": args.concurrency,
        "wall_s": round(wall_s, 2),
        "avg_s_per_image": round(wall_s / len(results), 2),
        "agg_tok_per_s": round(total_ctok / wall_s, 1) if wall_s > 0 else 0.0,
    }), flush=True)
    return 0 if ok_n == len(results) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
