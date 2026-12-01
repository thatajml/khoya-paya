"""Evaluate text retrieval on REAL RPF photos (local eval gallery) - the baseline for any fine-tuning.

    python -m pipeline.build_eval_gallery      # once: data/eval_gallery/ (git-ignored)
    python -m pipeline.eval_real               # scores data/eval_queries_real.csv

The searchable pool is the real eval items PLUS the production seed gallery as distractors, so a query
like "black backpack" has to beat both stock photos and other real photos. Reported per language slice
(en / hinglish / hi) because CLIP ViT-B/32 is English-only and that gap is what we need to measure.

Not part of the build gate: it needs a local, non-public photo set.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict

import numpy as np
from PIL import Image

from khoya.config import ROOT, load_params, resolve
from khoya.index import GalleryIndex
from khoya.loader import load_encoder, search_kwargs
from khoya.query import parse_query


# Query-side prompt ensembling: average the embeddings of several phrasings. {} is the passenger's description.
TEMPLATE_SETS = {
    "plain": ["a photo of {}"],
    # standard templates in the style of the CLIP paper: NOT tuned on this eval set (a fair comparison)
    "generic": ["a photo of {}.", "a close-up photo of {}.", "a bad photo of {}.", "a low resolution photo of {}.",
                "a photo of the small {}."],
    # written after seeing which photos were hard (floor/table/office): its gain here is optimistic
    "ensemble": ["a photo of {}", "a photo of {}, lying on the floor", "a photo of {} on a table in an office",
                 "a phone photo of {}, found and kept at a railway lost property office"],
}


def encode_query(encoder, clip_text: str, templates: list[str]) -> np.ndarray:
    """clip_text is 'a photo of <description>' from the parser; re-wrap the bare description."""
    desc = clip_text.removeprefix("a photo of ").strip()
    if templates == TEMPLATE_SETS["plain"]:
        return encoder.encode_text(clip_text)
    v = np.mean([encoder.encode_text(t.format(desc)) for t in templates], axis=0)
    return v / (np.linalg.norm(v) + 1e-12)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--templates", choices=sorted(TEMPLATE_SETS), default="plain")
    ap.add_argument("--text-params", help="params file whose model encodes the QUERY TEXT (hybrid: image tower from "
                                          "the main params, text tower from this one)")
    ap.add_argument("--label", default="baseline", help="name of this run in the output file")
    args = ap.parse_args()
    templates = TEMPLATE_SETS[args.templates]

    params = load_params()
    kw = search_kwargs(params)
    encoder = load_encoder(params)
    text_encoder = load_encoder(load_params(args.text_params)) if args.text_params else encoder
    seed_dir = resolve(params, params["data"]["gallery_dir"])
    with open(resolve(params, params["data"]["items_csv"]), encoding="utf-8") as f:
        seed_items = [r for r in csv.DictReader(f) if r.get("source") != "rpf"]  # distractors: the seed gallery
    seed_emb = encoder.encode_images([Image.open(seed_dir / it["image"]) for it in seed_items])
    ev_dir = ROOT / "data/eval_gallery"   # repo-anchored, so experiment params can live elsewhere
    queries_csv = ROOT / "data/eval_queries_real.csv"
    if not (ev_dir / "items.csv").exists() or not queries_csv.exists():
        print("Missing data/eval_gallery or data/eval_queries_real.csv (run pipeline.build_eval_gallery first)")
        return 1
    with open(ev_dir / "items.csv", encoding="utf-8") as f:
        real_items = list(csv.DictReader(f))
    real_emb = encoder.encode_images([Image.open(ev_dir / it["image"]) for it in real_items])
    pool = GalleryIndex(np.vstack([seed_emb, real_emb]), seed_items + real_items)

    with open(queries_csv, encoding="utf-8") as f:
        queries = list(csv.DictReader(f))
    ranks: dict[str, list[int | None]] = defaultdict(list)
    misses = []
    for q in queries:
        pq = parse_query(q["query"], pool.stations)
        if not pq.clip_text:
            ranks[q["lang"]].append(None)
            misses.append((q["query"], "parser returned nothing", None))
            continue
        hits = pool.search(text_emb=encode_query(text_encoder, pq.clip_text, templates), train_no=pq.train_no, station=pq.station,
                           top_k=len(pool.items), **kw)
        ids = [h.item["item_id"] for h in hits]
        rank = ids.index(q["expected_item_id"]) + 1 if q["expected_item_id"] in ids else None
        ranks[q["lang"]].append(rank)
        if rank is None or rank > 5:
            misses.append((q["query"], pq.clip_text, rank))

    def stats(rs):
        n = len(rs)
        return {"n": n, "recall@1": sum(r == 1 for r in rs) / n, "recall@5": sum(r is not None and r <= 5 for r in rs) / n,
                "recall@10": sum(r is not None and r <= 10 for r in rs) / n,
                "mrr": sum(1 / r for r in rs if r) / n}

    report = {lang: stats(rs) for lang, rs in ranks.items()}
    report["all"] = stats([r for rs in ranks.values() for r in rs])
    print(f"\nReal-photo text retrieval  (pool: {len(real_items)} real + {len(seed_items)} seed items, "
          f"model: {params['model']['hf_repo']} {params['model']['variant']}, templates: {args.templates})")
    print(f"{'slice':10s} {'n':>3s} {'R@1':>6s} {'R@5':>6s} {'R@10':>6s} {'MRR':>6s}")
    for lang, s in report.items():
        print(f"{lang:10s} {s['n']:3d} {s['recall@1']:6.2f} {s['recall@5']:6.2f} {s['recall@10']:6.2f} {s['mrr']:6.2f}")
    print("\nMisses (rank > 5):")
    for text, clip_text, rank in misses[:25]:
        print(f"  rank={rank}  {text!r}  ->  {clip_text!r}")
    out = ROOT / "artifacts/eval_real.json"
    prior = json.loads(out.read_text()) if out.exists() and out.read_text().lstrip().startswith("{") else {}
    prior = prior if "runs" in prior else {"runs": {}}
    prior["runs"][args.label] = {"model": params["model"]["hf_repo"], "variant": params["model"]["variant"],
                                 "templates": args.templates, "report": report}
    out.write_text(json.dumps(prior, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
