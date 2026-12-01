"""Evaluate text retrieval on REAL RPF photos (local eval gallery) - the baseline for any fine-tuning.

    python -m pipeline.build_eval_gallery      # once: data/eval_gallery/ (git-ignored)
    python -m pipeline.eval_real               # scores data/eval_queries_real.csv

The searchable pool is the real eval items PLUS the production seed gallery as distractors, so a query
like "black backpack" has to beat both stock photos and other real photos. Reported per language slice
(en / hinglish / hi) because CLIP ViT-B/32 is English-only and that gap is what we need to measure.

Not part of the build gate: it needs a local, non-public photo set.
"""

from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict

import numpy as np
from PIL import Image

from khoya.config import load_params, resolve
from khoya.index import GalleryIndex
from khoya.loader import load_encoder, load_index, search_kwargs
from khoya.query import parse_query


def main() -> int:
    params = load_params()
    kw = search_kwargs(params)
    encoder, seed = load_encoder(params), load_index(params)
    ev_dir = resolve(params, "data/eval_gallery")
    queries_csv = resolve(params, "data/eval_queries_real.csv")
    if not (ev_dir / "items.csv").exists() or not queries_csv.exists():
        print("Missing data/eval_gallery or data/eval_queries_real.csv (run pipeline.build_eval_gallery first)")
        return 1
    with open(ev_dir / "items.csv", encoding="utf-8") as f:
        real_items = list(csv.DictReader(f))
    real_emb = encoder.encode_images([Image.open(ev_dir / it["image"]) for it in real_items])
    pool = GalleryIndex(np.vstack([seed.embeddings, real_emb]), seed.items + real_items)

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
        hits = pool.search(text_emb=encoder.encode_text(pq.clip_text), train_no=pq.train_no, station=pq.station,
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
    print(f"\nReal-photo text retrieval  (pool: {len(real_items)} real + {len(seed.items)} seed items, "
          f"model: {params['model']['variant']})")
    print(f"{'slice':10s} {'n':>3s} {'R@1':>6s} {'R@5':>6s} {'R@10':>6s} {'MRR':>6s}")
    for lang, s in report.items():
        print(f"{lang:10s} {s['n']:3d} {s['recall@1']:6.2f} {s['recall@5']:6.2f} {s['recall@10']:6.2f} {s['mrr']:6.2f}")
    print("\nMisses (rank > 5):")
    for text, clip_text, rank in misses[:25]:
        print(f"  rank={rank}  {text!r}  ->  {clip_text!r}")
    out = resolve(params, "artifacts/eval_real.json")
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
