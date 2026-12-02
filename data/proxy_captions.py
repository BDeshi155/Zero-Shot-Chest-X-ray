"""v6: report captions for a PROXY run = the main clean captions with every sentence that names a proxy-hidden
class removed (same treatment as the real unseen five). The manifest records the fold; train.py refuses a proxy
run with report loss unless the caption manifest says `proxy_fold == cfg.proxy.fold`, and re-checks every
sentence with the same regex.

  python -m data.proxy_captions --main <zsxr_captions_clean/study_sentences.parquet> --fold P1 --out <dir>
"""
import argparse
import json
import os

import pandas as pd

from common.constants import PROXY_FOLDS, proxy_hidden_regex
from common.protocol import sha256_file


def build(main_parquet, fold, out_dir):
    rx = proxy_hidden_regex(fold)
    df = pd.read_parquet(main_parquet)
    dropped, rows = {}, []
    n_in = n_keep = 0
    for r in df.itertuples(index=False):
        keep = []
        for s in str(r.sentences).split("\n"):
            s = s.strip()
            if not s:
                continue
            n_in += 1
            if rx.search(s):
                dropped[s] = dropped.get(s, 0) + 1
                continue
            keep.append(s)
        if keep:
            n_keep += len(keep)
            rows.append({"study_id": r.study_id, "subject_id": r.subject_id, "n_sent": len(keep),
                         "sentences": "\n".join(keep)})
    out = pd.DataFrame(rows)
    os.makedirs(out_dir, exist_ok=True)
    p = os.path.join(out_dir, "study_sentences.parquet")
    out.to_parquet(p, index=False)
    left = [s for b in out["sentences"] for s in b.split("\n") if rx.search(s)]
    assert not left, f"proxy-hidden words left: {left[:3]}"
    main_man_p = os.path.join(os.path.dirname(main_parquet), "manifest.json")
    man = {"proxy_fold": fold, "hidden_classes": list(PROXY_FOLDS[fold]), "regex": rx.pattern,
           "source": main_parquet, "source_sha256": sha256_file(main_parquet),
           "source_manifest": json.load(open(main_man_p)) if os.path.exists(main_man_p) else None,
           "studies_in": len(df), "studies_with_caption": len(out), "sentences_in": n_in, "sentences_kept": n_keep,
           "sentence_occurrences_dropped": int(sum(dropped.values())), "unique_sentences_dropped": len(dropped),
           "sha256": sha256_file(p)}
    json.dump(man, open(os.path.join(out_dir, "manifest.json"), "w"), indent=2)
    pd.DataFrame(sorted(dropped.items(), key=lambda kv: -kv[1]), columns=["sentence", "count"]) \
        .to_csv(os.path.join(out_dir, "dropped_proxy_sentences.csv"), index=False)
    return man


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--main", required=True)
    ap.add_argument("--fold", required=True, choices=sorted(PROXY_FOLDS))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    m = build(a.main, a.fold, a.out)
    print(json.dumps({k: v for k, v in m.items() if k != "source_manifest"}, indent=2))


if __name__ == "__main__":
    main()
