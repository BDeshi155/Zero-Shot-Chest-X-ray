"""V2 test prompts for the 5 unseen classes from reports of OTHER hospitals (never MIMIC).

Zero-shot status: the unseen-class sentences come from a different institution's reports
(e.g. IU X-ray / Open-i, CheXpert Plus).  No MIMIC report, image or label of an unseen class is
used.  The prompts are only ever scored at inference (predict_v2.py); training never sees them.

Every rule below is fixed BEFORE the one-time test evaluation and recorded in the manifest
(rules_sha256).  Nothing here may be tuned on MIMIC test or val results.

  python -m data.external_prompts selftest
  python -m data.external_prompts extract --reports /kaggle/input/.../indiana_reports.csv --out DIR
  python -m data.external_prompts preview --out DIR          # selection + audit sample, NOT frozen
  python -m data.external_prompts freeze  --out DIR          # -> DIR/v2_prompts.json + v2_manifest.json

Pre-declared selection rule (V2), revision 1.2 (2026-10-13; rev 1.0 froze 8c037638 and rev 1.1 froze 24d16581,
neither ever evaluated; both revisions come only from manual audits of the IU sentences):
  * sections: findings + impression only (indication / history are not image descriptions)
  * a sentence is a POSITIVE for class c if it matches c's lexicon, matches no other unseen class,
    has no negation / normal cue in its clause, no uncertainty cue (incl. "or"), no confound / temporal /
    non-visual cue, no device word, no non-chest body part, no anonymisation token, and 2..30 words;
    a Hilum sentence must not use the hilum only as the LOCATION of another finding; a Scoliosis
    "curvature" sentence that is about kyphosis / lordosis (and never says scoliosis) is excluded
  * per class: unique sentences ranked by the number of distinct reports containing them
    (ties: shorter, then alphabetical), top N_MAX; one row per report (image-level duplicates removed)
  * fewer than MIN_POS unique positives -> that class falls back to V0 (name templates) and the
    manifest says so
  * negative side: the 6 V0 negative templates ("X is absent." ...) for every class, so V2 changes
    only the positive description
  * all positives of a class are weighted equally (not by frequency)
"""
import argparse
import datetime as _dt
import hashlib
import inspect
import json
import os
import re
import sys

import pandas as pd

N_MAX = 40
MIN_POS = 3
MIN_WORDS, MAX_WORDS = 2, 30
UNSEEN = ["Hilum", "Scoliosis", "Cardiomyopathy", "Bulla", "Osteopenia"]

# ---------------------------------------------------------------- lexicon (lower-case regex)
LEXICON = {
    "Hilum": r"\bhil(?:um|a|ar|us|i)\b",                       # \b excludes "perihilar"
    "Scoliosis": r"scolio\w*|\b(?:dextro|levo)\w*curvature\b|\bcurvature (?:of|in) the (?:\w+ )?spine\b"
                 r"|\bspinal curvature\b|\b(?:thoracic|lumbar|thoracolumbar) curvature\b",
    "Cardiomyopathy": r"cardiomyopath\w*",
    "Bulla": r"\bbull(?:a|ae|as|ous)\b|\bblebs?\b",
    "Osteopenia": r"osteopen\w*|osteoporo\w*|demineraliz\w*"
                  r"|\b(?:decreased|diminished|reduced|low)\s+(?:bone\s+)?(?:density|mineralization)\b"
                  r"|\bbone (?:density|mineralization) (?:is |are )?(?:decreased|diminished|reduced|low)\b",
}
# negation before the term anywhere in the clause (conservative: a lost positive is harmless,
# a negated sentence used as a positive is not)
NEG_PRE = r"\b(?:no|not|without|negative|free of|absence|absent|resolved|resolution|clear of|rule out|ruled out" \
          r"|exclude[ds]?|nor|neither|never|normal|unremarkable)\b"
# negation / "normal" after the term, up to the next comma or clause end
NEG_POST = r"\b(?:not|no longer|absent|resolved|normal|unremarkable|within normal limits|wnl|symmetric" \
           r"|unchanged in size and normal)\b"
UNCERTAIN = r"\b(?:possible|possibly|probable|probably|may|might|could|questionable|question|suspect\w*|suspicious" \
            r"|suggest\w*|cannot|can't|likely|versus|vs|concern\w*|consider\w*|equivocal|indeterminate|differential|or)\b|\?"
# non-visual, temporal / comparison, acquisition confounds (the CXR-LT Scoliosis noise source)
DROP = r"\b(?:rotat\w*|limit\w*|evaluat\w*|portable|position\w*|technique|projection|ap|views?|supine|compar\w*" \
       r"|prior|previous\w*|interval\w*|since|again|redemonstrat\w*|stable|unchanged|persist\w*|history|known|clinical\w*|clinically|patient" \
       r"|recommend\w*|follow-?up|ct|mri|correlat\w*|report\w*|study|exam\w*)\b"
ANON = r"x{3,}"                                             # IU anonymisation token "XXXX"
# rule revision 1.1 (2026-10-13), from the IU audit sample only (no MIMIC data seen):
TEMPORAL = r"\b(?:decreasing|increasing|worsening|improving|improved|as before|continued|continues|continuing" \
           r"|(?:without|no) (?:significant |interval )?change)\b"
DEVICE = r"\b(?:clips?|surgical|sutures?|stents?|catheters?|tub(?:e|es|ing)|wires?|pacemaker|shunt|hardware|prosthe\w*)\b"
NON_CHEST = r"\b(?:knee|hip|ankle|wrist|hand|foot|elbow|pelvis|skull|femur|tibia)\b"
# hilum used only as a LOCATION of another finding ("nodule near the hilum", "hilar region")
HILUM_LOCATION = r"\b(?:near|adjacent to|around|toward|towards|abutting|projecting over)\s+(?:the\s+)?(?:\w+\s+){0,2}" \
                 r"hil(?:um|a|ar|us)\b|\bhil(?:um|a|ar)(?:\s+and\s+perihilar)?\s+(?:regions?|areas?|zones?)\b"
# rule revision 1.2: a "curvature of the spine" sentence that is about kyphosis/lordosis is not scoliosis
SCOLIOSIS_EXPLICIT = r"scolio\w*|\b(?:dextro|levo)\w*curvature\b"
OTHER_CURVATURE = r"kyphot\w*|kyphos\w*|lordot\w*|lordos\w*"
DROP_REASONS = ("confound", "temporal", "device", "non_chest", "location", "other_curvature")
CLAUSE_SPLIT = r";|\bbut\b|\bhowever\b|\balthough\b|\bexcept\b|\bwhereas\b"

FINDINGS_COLS = ["findings", "section_findings", "FINDINGS"]
IMPRESSION_COLS = ["impression", "section_impression", "IMPRESSION"]
ID_COLS = ["uid", "study_id", "path_to_image", "id", "ImageID", "report_id"]


def _rules_sha():
    src = json.dumps({"N_MAX": N_MAX, "MIN_POS": MIN_POS, "words": [MIN_WORDS, MAX_WORDS], "LEXICON": LEXICON,
                      "NEG_PRE": NEG_PRE, "NEG_POST": NEG_POST, "UNCERTAIN": UNCERTAIN, "DROP": DROP,
                      "ANON": ANON, "CLAUSE_SPLIT": CLAUSE_SPLIT,
                      "TEMPORAL": TEMPORAL, "DEVICE": DEVICE, "NON_CHEST": NON_CHEST, "HILUM_LOCATION": HILUM_LOCATION,
                      "SCOLIOSIS_EXPLICIT": SCOLIOSIS_EXPLICIT, "OTHER_CURVATURE": OTHER_CURVATURE,
                      "split": inspect.getsource(split_sentences), "classify": inspect.getsource(classify),
                      "select": inspect.getsource(select)},
                     sort_keys=True)
    return hashlib.sha256(src.encode()).hexdigest()


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


# ---------------------------------------------------------------- text handling
def split_sentences(text):
    if not isinstance(text, str) or not text.strip():
        return []
    t = re.sub(r"\s+", " ", text.replace("\n", " ")).strip()
    t = re.sub(r"(?:^|\s)\d{1,2}[.)]\s+(?=[A-Za-z])", " \x00 ", t)       # "1. Mild ..." -> new sentence
    out = []
    for chunk in t.split("\x00"):
        for p in re.split(r"(?<=[.!?])\s+(?=[A-Za-z(])", chunk.strip()):
            p = re.sub(r"^[\s.\-–•*:]+", "", p).strip()
            p = re.sub(r"\s+([.,;:])", r"\1", p)
            if p:
                out.append(p)
    return out


def normalise(s):
    s = re.sub(r"\s+", " ", s).strip().rstrip(".").strip()
    return (s[0].upper() + s[1:] + ".") if s else s


def classify(sentence):
    """-> (classes matched, polarity 'pos'|'neg'|'unc'|None, drop reason or None)."""
    s = sentence.lower()
    hits = {c: [m.span() for m in re.finditer(p, s)] for c, p in LEXICON.items()}
    classes = [c for c, v in hits.items() if v]
    if not classes:
        return [], None, None
    n_words = len(re.findall(r"[a-z0-9]+", s))
    if re.search(ANON, s):
        return classes, None, "anonymised"
    if not (MIN_WORDS <= n_words <= MAX_WORDS):
        return classes, None, "length"
    if len(classes) > 1:
        return classes, None, "multi_class"
    # clause containing the (first) match
    a, b = hits[classes[0]][0]
    bounds = [0] + [m.end() for m in re.finditer(CLAUSE_SPLIT, s) if m.end() <= a]
    start = max(bounds)
    ends = [m.start() for m in re.finditer(CLAUSE_SPLIT, s) if m.start() >= b]
    end = min(ends) if ends else len(s)
    pre, post = s[start:a], s[b:end].split(",")[0]
    if re.search(NEG_PRE, pre) or re.search(NEG_POST, post):
        return classes, "neg", None
    if re.search(DROP, s.replace("within normal limits", "")):
        return classes, None, "confound"
    if re.search(TEMPORAL, s):
        return classes, None, "temporal"
    if re.search(DEVICE, s):
        return classes, None, "device"
    if re.search(NON_CHEST, s):
        return classes, None, "non_chest"
    if classes == ["Hilum"] and re.search(HILUM_LOCATION, s):
        return classes, None, "location"
    if classes == ["Scoliosis"] and not re.search(SCOLIOSIS_EXPLICIT, s) and re.search(OTHER_CURVATURE, s):
        return classes, None, "other_curvature"
    if re.search(UNCERTAIN, s):
        return classes, "unc", "uncertain"
    return classes, "pos", None


# ---------------------------------------------------------------- extract
def _pick(cols, cands):
    low = {c.lower(): c for c in cols}
    for c in cands:
        if c.lower() in low:
            return low[c.lower()]
    return None


def guard_not_mimic(path, df):
    p = path.lower()
    assert "mimic" not in p, f"V2 must not use MIMIC reports: {path}"
    for col in ("subject_id", "study_id"):
        if col in df.columns:
            v = pd.to_numeric(df[col], errors="coerce").dropna()
            frac = ((v >= 1e7) & (v < 2e7)).mean() if col == "subject_id" else ((v >= 5e7) & (v < 6e7)).mean()
            assert not (len(v) and frac > 0.5), f"{path}: {col} looks like MIMIC ids -> refusing (V2 = other hospitals)"


def extract(report_paths, out_dir, log=print):
    os.makedirs(out_dir, exist_ok=True)
    rows, sources = [], []
    for path in report_paths:
        if path.endswith(".parquet"):                   # e.g. HF open-i: skip the image columns
            import pyarrow.parquet as pq
            cols = pq.read_schema(path).names
            keep = [c for c in cols if c in FINDINGS_COLS + IMPRESSION_COLS + ID_COLS + ["subject_id", "study_id"]]
            df = pd.read_parquet(path, columns=keep)
        else:
            df = pd.read_csv(path, low_memory=False)
        guard_not_mimic(path, df)
        fcol, icol = _pick(df.columns, FINDINGS_COLS), _pick(df.columns, IMPRESSION_COLS)
        idcol = _pick(df.columns, ID_COLS)
        assert fcol or icol, f"{path}: no findings/impression column in {list(df.columns)[:20]}"
        n_rows = len(df)
        # one row per IMAGE in some datasets (CheXpert Plus) -> one row per report
        key = df[idcol].astype(str).str.replace(r"/view\d+.*$", "", regex=True) if idcol else pd.Series(range(n_rows))
        df = df.assign(rkey=key.values).drop_duplicates(["rkey"] + [c for c in (fcol, icol) if c])
        src = os.path.basename(path)
        sources.append({"path": path, "sha256": sha256_file(path), "n_rows": int(n_rows), "n_reports": int(len(df)),
                        "findings_col": fcol, "impression_col": icol, "id_col": idcol})
        log(f"  {src}: {n_rows:,} rows -> {len(df):,} reports | findings={fcol} impression={icol} id={idcol}")
        for ri, r in enumerate(df.itertuples(index=False)):
            rd = r._asdict()
            rid = f"{src}:{rd['rkey']}"
            for sec, col in (("findings", fcol), ("impression", icol)):
                if not col:
                    continue
                for sent in split_sentences(rd.get(col)):
                    cls, pol, why = classify(sent)
                    if cls:
                        rows.append({"source": src, "report_id": rid, "section": sec, "sentence": normalise(sent),
                                     "classes": "|".join(cls), "polarity": pol, "drop": why})
    cand = pd.DataFrame(rows, columns=["source", "report_id", "section", "sentence", "classes", "polarity", "drop"])
    cand.to_csv(os.path.join(out_dir, "v2_candidates.csv"), index=False)
    json.dump(sources, open(os.path.join(out_dir, "v2_sources.json"), "w"), indent=1)
    log(f"  candidate sentences (any unseen term): {len(cand):,} -> {out_dir}/v2_candidates.csv")
    return cand, sources


# ---------------------------------------------------------------- select + freeze
def select(cand):
    """Deterministic pre-declared selection. Returns prompts dict and per-class funnel."""
    prompts, funnel = {}, {}
    for c in UNSEEN:
        sub = cand[cand["classes"] == c]
        funnel[c] = {"mentions": int(len(cand[cand["classes"].str.contains(c, regex=False)])),
                     "multi_class": int((cand["classes"].str.contains(c, regex=False) & (cand["drop"] == "multi_class")).sum()),
                     "anonymised": int((sub["drop"] == "anonymised").sum()),
                     "length": int((sub["drop"] == "length").sum()),
                     "confound": int(sub["drop"].isin(DROP_REASONS).sum()),
                     "uncertain": int((sub["polarity"] == "unc").sum()),
                     "negated": int((sub["polarity"] == "neg").sum()),
                     "positive_occ": int((sub["polarity"] == "pos").sum())}
        pos = sub[(sub["polarity"] == "pos") & sub["drop"].isna()].copy()
        pos["key"] = pos["sentence"].str.lower()
        g = pos.groupby("key").agg(occ=("key", "size"), sentence=("sentence", "first"),
                                   n=("report_id", "nunique")).reset_index()     # n = distinct reports
        g["len"] = g["key"].str.len()
        g = g.sort_values(["n", "len", "key"], ascending=[False, True, True])
        funnel[c]["positive_unique"] = int(len(g))
        chosen = g.head(N_MAX)
        use = len(chosen) >= MIN_POS
        prompts[c] = {"use_v2": bool(use), "pos": chosen["sentence"].tolist() if use else [],
                      "pos_count": chosen["n"].astype(int).tolist() if use else [],
                      "neg": "v0_templates"}
        funnel[c]["selected"] = len(prompts[c]["pos"])
    return prompts, funnel


def freeze(out_dir, log=print, force=False):
    jp, mp = os.path.join(out_dir, "v2_prompts.json"), os.path.join(out_dir, "v2_manifest.json")
    if os.path.exists(mp) and not force:
        m = json.load(open(mp))
        assert sha256_file(jp) == m["prompts_sha256"], "v2_prompts.json changed after freezing!"
        log(f"  already frozen at {m['frozen_at']} (sha {m['prompts_sha256'][:16]}) -> unchanged")
        print_summary(json.load(open(jp)), m["funnel"], log=log)
        return m
    cand = pd.read_csv(os.path.join(out_dir, "v2_candidates.csv"), keep_default_na=True)
    sources = json.load(open(os.path.join(out_dir, "v2_sources.json")))
    prompts, funnel = select(cand)
    with open(jp, "w") as f:
        json.dump(prompts, f, indent=1, ensure_ascii=False)
    m = {"frozen_at": _dt.datetime.now(_dt.timezone.utc).isoformat(), "prompts_sha256": sha256_file(jp),
         "rules_sha256": _rules_sha(), "sources": sources, "funnel": funnel,
         "rule": {"N_MAX": N_MAX, "MIN_POS": MIN_POS, "words": [MIN_WORDS, MAX_WORDS],
                  "negatives": "6 V0 negative templates", "weights": "equal per unique sentence"},
         "note": "Frozen before the one-time MIMIC test evaluation. No MIMIC data used."}
    json.dump(m, open(mp, "w"), indent=1)
    log(f"  frozen -> {jp}\n  sha256 {m['prompts_sha256']}")
    print_summary(prompts, funnel, log=log)
    return m


def print_summary(prompts, funnel, n_show=8, log=print):
    log(f"\n  {'class':15s} {'mention':>8s} {'multi':>6s} {'confnd':>7s} {'uncert':>7s} {'neg':>6s} "
        f"{'pos occ':>8s} {'unique':>7s} {'used':>5s}  V2?")
    for c in UNSEEN:
        f = funnel[c]
        log(f"  {c:15s} {f['mentions']:8,d} {f['multi_class']:6,d} {f['confound']:7,d} {f['uncertain']:7,d} "
            f"{f['negated']:6,d} {f['positive_occ']:8,d} {f['positive_unique']:7,d} {f['selected']:5d}  "
            f"{'yes' if prompts[c]['use_v2'] else 'NO -> V0 fallback'}")
    for c in UNSEEN:
        if prompts[c]["use_v2"]:
            log(f"\n  {c} (top {min(n_show, len(prompts[c]['pos']))} of {len(prompts[c]['pos'])}):")
            for s_, n in list(zip(prompts[c]["pos"], prompts[c]["pos_count"]))[:n_show]:
                log(f"    {n:4d} x  {s_}")


def preview(out_dir, log=print, n_audit=30):
    """Selection WITHOUT freezing + an audit sample for manual checking (no MIMIC data involved)."""
    cand = pd.read_csv(os.path.join(out_dir, "v2_candidates.csv"))
    prompts, funnel = select(cand)
    rows = [{"class": c, "rank": i + 1, "count": n, "sentence": t}
            for c in UNSEEN for i, (t, n) in enumerate(zip(prompts[c]["pos"], prompts[c]["pos_count"]))]
    pd.DataFrame(rows).to_csv(os.path.join(out_dir, "v2_preview_selected.csv"), index=False)
    aud = []
    for c in UNSEEN:
        for pol in ("pos", "neg"):
            sub = cand[(cand["classes"] == c) & (cand["polarity"] == pol) & cand["drop"].isna()]
            aud.append(sub.sample(min(n_audit, len(sub)), random_state=0).assign(audit_correct=""))
    pd.concat(aud).to_csv(os.path.join(out_dir, "v2_audit_sample.csv"), index=False)
    print_summary(prompts, funnel, log=log)
    log(f"\n  preview (NOT frozen) -> {out_dir}/v2_preview_selected.csv\n"
        f"  audit sample (fill audit_correct = y/n) -> {out_dir}/v2_audit_sample.csv")
    return prompts, funnel


# ---------------------------------------------------------------- self test
SELFTEST = [
    ("Mild dextroscoliosis of the thoracic spine.", "Scoliosis", "pos"),
    ("There is levoscoliosis.", "Scoliosis", "pos"),
    ("Rightward curvature of the thoracic spine.", "Scoliosis", "pos"),
    ("Mild curvature of the thoracic spine.", "Scoliosis", "pos"),
    ("No scoliosis.", "Scoliosis", "neg"),
    ("Patient rotation and scoliosis limit evaluation.", "Scoliosis", None),
    ("Stable thoracic scoliosis compared to prior.", "Scoliosis", None),
    ("Possible mild scoliosis.", "Scoliosis", "unc"),
    ("The hila are normal.", "Hilum", "neg"),
    ("Heart size, mediastinal contour, and hila are within normal limits.", "Hilum", "neg"),
    ("Bilateral perihilar opacities consistent with edema.", None, None),
    ("Prominent right hilum.", "Hilum", "pos"),
    ("Calcified hilar lymph nodes.", "Hilum", "pos"),
    ("Hilar fullness, but no focal consolidation.", "Hilum", "pos"),
    ("Diffuse osteopenia.", "Osteopenia", "pos"),
    ("The bones are osteopenic but otherwise intact.", "Osteopenia", "pos"),
    ("Osseous structures are diffusely demineralized.", "Osteopenia", "pos"),
    ("Decreased bone density.", "Osteopenia", "pos"),
    ("Apical bullae.", "Bulla", "pos"),
    ("Bullous emphysema in the upper lobes.", "Bulla", "pos"),
    ("No bullae or pneumothorax.", "Bulla", "neg"),
    ("Cardiomegaly in this patient with known cardiomyopathy.", "Cardiomyopathy", None),
    ("Enlarged cardiac silhouette consistent with cardiomyopathy.", "Cardiomyopathy", "pos"),
    ("Bullous changes and scoliosis.", None, None),                        # multi-class -> excluded
    ("XXXX scoliosis of the spine.", "Scoliosis", None),
    ("No pneumothorax, pleural effusion, or scoliosis.", "Scoliosis", "neg"),
    ("Normal heart size, mediastinal and hilar contours.", "Hilum", "neg"),
    ("The heart, mediastinum and hila are unremarkable.", "Hilum", "neg"),
    ("The cardiomediastinal silhouette and hila are stable.", "Hilum", None),
    ("Lungs are clear; prominent hila.", "Hilum", "pos"),
    # rule revision 1.1 (IU audit)
    ("Right hilar surgical clips.", "Hilum", None),
    ("Another nodule is present near the right hilum.", "Hilum", None),
    ("Small area of atelectasis or infiltrate adjacent to the right inferior hilum.", "Hilum", None),
    ("Crowded bronchovascular markings in the hilar and perihilar region, right lower lung zones.", "Hilum", None),
    ("There is vascular congestion in bilateral hilar areas.", "Hilum", None),
    ("Decreasing bilateral hilar adenopathy.", "Hilum", None),
    ("Left knee There is osteoporosis and mild arthritic changes.", "Osteopenia", None),
    ("Scoliosis as before.", "Scoliosis", None),
    ("A 3.0 cm nodule is present within the right hilum.", "Hilum", "pos"),
    ("The left hilum is retracted superiorly.", "Hilum", "pos"),
    ("There is a calcified granuloma in the right hilum.", "Hilum", "pos"),
    ("Bone density is decreased.", "Osteopenia", "pos"),
    ("Osteopenia and degenerative changes are present in the spine.", "Osteopenia", "pos"),
    ("Increased left hilar fullness.", "Hilum", "pos"),
    # rule revision 1.2 (second IU audit)
    ("There is increased kyphotic curvature of the thoracic spine.", "Scoliosis", None),
    ("Continued hilar fullness consistent with adenopathy and bilateral interstitial opacities.", "Hilum", None),
    ("There is scoliosis and exaggeration of the thoracic kyphosis.", "Scoliosis", "pos"),
    ("There is a mild dextro scoliotic curvature of the midthoracic spine.", "Scoliosis", "pos"),
    ("Mild spine dextrocurvature noted.", "Scoliosis", "pos"),
]


def selftest():
    bad = 0
    for s, cls, pol in SELFTEST:
        got_c, got_p, why = classify(s)
        got_cls = got_c[0] if len(got_c) == 1 else None
        eff = got_p if (why is None or why == "uncertain") else None
        ok = (got_cls, eff) == (cls, pol)
        bad += not ok
        print(f"  {'ok ' if ok else 'BAD'} {s!r:72s} -> {got_c} {got_p} {why or ''}")
    assert split_sentences("1. Mild scoliosis. 2. No acute disease.") == ["Mild scoliosis.", "No acute disease."], \
        split_sentences("1. Mild scoliosis. 2. No acute disease.")
    assert not bad, f"{bad} self-test failures"
    print(f"selftest: {len(SELFTEST)} sentences ok  ✓")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract")
    e.add_argument("--reports", nargs="+", required=True)
    e.add_argument("--out", required=True)
    for name in ("preview", "summary"):
        sub.add_parser(name).add_argument("--out", required=True)
    f = sub.add_parser("freeze")
    f.add_argument("--out", required=True)
    f.add_argument("--force", action="store_true", help="re-freeze (only before any V2 test evaluation!)")
    sub.add_parser("selftest")
    a = ap.parse_args()
    if a.cmd == "selftest":
        selftest()
    elif a.cmd == "extract":
        extract(a.reports, a.out)
    elif a.cmd == "preview":
        preview(a.out)
    elif a.cmd == "freeze":
        freeze(a.out, force=a.force)
    else:
        m = json.load(open(os.path.join(a.out, "v2_manifest.json")))
        print(f"  frozen at {m['frozen_at']} | sha {m['prompts_sha256'][:16]} | rules {m['rules_sha256'][:16]}")
        print_summary(json.load(open(os.path.join(a.out, "v2_prompts.json"))), m["funnel"])


if __name__ == "__main__":
    sys.exit(main())
