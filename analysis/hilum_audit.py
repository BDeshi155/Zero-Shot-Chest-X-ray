"""v6.4: why is Hilum stuck? A post-hoc audit of the CXR-LT "Hilum" label (diagnostic only, no new system).

Hypothesis H (stated before running): the CXR-LT Hilum label behaves like "the report mentions the hila"
(including routine normal statements such as "hilar contours are normal"), not like "hilar disease".
If H holds, no image model can rank Hilum much better than ~0.6, because most positives look normal.

What the script measures (all rules below are fixed in this file; nothing is tuned on the result):

  A. text, TRAIN reports (label-free): how often a report mentions the hila, and how.
  B. text vs label, TEST: P(Hilum label = 1 | how the report mentions the hila).
  C. labels only, TEST: is a Hilum-positive study more often "Normal"? co-occurrence lift with seen classes.
  D. model, TEST (image level, same rows as eval_test): AUROC of the "hilar enlargement" score (FINAL), the
     raw-name score (hilumraw) and P(Normal), separately for each kind of positive.
  E. ceilings, TEST:
       mention oracle : score = 1[report mentions the hila]               -> how close label is to "mention"
       disease oracle : score = 1[report describes an abnormal hilum], ties broken by the hilumraw score
                        = what a PERFECT hilar-disease detector would reach on this label
       no-info bound  : f_abn * 1 + (1 - f_abn) * 0.5, f_abn = share of positive images whose report
                        describes an abnormal hilum (images carry no information about the rest)

Sentence categories (regex, frozen; a random sample per category is written for manual checking):
  perihilar : every hila token is "perihilar" (a location of another finding, e.g. edema)
  abnormal  : an abnormal-hilum term (enlarged, prominent, fullness, adenopathy, node, mass, congestion,
              engorged, plethoric, bulky, calcified, retracted, elevated, ...) that is not negated in its clause
              (neither "no/without/not ..." before it nor "... is not seen/absent/resolved" after it)
  location  : the hilum used as a place ("nodule projecting over the left hilum")
  normal    : a normal / negated statement ("hila are normal", "no hilar enlargement")
  other     : anything else
Study category: abnormal if any abnormal sentence; normal_only if every hila sentence is normal;
other_mention otherwise; none if no hila sentence.

Pre-declared reading:
  "label tracks mention"  if AUROC(mention oracle) >= 0.90 and P(label | normal_only) >= 0.50
  "image ceiling is low"  if disease oracle <= 0.75

Protocol: reads TEST labels -> runs only after the pre-registered final test (--require_lock), writes its
own lock (one run; --force re-run is logged), and changes no model, prediction or reported result.

  python -m analysis.hilum_audit --config C --opts ... --reports cleaned.jsonl \
      --final test_FINAL.parquet --hilumraw test_HILUMRAW.parquet --require_lock <FINAL lock name> \
      --run_name <lock name> --out DIR
"""
import argparse
import json
import os
import re

import numpy as np
import pandas as pd

from common.config import load_config
from common.constants import SEEN_CLASSES
from common.metrics import _ap_auc_from_sorted, _prep
from common.protocol import TestLock, read_csv_guarded, sha256_file

HIL = re.compile(r"\b(?:peri)?hil(?:um|ums|a|ar|us|i|es)\b", re.I)
PERI = re.compile(r"\bperihil", re.I)
NEG = re.compile(r"\b(?:no|without|not|negative for|free of|absence of|resolved|resolution of)\b", re.I)
NORMAL = re.compile(r"\b(?:normal(?:ly)?|unremarkable|within normal limits|wnl|stable|unchanged|preserved|"
                    r"symmetric(?:al)?|clear|intact|top[- ]normal)\b", re.I)
ABN = re.compile(r"enlarg|prominen|fullness|\bfull\b|adenopath|lymph\s*node|\bnodes?\b|\bmass(?:es)?\b|congest|"
                 r"engorg|plethor|bulky|calcif|retract|elevat|distort|widen|lobulat|asymmetr|haz(?:y|iness)", re.I)
POSTNEG = re.compile(r"\b(?:(?:is|are|was|were)\s+not\s+(?:seen|identified|present|evident|appreciated|visualized)|"
                     r"not\s+(?:seen|identified|present|evident)|ruled out|absent|resolved|no longer)\b", re.I)
LOC = re.compile(r"\b(?:over(?:lying)?|at|near|adjacent to|project(?:s|ing|ed)?|in the region of|"
                 r"at the level of|toward|from|into)\b[^.;]{0,25}\bhil", re.I)
CLAUSE = re.compile(r"[,;:]|\bbut\b|\bhowever\b|\balthough\b", re.I)
SENT_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")
RAW_KEYS = ("report", "raw_report", "original_report", "report_text", "text")
DEC_KEYS = ("source_text", "original_text", "orig_text", "sentence", "text", "final_text")
STUDY_CATS = ("none", "normal_only", "other_mention", "abnormal")
SENT_CATS = ("normal", "abnormal", "location", "perihilar", "other")


def id_num(x):
    s = str(x).strip()
    if s[:1] in "spSP":
        s = s[1:]
    return int(float(s))


def sentence_category(s):
    toks = [m.group(0).lower() for m in HIL.finditer(s)]
    if not toks:
        return None
    if all(t.startswith("peri") for t in toks):
        return "perihilar"
    for clause in CLAUSE.split(s):
        for m in ABN.finditer(clause):
            if not NEG.search(clause[:m.start()]) and not POSTNEG.search(clause[m.end():]):
                return "abnormal"
    if LOC.search(s):
        return "location"
    if NORMAL.search(s) or NEG.search(s):
        return "normal"
    return "other"


def study_category(cats):
    if not cats:
        return "none"
    if "abnormal" in cats:
        return "abnormal"
    if all(c == "normal" for c in cats):
        return "normal_only"
    return "other_mention"


def report_sentences(r, stats):
    for k in RAW_KEYS:
        if isinstance(r.get(k), str) and r[k].strip():
            stats[f"raw:{k}"] = stats.get(f"raw:{k}", 0) + 1
            return [x.strip() for x in SENT_SPLIT.split(r[k]) if x.strip()]
    out = []
    for d in r.get("decisions") or []:
        for k in DEC_KEYS:
            v = d.get(k)
            if isinstance(v, str) and v.strip():
                if k == "final_text" and d.get("final_action") == "drop":
                    break
                stats[f"decision:{k}"] = stats.get(f"decision:{k}", 0) + 1
                out.append(v.strip())
                break
    return out


def read_reports(path, keep):
    """{study_num: (study_category, [(sentence, category)])} for studies in `keep`."""
    out, stats, first_keys = {}, {}, None
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if first_keys is None:
                first_keys = {"record": sorted(r), "decision": sorted((r.get("decisions") or [{}])[0])}
            sid = id_num(r["study_id"])
            if sid not in keep:
                continue
            sents = [(s, sentence_category(s)) for s in report_sentences(r, stats)]
            sents = [(s, c) for s, c in sents if c]
            out[sid] = (study_category([c for _, c in sents]), sents)
    return out, stats, first_keys


def boot_auc(y, s, subj, n_boot=500, seed=0):
    """AUROC + patient-level bootstrap 95% CI (same scheme as common.metrics)."""
    order, ys, ends = _prep(y.astype(float), s.astype(float))
    _, point = _ap_auc_from_sorted(ys, ends, np.ones((1, len(y))))
    u, inv = np.unique(subj, return_inverse=True)
    rng, res = np.random.default_rng(seed), []
    for i in range(0, n_boot, 50):
        cnt = np.stack([np.bincount(rng.integers(0, len(u), len(u)), minlength=len(u))
                        for _ in range(min(50, n_boot - i))])
        res.append(_ap_auc_from_sorted(ys, ends, cnt[:, inv][:, order].astype(float))[1])
    res = np.concatenate(res)
    lo, hi = np.nanpercentile(res, [2.5, 97.5])
    return float(point[0]), float(lo), float(hi)


def fmt(t):
    return "-" if t is None else f"{t[0]:.3f} [{t[1]:.3f}, {t[2]:.3f}]"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--opts", nargs="*", default=[])
    ap.add_argument("--reports", required=True, help="cleaned.jsonl of the report-cleaning pipeline")
    ap.add_argument("--final", required=True, help="test_FINAL parquet (Hilum prompt 'hilar enlargement')")
    ap.add_argument("--hilumraw", required=True, help="test_HILUMRAW parquet (Hilum prompt 'hilum')")
    ap.add_argument("--require_lock", required=True, help="lock name of the pre-registered final test")
    ap.add_argument("--run_name", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n_boot", type=int, default=500)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    cfg = load_config(a.config, a.opts)
    lock_dir = cfg.paths.get("test_lock_dir") or os.path.join(cfg.experiment.output_root, "_test_locks")
    req = os.path.join(lock_dir, re.sub(r"[^A-Za-z0-9_.-]+", "_", a.require_lock) + ".lock")
    assert os.path.exists(req), f"pre-registered final test not done yet ({req}) -> audit refused"
    lock = TestLock(lock_dir, a.run_name)
    lock.check(force=a.force)                                   # BEFORE touching test labels
    os.makedirs(a.out, exist_ok=True)

    # ---------------------------------------------------------------- A. train reports (label-free)
    split_ids = lambda sp: set(pd.read_csv(os.path.join(cfg.paths.splits_dir, f"{sp}_frontal.csv"),
                                           usecols=["study_id"])["study_id"].map(id_num))
    train_ids = split_ids("train")
    lab = read_csv_guarded(os.path.join(cfg.paths.splits_dir, "test_labels_all_views.csv"), allow_unseen=True)
    lab["dicom_id"] = lab["dicom_id"].astype(str)
    lab["sid"] = lab["study_id"].map(id_num)
    test_ids = set(lab["sid"])
    rep, src_stats, first_keys = read_reports(a.reports, train_ids | test_ids)
    print(f"report fields used: {src_stats} | first record keys: {first_keys}", flush=True)

    def text_table(ids):
        cats = pd.Series([rep[i][0] for i in ids if i in rep])
        sc = pd.Series([c for i in ids if i in rep for _, c in rep[i][1]])
        return {"studies_with_report": int(len(cats)), "studies_without_report": int(len(ids) - len(cats)),
                "study_category_share": {k: float((cats == k).mean()) for k in STUDY_CATS},
                "mention_rate": float((cats != "none").mean()),
                "hila_sentences": int(len(sc)),
                "sentence_category_share": {k: float((sc == k).mean()) if len(sc) else None for k in SENT_CATS}}
    res = {"hypothesis": "Hilum label ~ 'report mentions the hila' (incl. normal statements)",
           "report_fields_used": src_stats, "first_record_keys": first_keys,
           "A_train_text": text_table(train_ids), "A_test_text": text_table(test_ids)}

    # sentence lists for manual checking
    rows = [(sp, s, c) for sp, ids in (("train", train_ids), ("test", test_ids)) for i in ids if i in rep
            for s, c in rep[i][1]]
    sdf = pd.DataFrame(rows, columns=["split", "sentence", "category"])
    sdf.groupby(["split", "category", "sentence"]).size().rename("count").reset_index() \
        .sort_values(["split", "category", "count"], ascending=[True, True, False]) \
        .groupby(["split", "category"]).head(40).to_csv(os.path.join(a.out, "hilum_sentences_top.csv"), index=False)
    smp = sdf[sdf["split"] == "test"].groupby("category", group_keys=False) \
        .apply(lambda g: g.sample(min(len(g), 100), random_state=0))
    smp.assign(manual_ok="").to_csv(os.path.join(a.out, "hilum_sentences_sample_for_manual_check.csv"), index=False)

    # ---------------------------------------------------------------- B/C. study level, test labels
    st = lab.groupby("sid")[["Hilum"] + SEEN_CLASSES].max()
    st["cat"] = [rep[i][0] if i in rep else "no_report" for i in st.index]
    stx = st[st["cat"] != "no_report"]
    res["B_label_given_text"] = {
        k: {"studies": int((stx["cat"] == k).sum()),
            "P(Hilum=1)": float(stx.loc[stx["cat"] == k, "Hilum"].mean()) if (stx["cat"] == k).any() else None,
            "share_of_positive_studies": float(((stx["cat"] == k) & (stx["Hilum"] == 1)).sum()
                                               / max(int(stx["Hilum"].sum()), 1))}
        for k in STUDY_CATS}
    res["B_studies_without_report"] = int((st["cat"] == "no_report").sum())
    h1, h0 = st[st["Hilum"] == 1], st[st["Hilum"] == 0]
    lift = {c: {"P(c|Hilum=1)": float(h1[c].mean()), "P(c|Hilum=0)": float(h0[c].mean()),
                "lift": float(h1[c].mean() / h0[c].mean()) if h0[c].mean() > 0 else None} for c in SEEN_CLASSES}
    res["C_cooccurrence"] = {"prevalence_study": float(st["Hilum"].mean()), "Normal": lift["Normal"],
                             "top_lift": dict(sorted(((k, v) for k, v in lift.items() if v["lift"]),
                                                     key=lambda kv: -kv[1]["lift"])[:8])}

    # ---------------------------------------------------------------- D/E. image level (eval_test rows)
    fin = pd.read_parquet(a.final)
    hr = pd.read_parquet(a.hilumraw)[["dicom_id", "Hilum"]].rename(columns={"Hilum": "s_raw"})
    fin["dicom_id"], hr["dicom_id"] = fin["dicom_id"].astype(str), hr["dicom_id"].astype(str)
    im = fin[["dicom_id", "Hilum", "Normal"]].rename(columns={"Hilum": "s_enl", "Normal": "s_normal"}) \
        .merge(hr, on="dicom_id").merge(lab[["dicom_id", "subject_id", "sid", "Hilum"]], on="dicom_id")
    assert len(im) == len(fin), f"rows lost when joining predictions and labels ({len(im)} vs {len(fin)})"
    im["cat"] = [rep[i][0] if i in rep else "no_report" for i in im["sid"]]
    y, subj = im["Hilum"].to_numpy().astype(int), im["subject_id"].to_numpy()
    scores = {"FINAL ('hilar enlargement')": im["s_enl"].to_numpy(), "hilumraw ('hilum')": im["s_raw"].to_numpy(),
              "P(Normal)": im["s_normal"].to_numpy()}
    subsets = {"all positives": np.ones(len(im), bool)}
    for k in ("abnormal", "normal_only", "other_mention", "none", "no_report"):
        subsets[f"positives: {k}"] = (im["cat"] == k).to_numpy()
    D = {}
    for sname, m in subsets.items():
        keep = (y == 0) | ((y == 1) & m)
        npos = int(((y == 1) & m).sum())
        D[sname] = {"n_pos_images": npos}
        if npos >= 5:                                         # too few -> no AUROC
            for name, s in scores.items():
                D[sname][name] = boot_auc(y[keep], s[keep], subj[keep], a.n_boot)
    res["D_auroc_by_positive_type"] = D
    abn = (im["cat"] == "abnormal").to_numpy()
    mention = im["cat"].isin(["normal_only", "other_mention", "abnormal"]).to_numpy()
    r_raw = pd.Series(im["s_raw"]).rank(pct=True).to_numpy()
    f_abn = float(abn[y == 1].mean())
    res["E_ceilings"] = {
        "mention_oracle": boot_auc(y, mention.astype(float) + 1e-6 * r_raw, subj, a.n_boot),
        "disease_oracle": boot_auc(y, abn.astype(float) + 1e-6 * r_raw, subj, a.n_boot),
        "share_positive_images_abnormal_text": f_abn,
        "no_info_bound": f_abn + (1 - f_abn) * 0.5,
        "hilumraw_reference": D["all positives"].get("hilumraw ('hilum')")}
    E, B = res["E_ceilings"], res["B_label_given_text"]
    v1 = E["mention_oracle"][0] >= 0.90 and (B["normal_only"]["P(Hilum=1)"] or 0) >= 0.50
    v2 = E["disease_oracle"][0] <= 0.75
    res["verdict"] = {"label_tracks_mention": bool(v1), "image_ceiling_low": bool(v2)}
    json.dump(res, open(os.path.join(a.out, "hilum_audit.json"), "w"), indent=1, default=float)

    # ---------------------------------------------------------------- markdown
    pc = lambda x: "-" if x is None else f"{100 * x:.1f}%"
    L = ["# Hilum label audit (post-hoc diagnostic; no model or result changed)", "",
         f"Hypothesis: {res['hypothesis']}", f"Report text fields used: `{src_stats}`", "",
         "## A. How reports mention the hila (text only)", "",
         "| | train studies (label-free) | test studies |", "|---|---|---|"]
    At, Ae = res["A_train_text"], res["A_test_text"]
    L.append(f"| studies with report | {At['studies_with_report']:,} | {Ae['studies_with_report']:,} |")
    L.append(f"| mention the hila | {pc(At['mention_rate'])} | {pc(Ae['mention_rate'])} |")
    for k in STUDY_CATS[1:]:
        L.append(f"| study: {k} | {pc(At['study_category_share'][k])} | {pc(Ae['study_category_share'][k])} |")
    for k in SENT_CATS:
        L.append(f"| hila sentences: {k} | {pc(At['sentence_category_share'][k])} | "
                 f"{pc(Ae['sentence_category_share'][k])} |")
    L += ["", f"Test label prevalence (study level): {pc(res['C_cooccurrence']['prevalence_study'])}", "",
          "## B. Test label given the report text", "", "| report says | studies | P(Hilum = 1) | share of positives |",
          "|---|---|---|---|"]
    for k in STUDY_CATS:
        L.append(f"| {k} | {B[k]['studies']:,} | {pc(B[k]['P(Hilum=1)'])} | {pc(B[k]['share_of_positive_studies'])} |")
    Cn = res["C_cooccurrence"]["Normal"]
    L += ["", "## C. Labels only", "",
          f"P(Normal label | Hilum = 1) = {pc(Cn['P(c|Hilum=1)'])}  vs  P(Normal | Hilum = 0) = "
          f"{pc(Cn['P(c|Hilum=0)'])}  (lift {Cn['lift']:.2f})", "",
          "Highest co-occurrence lift: " + ", ".join(f"{k} {v['lift']:.2f}"
                                                     for k, v in res["C_cooccurrence"]["top_lift"].items()), "",
          "## D. Image-level AUROC by kind of positive (negatives = all Hilum-negative images)", "",
          "| positives | n images | " + " | ".join(scores) + " |", "|---|---|" + "---|" * len(scores)]
    for sname, d in D.items():
        L.append(f"| {sname} | {d['n_pos_images']:,} | " +
                 " | ".join(fmt(d[n]) if n in d else "-" for n in scores) + " |")
    L += ["", "## E. Ceilings", "", "| | AUROC |", "|---|---|",
          f"| mention oracle (report mentions the hila) | {fmt(E['mention_oracle'])} |",
          f"| disease oracle (perfect hilar-disease detector) | {fmt(E['disease_oracle'])} |",
          f"| no-info bound ({pc(f_abn)} of positive images have abnormal-hilum text) | {E['no_info_bound']:.3f} |",
          f"| our hilumraw (reference) | {fmt(E['hilumraw_reference'])} |", "",
          "## Pre-declared reading", "",
          f"- label tracks mention (mention oracle ≥ 0.90 and P(label | normal_only) ≥ 50%): "
          f"**{'yes' if v1 else 'no'}**",
          f"- image ceiling is low (disease oracle ≤ 0.75): **{'yes' if v2 else 'no'}**", "",
          "Check the regex with `hilum_sentences_sample_for_manual_check.csv` (100 random test sentences per "
          "category; fill `manual_ok`) and report its precision next to these numbers."]
    open(os.path.join(a.out, "hilum_audit.md"), "w").write("\n".join(L) + "\n")
    lock.write(os.path.join(a.out, "hilum_audit.json"),
               {"run_name": a.run_name, "out_dir": a.out, "kind": "post-hoc label audit (diagnostic)",
                "code_sha256": sha256_file(os.path.abspath(__file__)),
                "inputs_sha256": {"final": sha256_file(a.final), "hilumraw": sha256_file(a.hilumraw)}})
    print("\n".join(L))


if __name__ == "__main__":
    main()
