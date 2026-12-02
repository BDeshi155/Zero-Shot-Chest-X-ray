"""V3: LLM-written visual descriptions as unseen-class POSITIVE prompts (+ a random-word control).

Inference only, like V2: the frozen files have the V2 layout, so the unchanged predict_v2.py scores
them (score = mean over the descriptions - mean over the 6 V0 negative templates) and eval_test.py
evaluates them under their own locks (..._v3, ..._v3ctl).

Rules (fixed in code, hashed into the manifest as rules_sha256; never tuned on val or test):
  * exactly the 5 unseen classes; MIN_N..MAX_N distinct sentences per class
  * each sentence <= MAX_WORDS words, no negation words (the prompt must DESCRIBE the finding)
  * a class's sentences may not name another unseen class (no cross-talk between the 5)
  * the descriptions come from a fixed instruction (INSTRUCTION) given to an LLM that was shown no
    MIMIC data and no result of this project; the LLM name and the instruction go into the manifest
Control (WaffleCLIP-style): for every description, "<V0 positive prompt>, <random words>." with the
same number of words, drawn with a fixed seed from a neutral vocabulary.  If V3 is not better than
the control, the gain comes from prompt averaging, not from the medical content.

  python -m data.llm_prompts freeze  --desc desc.json --llm "model name" --out DIR
  python -m data.llm_prompts control --v3 DIR --out DIR_CTL
  python -m data.llm_prompts show    --out DIR
"""
import argparse
import datetime as _dt
import hashlib
import inspect
import json
import os
import re

import numpy as np

from common.constants import UNSEEN_CLASSES, class_text
from common.protocol import sha256_file

MIN_N, MAX_N, MAX_WORDS = 3, 20, 40
NEGATION = re.compile(r"\b(no|not|without|absent|absence|negative|free of|rule[ds]? out|normal|unremarkable)\b", re.I)
CLASS_TERMS = {
    "Hilum": ["hilum", "hilar", "hila"],
    "Scoliosis": ["scoliosis", "scoliotic", "curvature of the spine"],
    "Cardiomyopathy": ["cardiomyopathy", "cardiomyopathic"],
    "Bulla": ["bulla", "bullae", "bullous"],
    "Osteopenia": ["osteopenia", "osteopenic", "demineraliz", "bone density"],
}
INSTRUCTION = (
    "You are an experienced thoracic radiologist. For the chest X-ray finding \"{name}\", write {n} short, "
    "distinct sentences, each under 25 words, describing how this finding LOOKS on a frontal or lateral "
    "chest radiograph, written like the findings section of a radiology report. Describe only what is "
    "visible: location, shape, density, size, borders. Do not use negations, do not mention any other "
    "disease or finding by name, and do not give history, causes, differential diagnosis or treatment. "
    "Return one sentence per line.")
INSTRUCTION_N = 10
# neutral vocabulary for the control: everyday, non-anatomical, non-medical words
VOCAB = ("river garden window paper orange silver morning travel music winter candle market pencil bridge "
         "yellow ladder forest button kitchen summer violin basket planet harbor jacket island ribbon tunnel "
         "marble letter cotton puzzle mirror anchor velvet lemon castle meadow rocket saddle thunder pepper "
         "lantern carpet whistle garlic compass blanket feather pillow canyon cobalt maple parrot tomato "
         "wagon shadow kettle copper desert falcon ginger hammer jungle ladle magnet napkin oyster pebble "
         "quilt raven spoon tiger umbrella walnut zebra acorn bicycle cactus dolphin engine fiddle glacier "
         "helmet igloo jigsaw kayak lobster muffin nutmeg orchard pirate quartz rabbit sailor teapot unicorn "
         "valley wizard yogurt almond banjo cherry daisy eagle flute goblet honey ivory jasmine koala lilac "
         "mango noodle olive peach quiver radish sparrow tulip vanilla willow").split()


def rules_sha():
    src = json.dumps({"MIN_N": MIN_N, "MAX_N": MAX_N, "MAX_WORDS": MAX_WORDS, "NEG": NEGATION.pattern,
                      "TERMS": CLASS_TERMS, "INSTRUCTION": INSTRUCTION, "VOCAB": VOCAB,
                      "control": inspect.getsource(control_sentences)}, sort_keys=True)
    return hashlib.sha256(src.encode()).hexdigest()


def _norm(s):
    s = re.sub(r"\s+", " ", str(s)).strip().strip("-•*0123456789.) ").strip()
    return (s[0].upper() + s[1:] + ("" if s.endswith(".") else ".")) if s else ""


def validate(desc):
    """desc: {class: [sentence, ...]} -> cleaned dict; raises with every problem listed."""
    errs = []
    if set(desc) != set(UNSEEN_CLASSES):
        errs.append(f"classes must be exactly {UNSEEN_CLASSES}, got {sorted(desc)}")
    out = {}
    for c in UNSEEN_CLASSES:
        seen, clean = set(), []
        for s in desc.get(c, []):
            t = _norm(s)
            if not t or t.lower() in seen:
                continue
            seen.add(t.lower())
            low = t.lower()
            if len(t.split()) > MAX_WORDS:
                errs.append(f"{c}: longer than {MAX_WORDS} words: {t!r}")
            if NEGATION.search(t):
                errs.append(f"{c}: negation/normality word in: {t!r}")
            other = [o for o, terms in CLASS_TERMS.items() if o != c and any(w in low for w in terms)]
            if other:
                errs.append(f"{c}: names another unseen class {other}: {t!r}")
            clean.append(t)
        if not MIN_N <= len(clean) <= MAX_N:
            errs.append(f"{c}: {len(clean)} distinct sentences (need {MIN_N}-{MAX_N})")
        out[c] = clean
    if errs:
        raise ValueError("V3 descriptions rejected:\n  " + "\n  ".join(errs))
    return out


def _write_frozen(out_dir, prompts, extra, force=False):
    jp, mp = os.path.join(out_dir, "v3_prompts.json"), os.path.join(out_dir, "v2_manifest.json")
    os.makedirs(out_dir, exist_ok=True)
    body = json.dumps({c: {"use_v2": True, "pos": prompts[c]} for c in UNSEEN_CLASSES}, indent=1, ensure_ascii=False)
    if os.path.exists(mp):
        m = json.load(open(mp))
        if hashlib.sha256(body.encode()).hexdigest() == m.get("content_sha256"):
            print(f"  already frozen at {m['frozen_at']} (sha {m['prompts_sha256'][:16]}) -> unchanged")
            return m
        if not force:
            raise RuntimeError(f"{out_dir} is already frozen ({m['frozen_at']}) with DIFFERENT content. Frozen "
                               f"prompts must not change after freezing; use a new folder (and say so in the paper).")
    open(jp, "w").write(body)
    m = {"frozen_at": _dt.datetime.now(_dt.timezone.utc).isoformat(), "prompts_sha256": sha256_file(jp),
         "content_sha256": hashlib.sha256(body.encode()).hexdigest(), "rules_sha256": rules_sha(),
         "n_per_class": {c: len(prompts[c]) for c in UNSEEN_CLASSES}}
    m.update(extra)
    json.dump(m, open(mp, "w"), indent=1)
    return m


def freeze(desc, out_dir, llm, force=False):
    p = validate(desc)
    m = _write_frozen(out_dir, p, {"variant": "v3_llm_descriptions", "llm": llm, "instruction": INSTRUCTION,
                                   "instruction_n": INSTRUCTION_N}, force=force)
    print(f"  V3 frozen at {m['frozen_at']} | sha {m['prompts_sha256'][:16]} | rules {m['rules_sha256'][:16]} | "
          + ", ".join(f"{c}={len(p[c])}" for c in UNSEEN_CLASSES))
    return m


def control_sentences(c, sentences):
    name = class_text(c)
    lead = f"{name[0].upper() + name[1:]} is present"
    seed = int(hashlib.sha256(f"v3ctl|{c}".encode()).hexdigest()[:8], 16)
    rng = np.random.RandomState(seed)
    out = []
    for s in sentences:
        k = max(2, len(s.split()) - len(lead.split()))
        out.append(f"{lead}, " + " ".join(rng.choice(VOCAB, size=min(k, len(VOCAB)), replace=False)) + ".")
    return out


def control(v3_dir, out_dir, force=False):
    m3 = json.load(open(os.path.join(v3_dir, "v2_manifest.json")))
    p3 = json.load(open(os.path.join(v3_dir, "v3_prompts.json")))
    assert sha256_file(os.path.join(v3_dir, "v3_prompts.json")) == m3["prompts_sha256"], "V3 file changed after freezing"
    p = {c: control_sentences(c, p3[c]["pos"]) for c in UNSEEN_CLASSES}
    m = _write_frozen(out_dir, p, {"variant": "v3_random_word_control", "v3_prompts_sha256": m3["prompts_sha256"]},
                      force=force)
    print(f"  control frozen at {m['frozen_at']} | sha {m['prompts_sha256'][:16]} (matched to V3 {m3['prompts_sha256'][:16]})")
    return m


def show(out_dir, n=4):
    m = json.load(open(os.path.join(out_dir, "v2_manifest.json")))
    p = json.load(open(os.path.join(out_dir, "v3_prompts.json")))
    print(f"{m['variant']} | frozen {m['frozen_at']} | sha {m['prompts_sha256'][:16]}" + (f" | LLM {m['llm']}" if m.get("llm") else ""))
    for c in UNSEEN_CLASSES:
        print(f"  {c} ({len(p[c]['pos'])}):")
        for s in p[c]["pos"][:n]:
            print(f"     - {s}")


def main():
    ap = argparse.ArgumentParser(description="V3 LLM-description prompts")
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("freeze")
    f.add_argument("--desc", required=True)
    f.add_argument("--llm", required=True)
    f.add_argument("--out", required=True)
    c = sub.add_parser("control")
    c.add_argument("--v3", required=True)
    c.add_argument("--out", required=True)
    s = sub.add_parser("show")
    s.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.cmd == "freeze":
        freeze(json.load(open(a.desc)), a.out, a.llm)
    elif a.cmd == "control":
        control(a.v3, a.out)
    else:
        show(a.out)


if __name__ == "__main__":
    main()
