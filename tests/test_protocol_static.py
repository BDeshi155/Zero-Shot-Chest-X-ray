"""Static + unit checks of the zero-shot protocol guards (R0-R7)."""
import os
import re
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import pandas as pd  # noqa
import torch  # noqa

from common.constants import SEEN_CLASSES, UNSEEN_CLASSES, PROXY_FOLDS  # noqa
from common.protocol import (ProtocolViolation, TestLock, assert_no_class_specific_params,  # noqa
                             assert_text_model_allowed, assert_training_prompts_clean, read_csv_guarded)
from data.prompts import build_prompt_table  # noqa

ALLOWED_UNSEEN_READERS = {"eval_test.py", os.path.join("data", "build_splits.py"),
                          os.path.join("common", "protocol.py"),   # protocol.py = definition/docstring
                          os.path.join("analysis", "hilum_audit.py")}  # v6.4 post-hoc audit: needs FINAL lock + own lock


def py_files():
    for dp, _, fns in os.walk(ROOT):
        if "/tests" in dp or "__pycache__" in dp:
            continue
        for fn in fns:
            if fn.endswith(".py"):
                yield os.path.relpath(os.path.join(dp, fn), ROOT)


def expect_violation(fn, *a, **k):
    try:
        fn(*a, **k)
    except ProtocolViolation:
        return
    raise AssertionError(f"{fn.__name__} did not raise")


def main():
    # 1) allow_unseen=True only in eval_test.py and build_splits.py
    offenders = []
    for f in py_files():
        src = open(os.path.join(ROOT, f)).read()
        if re.search(r"allow_unseen\s*=\s*True", src) and f not in ALLOWED_UNSEEN_READERS:
            offenders.append(f)
    assert not offenders, f"unseen labels read outside the evaluation script: {offenders}"
    print("R0/R3/R5: allow_unseen=True only in", sorted(ALLOWED_UNSEEN_READERS), " ✓")

    # 2) guarded reader really drops unseen columns
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "x.csv")
        pd.DataFrame({"dicom_id": ["a"], "Hilum": [1], "Edema": [0]}).to_csv(p, index=False)
        df = read_csv_guarded(p)
        assert list(df.columns) == ["dicom_id", "Edema"], df.columns
        expect_violation(read_csv_guarded, p, usecols=["Hilum"])
    print("R0: read_csv_guarded drops unseen columns / refuses explicit requests  ✓")

    # 3) R1: every training prompt of the 40 seen classes is blacklist-free; any unseen prompt is caught
    seen_rows = build_prompt_table(SEEN_CLASSES)
    assert_training_prompts_clean([r["text"] for r in seen_rows])
    for c in UNSEEN_CLASSES:
        for ht in ("hilar enlargement", "hilum"):
            rows = build_prompt_table([c], hilum_text=ht)
            expect_violation(assert_training_prompts_clean, [r["text"] for r in rows])
    for fold, hid in PROXY_FOLDS.items():
        tr = [c for c in SEEN_CLASSES if c not in hid]
        tr_txt = [r["text"] for r in build_prompt_table(tr)]
        hid_txt = [r["text"] for r in build_prompt_table(hid)]
        assert_training_prompts_clean(tr_txt, hidden_prompts=hid_txt)
        expect_violation(assert_training_prompts_clean, tr_txt + hid_txt[:1], hidden_prompts=hid_txt)
    print("R1: seen prompts clean, unseen/proxy-hidden prompts rejected  ✓")

    # 3b) proxy folds are word-clean: no hidden class shares a whole content word with the 35 kept
    from common.constants import class_text
    stop = {"of", "the", "and", "other"}

    def words(c):
        return {w for w in re.findall(r"[a-z]+", class_text(c).lower()) if w not in stop}
    for fold, hid in PROXY_FOLDS.items():
        kept = set().union(*(words(c) for c in SEEN_CLASSES if c not in hid))
        leak = {h: sorted(words(h) & kept) for h in hid if words(h) & kept}
        assert not leak, f"proxy fold {fold} leaks class-name words into training: {leak}"
    print("proxy folds word-clean (no hidden class name word appears in training prompts)  ✓")

    # 4) R2
    m = torch.nn.Linear(10, 40)
    expect_violation(assert_no_class_specific_params, m, {40})
    print("R2: class-sized parameter detected  ✓")

    # 5) R7
    assert_text_model_allowed("microsoft/BiomedVLP-CXR-BERT-general")
    expect_violation(assert_text_model_allowed, "microsoft/BiomedVLP-CXR-BERT-specialized")
    print("R7: CXR-BERT-specialized rejected  ✓")

    # 6) R5 lock
    with tempfile.TemporaryDirectory() as d:
        lk = TestLock(d, "run1")
        lk.check()
        lk.write(None)
        expect_violation(lk.check)
        lk.check(force=True)
    print("R5: second test evaluation blocked without --force  ✓")
    # V2 (external-report prompts for unseen classes) is inference-only: no training code may touch it
    train_side = ["train.py", "select_proxy.py"] + [f for f in py_files() if f.split(os.sep)[0] in ("losses", "models")] \
        + [os.path.join("data", n) for n in ("dataset.py", "report_captions.py", "prompts.py", "precompute_text.py")]
    leaks = [f for f in train_side if re.search(r"external_prompts|v2_prompts|predict_v2|llm_prompts|v3_prompts|analysis\.ensemble|analysis\.collapse|analysis\.scoring|analysis\.negation_dir|analysis\.spine_scd", open(os.path.join(ROOT, f)).read())]
    assert not leaks, f"V2 prompts referenced from training code: {leaks}"
    print("V2/V3/ensemble: inference-only code not referenced by any training code  ✓")
    # v6: proxy lexicon catches every proxy-hidden class name, and nothing of the kept classes' names
    from common.constants import proxy_hidden_regex
    for fold, hid in PROXY_FOLDS.items():
        rx = proxy_hidden_regex(fold)
        for c in hid:
            assert rx.search(class_text(c)), f"{fold}: lexicon misses its own class name {c!r}"
        kept = [c for c in SEEN_CLASSES if c not in hid]
        hit = [c for c in kept if rx.search(class_text(c))]
        assert not hit, f"{fold}: lexicon also matches kept classes {hit}"
    rx = proxy_hidden_regex("P2")
    for s_, exp in (("Heart size is mildly enlarged.", True), ("The heart is not enlarged.", True),
                    ("Free intraperitoneal air.", True), ("There is free fluid.", False)):
        assert bool(rx.search(s_)) == exp, (s_, exp)
    print("v6: proxy caption lexicon matches hidden names only  ✓")
    print("PROTOCOL STATIC OK")


if __name__ == "__main__":
    main()
