"""Paired bootstrap significance tests for MultiGameLoc v2.

Reads the saved test set, system outputs and MQM judgements from results/
and writes results/significance.json.

    pip install sacrebleu
    python scripts/significance.py
"""
import collections
import json
import random
from pathlib import Path

from sacrebleu.metrics import BLEU, CHRF

R = Path(__file__).resolve().parent.parent / "results"
SYSTEMS = ["base", "ft", "ft_synth"]
PAIRS = [("base", "ft"), ("ft", "ft_synth"), ("base", "ft_synth")]
B = 1000  # bootstrap resamples

test = [json.loads(l) for l in open(R / "test.jsonl", encoding="utf-8")]
H = {}
for s in SYSTEMS:
    rows = sorted((json.loads(l) for l in open(R / f"hyp_{s}.jsonl", encoding="utf-8")), key=lambda r: r["id"])
    H[s] = [r["hyp"] for r in rows]

metrics = {"chrF++": CHRF(word_order=2), "BLEU": BLEU()}


def corpus(metric, system, idx):
    return metric.corpus_score([H[system][i] for i in idx], [[test[i]["tgt"] for i in idx]]).score


rng = random.Random(1)
out = {}
for lang in ["tr", "de"]:
    idx = [i for i, t in enumerate(test) if t["lang"] == lang]
    for a, b in PAIRS:
        for name, m in metrics.items():
            delta = corpus(m, b, idx) - corpus(m, a, idx)
            ds = sorted(corpus(m, b, s) - corpus(m, a, s)
                        for s in ([rng.choice(idx) for _ in idx] for _ in range(B)))
            p = sum(d <= 0 for d in ds) / B  # one-sided: b is not better than a
            out[f"{lang}|{a}->{b}|{name}"] = {"delta": round(delta, 2),
                                              "ci95": [round(ds[int(0.025 * B)], 2), round(ds[int(0.975 * B) - 1], 2)],
                                              "p": p}

# MQM penalty (lower is better), paired over segments judged for both systems
P = collections.defaultdict(dict)
for j in (json.loads(l) for l in open(R / "mqm_judgements.jsonl", encoding="utf-8")):
    if j["penalty"] is not None:
        P[(j["system"], j["lang"])][j["id"]] = j["penalty"]
for lang in ["tr", "de"]:
    for a, b in PAIRS:
        ids = sorted(set(P[(a, lang)]) & set(P[(b, lang)]))
        diff = lambda s: sum(P[(b, lang)][i] - P[(a, lang)][i] for i in s) / len(s)
        ds = sorted(diff([rng.choice(ids) for _ in ids]) for _ in range(B))
        out[f"{lang}|{a}->{b}|MQM"] = {"delta": round(diff(ids), 2),
                                       "ci95": [round(ds[int(0.025 * B)], 2), round(ds[int(0.975 * B) - 1], 2)],
                                       "p": sum(d >= 0 for d in ds) / B, "n": len(ids)}

(R / "significance.json").write_text(json.dumps(out, indent=1))
for k, v in out.items():
    print(f"{k:32s} {v['delta']:+6.2f}  95% CI [{v['ci95'][0]:+.2f}, {v['ci95'][1]:+.2f}]  p={v['p']:.3f}")
