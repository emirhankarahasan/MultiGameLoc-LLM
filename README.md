# MultiGameLoc-LLM

Fine-tuning Llama 3 8B Instruct with LoRA for English → Turkish and English → German **game localization**, and measuring whether it actually helps.

The question behind the project: can a small open model learn a game's terminology from its own translation memory, and can synthetic, terminology-focused data push it further? Everything runs in one Colab notebook on a free T4 GPU.

## Results

Held-out test set: 150 segments per language from *The Battle for Wesnoth* (one third contain glossary terms). Systems:

- **base**: Llama 3 8B Instruct, no training
- **ft**: LoRA fine-tune on 3,661 real translation pairs
- **ft_synth**: the same, plus 600 LLM-generated, terminology-focused pairs

| System | Lang | chrF++ | BLEU | COMET | Term accuracy | MQM penalty ↓ |
|---|---|---|---|---|---|---|
| base | tr | 37.5 | 12.3 | 0.697 | 4% | 9.78 |
| ft | tr | 45.2 | 19.4 | 0.802 | 80% | 6.81 |
| ft_synth | tr | **46.9** | **22.8** | **0.817** | **86%** | **6.70** |
| base | de | 43.7 | 18.3 | 0.720 | 42% | 6.45 |
| ft | de | 46.5 | 21.3 | **0.807** | 74% | 5.84 |
| ft_synth | de | **48.1** | **23.5** | 0.805 | **78%** | **5.12** |

*Term accuracy*: share of the 50 glossary-term segments where the approved target term appears in the output. *MQM penalty*: average error penalty per segment from an LLM judge (minor 1, major 5, critical 10, capped at 25) on 60 segments per language and system. Lower is better.

### What holds up statistically

Paired bootstrap resampling (1,000 resamples; `scripts/significance.py`, full output in `results/significance.json`):

| Comparison | chrF++ Δ (95% CI) | BLEU Δ (95% CI) | MQM Δ (95% CI) |
|---|---|---|---|
| tr: base → ft | **+7.6** [+4.6, +10.6] | **+7.1** [+3.0, +10.4] | **−3.3** [−4.6, −2.1] |
| tr: ft → ft_synth | +1.8 [−0.9, +4.6] | **+3.4** [+0.2, +7.7] | −0.1 [−1.2, +0.9] |
| de: base → ft | **+2.8** [+1.1, +5.0] | **+3.0** [+0.5, +6.2] | −0.6 [−2.1, +0.7] |
| de: ft → ft_synth | **+1.6** [+0.4, +2.9] | **+2.3** [+0.6, +4.0] | −0.7 [−1.8, +0.3] |

Bold = the 95% interval excludes zero.

### Findings

1. **Fine-tuning teaches the game's terminology.** Turkish term accuracy goes from 4% to 80%. The base model translates *Necromancer* as "nekromanci" and *Lich* as "lich"; the fine-tuned model uses the game's terms "Kara Büyücü" and "Umacı".
2. **The gain is largest where the base model is weakest.** Turkish improves on every metric, and the LLM judge's error penalty drops by about 30% (major errors: 103 → 63 over the same 60 segments). German starts higher and improves less; its MQM change is not significant.
3. **Synthetic data helps a little, not a lot.** It adds 1.6 to 3.4 points of chrF++/BLEU and a few points of term accuracy, but the judge sees no reliable difference from plain fine-tuning. Treat it as promising, not proven.
4. **The runaway generation problem from v1 is mostly gone.** Outputs that kept generating past the translation: 3 of 150 for base Turkish, 1 with fine-tuning, 0 with synthetic data.

### Where it still fails

- **Invented names.** The German model turns *Caribe* (a fish unit) into "Riesenkrabben" (giant crabs) or "Riesenschildkröten" (giant turtles). Fine-tuning gave it confidence with the game's style, not knowledge of every unit.
- **Fluency in Turkish is still weak.** Outputs like "Aptal deli" for *Deluded fool* are understandable but not shippable.
- **Markup.** The synthetic-data model broke one of the eight Turkish segments with tags.

See `results/` for every output and judgement.

## Method

**Data.** The official Turkish and German PO files of *The Battle for Wesnoth* (`wesnoth-did`, `wesnoth-units`, `wesnoth-tutorial`, `wesnoth-tb`, GPL-2.0). Fuzzy, plural and untranslated entries are dropped, leaving 4,153 pairs. Split: 3,661 train, 192 validation, 300 test. The test set is fixed before training and never used for training.

**Glossary.** Unit names from `wesnoth-units` (291 Turkish and 310 German terms), built from the training split only.

**Fine-tuning.** Unsloth + Hugging Face TRL `SFTTrainer`, LoRA r=16 on all attention and MLP projections, 4-bit base model, 2 epochs, learning rate 2e-4, effective batch size 16. Loss is computed on the translation only (`train_on_responses_only`).

**Synthetic data.** Claude generates 300 new sentences per language that use glossary terms in context, with their translations. A second adapter is trained on real + synthetic data.

**Evaluation.** chrF++ and BLEU (sacreBLEU), COMET (`Unbabel/wmt22-comet-da`), glossary term accuracy, tag preservation, runaway-output rate, and an LLM-as-a-judge MQM score in the style of GEMBA-MQM.

## Limitations

- **Small test set.** 150 segments per language and a single reference translation.
- **Unvalidated judge.** The MQM judge is an LLM. Its scores have not been compared with human annotators.
- **Possible contamination.** Wesnoth translations are public, so the base model may have seen some of them during pre-training.
- **One run.** One random seed and one split per configuration. No hyperparameter search.

## Repository

| Path | What it is |
|---|---|
| `MultiGameLoc_v2.ipynb` | The full pipeline: data, training, synthetic data, evaluation (with outputs from the run above) |
| `results/test.jsonl` | The held-out test set |
| `results/hyp_*.jsonl` | Outputs of each system on the test set |
| `results/mqm_judgements.jsonl` | Every MQM judgement, with error spans |
| `results/comet_scores.json`, `results/significance.json` | COMET scores and bootstrap results |
| `scripts/significance.py` | Recomputes the significance table from `results/` |
| `legacy/` | v1: the first attempt, kept for reference |

## How to run

1. Open `MultiGameLoc_v2.ipynb` in Google Colab with a T4 GPU (Runtime → Change runtime type).
2. Optional: add `ANTHROPIC_API_KEY` under Secrets (the key icon) to enable synthetic data and MQM judging. Without it, those steps are skipped.
3. Run all cells. A full run takes about 1.5 to 2.5 hours.

## Data license

Training and test data come from *The Battle for Wesnoth* translations, licensed under GPL-2.0. Translation credit belongs to the Wesnoth translation teams.
