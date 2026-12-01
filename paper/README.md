# Analysis

Reproduces every result in the paper *Complementary Within, Correlated Across:
Output Representation and Ensemble Headroom under Language Transfer*
(Anannya Umesh, LP4FM workshop at NeurIPS 2026, camera-ready version).
Shared code lives in `htr_analysis.py` and `reviewer.py`; the notebooks are thin
and map one-to-one onto paper sections.

A note on terms. The paper calls the best-of-N line-level selection bound the
**per-line selection headroom**. The code and notebooks keep the older name,
**oracle**, for the same quantity; the numbers are identical.

| notebook | paper section | what it produces |
|---|---|---|
| `01-ground-truth-recovery.ipynb` | §3 | per-line ground truth from the re-released test archive; establishes the evaluation metric |
| `02-complementarity.ipynb` | §4 | oracle headroom, joint-error rate, exact-match coverage, oracle pick distribution |
| `03-tokenizer-coverage.ipynb` | §5 | glyph fragmentation, per-glyph error, fertility, abbreviation penalty |
| `04-training-distribution.ipynb` | §6 | corpus reconstruction, floor sweep, absent characters, per-character error |
| `05-combination.ipynb` | §7 | combiner reimplementation, method comparison, agreement gradient, bootstrap CIs |
| `06-verify-paper-numbers.ipynb` | all | asserts every published number against a fresh computation |
| `07-reviewer-analyses.ipynb` | §4 to §7 | camera-ready analyses on the submitted systems: headroom intervals, the 16.2% split, disagreement measures and the minority-correct test, orthography control, absent characters per recognizer, the low-support contrast, low-support lines, the coverage partition |
| `08-selection-combiners.ipynb` | §7 | medoid and learned selection combiners, beyond voting |
| `09-vocabulary-ablation.ipynb` | new section | scores the controlled output-vocabulary ablation (two decoder sizes) |
| `10-paper-number-audit.ipynb` | all | strict audit: every number printed in the camera-ready paper (569 entries) against its recomputed value, at the printed precision |

Notebooks 07 to 09 are thin wrappers around `reviewer.py`; each saves its
numbers to `results/`. Notebook 06 calls the same functions again and asserts
every camera-ready number under the `CR` prefix.

Run `06` after any change to the data or predictions. It is the fastest way to
find out whether something has drifted.

## Setup

    pip install -r requirements.txt

Then run the notebooks in order, or run `06` alone. No path editing is needed.

## What ships here

All inputs are bundled, so the notebooks run end to end with no external data.

    data/ground_truth/           recovered per-line references, all three tasks
    data/test_xml/               the .mufichecker.xml test transcriptions (no images)
    data/training_char_counts.json   242 character counts from the training corpus
    predictions/                 nine prediction files, three systems x three tasks
    models/corpus_bpe/           the 1,000-token corpus vocabulary
    models/tridis_HTR/           the general-purpose vocabulary (vocab.json + merges.txt)
    ablation/                    predictions of the vocabulary ablation, its training
                                 script and run summaries (see ablation/README.md)
    results/                     JSON written by notebooks 07 to 09

**The raw training corpus is not required.** It is needed only to regenerate
`data/training_char_counts.json`, which is committed. Notebook 04 keeps that
path behind `REGENERATE = False`; set it True with `TRAIN_ROOT` pointing at the
300 manuscript folders to rebuild the counts and verify their provenance.

Notebook 01 likewise regenerates `data/ground_truth/` from `data/test_xml/`,
so the alignment can be re-derived rather than taken on trust.

## Status

All ten notebooks execute cleanly and are committed with their outputs.
Notebook 06 reports **221/221 checks passed** (99 original, 122 camera-ready),
and the strict audit in notebook 10 reports **566 PASS and 3 n/a** over 569
entries. Full run of notebook 06: about 3.5 minutes on a laptop CPU.

The ablation itself was trained on Kaggle GPUs and is not rerun here; its
predictions are bundled, and everything computed from them is reproduced.

## Three things that are easy to get wrong

**The metric is the macro-average of per-language CER**, not a
character-weighted micro-average. The two differ by about a point on Task 1.
Notebook 01 derives this from known dashboard scores rather than assuming it.

**The canonical test transcription is the `.mufichecker.xml` variant.** The
plain `.xml` files in the same archive contain different text and do not
reconcile with the dashboard.

**The corpus reconstruction must reproduce 151,225 raw lines and all eight
per-language counts.** Notebook 04 asserts this before computing anything.
Requiring a matching image file per page, which seems harmless, silently drops
6,758 lines, most of them Latin, and shifts every frequency in §6.

## Scope

The oracle in notebook 02 requires the reference transcription. It bounds
selection, not combination, and is not a system. Notebook 05 treats the
submitted combiner as fixed and analyses it after the fact; the better-scoring
variants it reports are post-hoc analysis, not proposed improvements.

## Conventions

Fixed once and applied everywhere. See `NUMBER_LEDGER.md` for the full mapping
of every published number to its convention.

- **NFD** normalisation throughout, matching the official evaluation script.
- **Case-sensitive** for error rates; **case-folded** for character frequencies,
  which is forced because the stored corpus counts carry no case distinctions.
- **Whitespace excluded** from atomic-coverage percentages.
- **Macro-averaged** over languages, as the shared task ranks.

One labelled exception: the composed-grapheme count in Section 6 is NFC by
construction, since it is a claim about composed forms. It is reported next to
the NFD figure, never instead of it.

## The strict audit (notebook 10)

`paper_audit.py` lists every number printed in the paper with its LaTeX
location, and notebook 10 recomputes each one. A number passes only if the
recomputed value rounds to exactly what is printed. Notebook 06's tolerances
were set per check and in places allowed the last printed digit to differ;
the audit closes that gap and is the authority on whether the text matches the
code.

Against the camera-ready text the audit gives **566 PASS and 3 n/a** (569
entries, including corpus provenance checks); nothing fails. Against the
accepted version it had found 17 errors, all corrected in the camera-ready and
listed in `NUMBER_LEDGER.md`. The corpus provenance entries were verified
against the raw training data on Kaggle with `kaggle_verify_corpus.py`; its
output is committed as `data/corpus_stats.json`.

The last cell of notebook 10 optionally checks that every audited value
actually appears in the LaTeX source. Set `LP4FM_TEX_DIR` to the folder with
the camera-ready `.tex` files to run it; otherwise it is skipped. The four
values it reports as absent (the per-task test line counts and the 33.3 behind
"just under a third") are internal quantities, not printed numbers.

## Camera-ready corrections recorded here

* **CTC's alphabet.** An earlier note said CTC might be unable to emit the
  dot-above characters. All three systems' outputs are always NFD, and CTC
  emits the combining dot above once and the combining acute three times, so
  both marks are in its output alphabet. Every dot-above and acute grapheme is
  representable by all three systems; the macron is never emitted by any
  system, so CTC's support for it is unconfirmed.
* **The disagreement framing in §7.2.** Under minimum pairwise distance the
  submitted combiner's gains concentrate where two outputs agree; under mean
  or maximum distance it gains in every band. The minority-correct test
  (notebook 07, section 3) replaces it.
* **Vocabulary as the cause of AR-ADAPT's advantage.** Under controlled
  conditions the general vocabulary is the worst of the three (notebook 09).

## Null results recorded here

Notebook 03 documents a per-glyph error analysis that does not replicate. It is
kept because it is the reason the paper claims no causal link between
vocabulary coverage and individual character errors:

- the glyphs proposed as a control occur zero times in training and in test;
- pooled across the treatment set the difference is -0.7 points and reverses
  without the single most favourable glyph;
- a spacing-versus-combining split holds on Latin and fails on French and Spanish.
