# Controlled output-vocabulary ablation

Predictions from decoders that differ only in their output vocabulary,
trained on Kaggle (2 x T4) with `ablation.py`. Scored by notebook 09.

## Design

* **Encoder**: `magistermilitum/tridis_HTR` (commit 9ac6d93), frozen. Features
  are cached once; the decoder sees the central text band (patch rows 6 to 17)
  plus CLS, 289 tokens per line.
* **Decoder**: transformer decoder with tied input and output embeddings,
  trained from scratch.
* **Data**: the 120,871-line train split of the shared-task corpus, built by
  the data pipeline; 1,999 held-out validation lines (whole manuscripts) for
  epoch selection. Test: the 7,059 test lines in `../data/test_xml`.
* **Vocabularies** (+3 for PAD, BOS, EOS): character (221, built from the
  training text), corpus BPE (1,003), general BPE (50,268).
* **Selection**: the epoch with the lowest validation loss; greedy decoding
  with a per-vocabulary length cap (1.3 x the 99.9th percentile of training
  target length).

## Runs

| folder | decoder | epochs | variants | Kaggle runtime |
|---|---|---|---|---|
| `main/` | 6 layers, width 768, 12 heads (the AR-CORPUS decoder) | 5 | corpus_bpe + general (run 1), character (run 2) | 4.2 h + 2.8 h |
| `small/` | 4 layers, width 512 | 8 | all three in one run | 4.8 h |

`main/` was trained in two sessions to fit Kaggle's 12-hour limit. Data order,
validation split and test order are deterministic, so the two sessions'
predictions align line for line (notebook 09 asserts 7,059 keys per file).
Batch 16, learning rate 1e-4, 10% warmup, no label smoothing, seed 13.

`small/` was produced by an earlier revision of `ablation.py` with the same
data, encoder, band and vocabularies; its full hyperparameters are recorded
only as far as `kaggle_results.json` shows.

## Files

    ablation.py                     the training script (main run settings)
    main/preds_{variant}.json       test predictions, keys "task_N|line_index"
    main/kaggle_results_run{1,2}.json   the script's own summary, configs, loss curves
    small/preds_{variant}.json
    small/kaggle_results.json

Model weights are not bundled (230 to 330 MB each); they are not needed to
reproduce any number.

## Caveats stated in the paper

* Absolute CER is high (41 to 72%) because the encoder is frozen; the
  comparison between vocabularies is the result, not the accuracy.
* The output layer grows with the vocabulary, so capacity cannot be held
  fixed. The largest vocabulary has the most parameters and performs worst.
* Zero-shot intervals are wide (15 Occitan pages).
