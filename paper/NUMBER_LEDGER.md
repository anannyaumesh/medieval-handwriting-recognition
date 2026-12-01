# Locked conventions and number ledger

Every number in the paper, the convention it is computed under, and where it is
verified. Notebook `06-verify-paper-numbers.ipynb` asserts all of it and reports
**221/221 passing** (99 original checks plus 122 camera-ready additions).

If a number in the paper changes, change it here and in notebook 06 too, or the
next audit will find a mismatch.

---

## The conventions, fixed

Three preprocessing choices materially change results. They are now decided
once and applied everywhere.

| axis | choice | applies to | why |
|---|---|---|---|
| Unicode normalisation | **NFD** | everything | the official evaluation script normalises to NFD |
| case, error rates | **case-sensitive** | CER, WER, oracle, joint error, exact match | the official metric is case-sensitive |
| case, character frequencies | **case-folded** | training-corpus frequencies, coverage | forced: the stored corpus counts contain no case distinctions |
| whitespace | **excluded** | atomic-coverage percentages only | both vocabularies encode whitespace, so including it dilutes |
| averaging | **macro over languages** | all CER and WER | the shared task ranks on macro-averaged per-language CER |

One deliberate exception, labelled as such in §6: the composed-grapheme count
(14 characters, 1.63% of Czech text) is NFC by construction, because it is a
statement about composed forms. It is reported alongside the NFD figure, never
instead of it.

## What changed when the convention was unified

| quantity | was (NFC) | now (NFD) |
|---|---|---|
| training characters | 5,338,630 | 5,433,923 |
| distinct symbols | 242 | 180 |
| Czech absent mass | 1.63% | 0.31% |
| absence ratio | 257x | 49x |
| `w` training frequency | 0.0119% | 0.0117% |
| `k` training frequency | 0.0231% | 0.0227% |
| `z` / `y` training frequency | 0.364% / 0.403% | 0.358% / 0.400% |
| floor sweep, Czech column | 9.21 / 9.18 / 3.27 / 2.40 / 1.81 | 8.92 / 8.89 / 0.32 / 0.31 / 0.31 |

The sweep now reverses at the 0.01% floor, where Occitan is 0.33% against
Czech's 0.32%. This is stated in §6 and in the table caption rather than
smoothed over.

---

## Ledger

### Section 3, setup

| value | quantity | convention |
|---|---|---|
| 151,225 | training lines before filtering | none |
| 146,518 | after filtering | none |
| 5,433,923 | training characters | NFD, case-folded |
| 180 | distinct symbols | NFD, case-folded |
| 58,002 / 48,162 | French / Latin lines | none |
| 4,862 / 904 / 1,293 | test lines per regime | none |
| 9.43 / 10.18 / 12.96 | in-family component CER | NFD, case-sensitive, macro |
| 9.86 / 10.79 / 12.87 | zero-shot component CER | as above |
| 30.96 / 30.22 / 27.17 | cross-family component CER | as above |

### Section 4, complementarity

| value | quantity | convention |
|---|---|---|
| 6.80 / 7.02 / 24.68 | oracle CER per regime | NFD, case-sensitive, macro |
| 27.9 / 28.8 / 9.2 | relative headroom | derived |
| 42.8 / 77.1 / 77.4 / 77.3 / 99.6 | joint-error rate by language | NFD, case-sensitive |
| 38.6 / 22.7 / 0.39 | at least one component exact | NFD, case-sensitive |
| 16.2 | oracle picks the CTC component | NFD, case-sensitive |
| 62.7 / 21.1 / 16.2 | in-family oracle pick share | as above |
| 42.3 / 31.9 / 25.8 | cross-family oracle pick share | as above |
| 78.35 | cross-family oracle WER | NFD, case-sensitive, macro |
| 5 of 1,293 | Czech lines exact in any component | NFD, case-sensitive |

### Section 5, output representation

| value | quantity | convention |
|---|---|---|
| 50,265 / 1,000 | vocabulary sizes | none |
| 180 | distinct training symbols | NFD, case-folded |
| 104 | symbols the general vocabulary fragments | NFD, case-folded |
| 4.6 | share of training characters fragmented | NFD, case-folded |
| 99.8 / 95.4 | atomic coverage of training mass | NFD, case-folded |
| 97.96 / 90.22 / 94.61 / 96.97 / 95.29 | general atomic coverage by language | NFD, case-sensitive, no whitespace |
| 99.93 / 99.35 / 99.64 / 99.71 / 99.61 | corpus atomic coverage by language | as above |
| 1.97 / 9.35 / 5.03 / 2.73 / 4.32 | corpus-only atomic | as above |
| 0.00 / 0.22 / 0.02 / 0.00 / 0.00 | general-only atomic | as above |
| 0.389 / 0.417 etc. | fertility by language | NFD; NFC reported as sensitivity |

### Section 6, training distribution

| value | quantity | convention |
|---|---|---|
| 0.92 / 8.92 ... 0.006 / 0.31 | floor sweep, six rows | NFD, case-folded |
| 49 | absence ratio | NFD, case-folded |
| 0.31 / 0.0063 | absent mass, Czech / Occitan | NFD, case-folded |
| 14 / 1.63 | composed graphemes absent, and their mass | **NFC, labelled as such** |
| 0.087 / 0.196 | TV distance | NFD, case-folded |
| 0.0117 / 0.0227 / 0.3576 / 0.4001 | training frequency, w k z y | NFD, case-folded |
| 279 / 106 / 12 / 10 | target-to-training ratio | derived |
| 91.8 / 87.8 / 46.0 / 7.9 | Czech error rate, w k z y | NFD, case-folded |
| 7.13 | w+k+z share of Czech CER | NFD, case-sensitive |

### Section 7, combination

| value | quantity | convention |
|---|---|---|
| 9.09 / 8.90 / 8.47 / 8.09 | combiner variants, in-family | NFD, case-sensitive, macro |
| 9.56 / 9.43 / 9.06 | zero-shot | as above |
| 28.11 / 29.39 / 25.48 | cross-family | as above |
| 1,583 / 33 / 2.0 | lines changed, share, characters altered | NFD |
| 1,188 / 0 | merges that lengthened / shortened | none |
| 269 / 180 / 110 / 3 | net characters by agreement band | NFD |
| 6.2 | rejection rate of the rules | NFD |
| 5.3 | lines where the rules change the output | NFD |
| 65.7 / 29.4 / 4.9 | share of guard cost, Spanish / Latin / French | NFD, macro |
| 0.196 | macro CER cost of the rules | NFD, macro |
| 0.735 / 0.870 | CTC weight on Spanish / French, inverse dev CER normalised to mean 1.0 | NFD, page-level dev half |
| 15.97 / 10.11 | CTC vs best dev CER on Spanish | NFD, page-level dev half |

---

## Camera-ready additions (LP4FM 2026 reviews)

Computed by `reviewer.py`, printed by notebooks 07 to 09, asserted in notebook
06 under the `CR` prefix. Intervals are 95% page-level cluster-bootstrap
intervals (whole pages resampled within language, seed 0). Conventions are the
locked ones above unless stated. Reviewer point numbers follow the tracker.

### Section 4, complementarity

| value | quantity | convention | point |
|---|---|---|---|
| 27.9 [22.4, 33.9] / 28.8 [24.6, 33.0] / 9.2 [7.3, 11.7] | per-line selection headroom with CI, by regime | NFD, macro; B = 2000, one generator across regimes | #6 |
| [-7.8, 6.5] / [12.4, 24.8] / [14.8, 24.2] | headroom differences: in-family minus zero-shot, in-family minus cross, zero-shot minus cross | as above | #6 |
| 16.2 = 4.3 + 11.9 | oracle picks CTC = CTC exactly right (others not) + CTC least wrong, in-family | ties go to the earlier system (AR-ADAPT, AR-CORPUS, CTC) | #7 |

### Section 5, coverage partition

| value | quantity | convention | point |
|---|---|---|---|
| 22.4 / 15.3 | French: oracle picks AR-CORPUS on lines with / without a corpus-only atomic character | NFD, case-sensitive, whitespace excluded | #2 |
| 22.9 / 17.4 | Latin, same | as above | #2 |
| 27.4 / 27.6 | Spanish, same | as above | #2 |
| mixed | headroom higher with corpus-only characters in Latin, lower in French and Spanish | as above | #2 |
| 113 | in-family lines containing a character only (or also) the general vocabulary encodes atomically; four-way table degenerate | as above | #2 |

### Section 6, absence and support

| value | quantity | convention | point |
|---|---|---|---|
| 769 = 619 + 150 | absent-grapheme occurrences = unseen combinations of seen parts + unseen components | NFC case-folded graphemes; marks checked in NFD training counts | #4 |
| 2,091 / 1,616 / 0 | training count of dot above / acute / macron | NFD | #4 |
| 1 / 3 / 0 | CTC emissions of dot above / acute / macron over all tasks | NFD; all three systems' outputs are always NFD | #4 |
| | AR-ADAPT emits dot above 71 times, AR-CORPUS 34 | NFD | #4 |
| 91.8 [87.7, 95.2] / 87.8 [81.2, 93.4] | CTC error on w / k with CI | NFD, case-folded; B = 1000 | #5 |
| 41.8 [32.8, 48.5] | lowest low-support error minus highest of the 19 adequately supported letters | letters with at least 200 Czech occurrences | #5 |
| 91.3 | Czech lines containing a character below 0.05% training support | any non-whitespace character, combining marks included, NFD case-folded | #12 |
| 27.8 / 17.7 | best-system CER (CTC) on those lines / the rest | NFD, macro | #12 |
| 8.8 / 16.2 | headroom on those lines / the rest | NFD, macro | #12 |
| 12.1 / 99.3 / 23.9 | Czech headroom / joint error / best CER with all combining marks removed | references and predictions stripped of Mn characters | #9 |
| 29.8 / 29.3 | in-family / zero-shot headroom without diacritics | as above | #9 |

### Section 7, combination

| value | quantity | convention | point |
|---|---|---|---|
| 764 (15.7%) | in-family lines where exactly one system is exactly right | NFD exact match | #8 |
| 36.9 / 41.1 | submitted combiner / column ROVER keeps the right answer | as above | #8 |
| 65.4 / 19.1 / 8.7 | submitted keeps it when the right system is AR-ADAPT / AR-CORPUS / CTC | as above | #8 |
| 131 / 0.0 | lines where the two wrong systems agree exactly / submitted keeps the right answer | as above | #8 |
| all positive | net characters saved in every band of mean and of maximum pairwise distance | NFD | #8 |
| 8.42 / 8.98 / 27.77 | medoid selection CER, by regime | NFD, macro | #10 |
| 38.3 / 31.0 | share of headroom the medoid recovers, in-family / zero-shot | (best - medoid) / (best - oracle) | #10 |
| +1.01 [0.73, 1.31] | in-family medoid gain over AR-ADAPT | B = 1000 | #10 |
| 8.73 / 9.54 / 27.12 | learned selector, page-grouped 5-fold CV, by regime | gradient boosting, argmax rule fixed in advance | #10 |
| 9.16 / 29.86 | learned selector trained on in-family, zero-shot / cross-family | default AR-ADAPT | #10 |
| 26.9 | in-family headroom recovered by the learned selector | as above | #10 |

### New section, controlled vocabulary ablation

Main run: frozen `tridis_HTR` encoder, 6-layer 768-wide decoder, 5 epochs.
Replicate: 4-layer 512-wide decoder, 8 epochs. See `ablation/README.md`.

| value | quantity | convention | point |
|---|---|---|---|
| 41.2 / 46.1 / 49.0 | in-family CER, character / corpus BPE / general BPE | NFD, macro, case-sensitive | #1 |
| 43.4 / 49.0 / 52.0 | zero-shot CER | as above | #1 |
| 59.9 / 65.2 / 71.6 | cross-family CER | as above | #1 |
| 7.7 [6.7, 8.7] / 7.2 [4.8, 11.0] / 3.8 [3.2, 4.3] | three-way headroom with CI, by regime | B = 1000 | #1 |
| 7.0 / 6.7 / 2.9 | headroom, corpus BPE + general | | #1 |
| 5.7 / 5.5 / 3.2 | headroom, character + corpus BPE | | #1 |
| 4.3 / 4.6 / 1.4 | headroom, character + general | | #1 |
| +7.88 / +11.70 | general minus character, in-family / cross-family | every pairwise gap's CI excludes zero in every regime | #1 |
| +6.37 | general minus corpus BPE, cross-family | | #1 |
| 8.6 / 7.3 / 3.6 | three-way headroom, smaller decoder | same ordering of CER in every regime | #1 |
| 1,003 / 50,268 / 221 | vocabulary sizes including PAD, BOS, EOS | | #1 |

### Values that moved when the analyses were consolidated

Earlier drafts and the tracker carried these; the repository values above
supersede them. All changes are from re-seeding the bootstrap per analysis or
reporting the point estimate instead of the bootstrap median.

| quantity | earlier | locked |
|---|---|---|
| w error CI | 87.6 to 95.4 | 87.7 to 95.2 |
| k error CI | 81.0 to 93.6 | 81.2 to 93.4 |
| low-support gap | 41.5 [32.1, 48.6] (bootstrap median) | 41.8 [32.8, 48.5] (point estimate) |
| ablation CIs | first `ablation_table.tex` | regenerated from notebook 09 (endpoints move by up to 1.1 points, largest for zero-shot CER; no conclusion changes) |
| CTC alphabet | "may lack the dot-above characters" | contains the dot above and acute (emitted in NFD); macron unconfirmed |

---

## Strict audit (notebook 10)

Camera-ready text (1 Nov 2026): 569 entries, 566 pass at printed precision, 3 are
external or configuration facts, none fail. Final-day additions: character-level
co-error (Czech 15.2% of characters misread by all three systems against 1.6%
under independence and 10.4% given the character; in-family 2.7%, 0.04%, 0.70%;
notebook 07 section 9) and the two missing Table 5 rows (0.25 to 0.50 band; 24
lines with empty references). The table below records the 17
errors the audit found in the accepted version; all are corrected.

### Accepted version

302 entries audited: 282 pass at printed precision, 17 fail, 3 are external
or configuration facts. The corpus re-read on Kaggle (data/corpus_stats.json)
confirms 300 manuscripts, 2,236 page images with one ALTO file each (one page
has no text lines), 151,225 raw and 146,518 kept lines, the raw per-language
counts, and the committed character counts (5,338,630; 242 symbols). The failures are
corrections the camera-ready must make. Repository values are authoritative.

| location | quantity | paper | repository | fix |
|---|---|---|---|---|
| appendix, accuracy table | zero-shot AR-ADAPT WER | 36.1 | 36.05 (36.0496) | 36.0 |
| §5 table | Latin corpus atomic coverage | 99.35 | 99.33 | 99.33 |
| §5 table | Spanish corpus atomic coverage | 99.64 | 99.59 | 99.59 |
| §5 table | Occitan corpus atomic coverage | 99.71 | 99.70 | 99.70 |
| §5 table | Latin general-only atomic | 0.22 | 0.24 | 0.24 |
| §5 table | Spanish general-only atomic | 0.02 | 0.05 | 0.05 |
| §5 table | Czech general-only atomic | 0.00 | 0.01 | 0.01 |
| §5 text (twice) | largest corpus-only gap, Latin | 9.4 | 9.35 | 9.3 (or 9.35) |
| §5 text | "the reverse never exceeds 0.2%" | 0.2 | 0.24 | "never exceeds 0.25%" |
| §6 text | z versus k training frequency, "fifteen times" | 15 | 15.7 | "nearly sixteen times" |
| §7 text, appendix table | in-family column-wise ROVER | 8.47 | 8.49 | 8.49 |
| appendix bootstrap table | best single, CI high | +.0044 | +.0045 | +.0045 |
| appendix bootstrap table | no rules, CI | [-.0031, -.0010] | [-.0030, -.0011] | [-.0030, -.0011] |
| appendix bootstrap table | column ROVER, CI high | -.0049 | -.0050 | -.0050 |
| appendix bootstrap table | medoid ROVER, CI low | -.0114 | -.0115 | -.0115 |
| appendix bootstrap table | oracle, CI low | -.0245 | -.0246 | -.0246 |

Where the old numbers came from: 8.47% was produced by a separate ROVER-ablation
script (variant D3) whose column implementation differs slightly from
`htr_analysis.column_rover`; that script is not in this repository, and every
other column and medoid figure in the paper matches the repository version.
The bootstrap endpoints were from an earlier run of the same procedure. The
coverage cells and the 36.1 were never asserted at printed precision (notebook
06 used a 0.15-point tolerance for coverage).

Wording to check while editing (pass, but worth tightening):

* §3 gives the filtered total (146,518) and then raw per-language counts
  (French 58,002, Latin 48,162, Castilian 22%). Filtered counts are 56,363 and
  45,461, Castilian 23.0%. Either label the counts as raw or use the filtered
  ones; "70%" holds both ways (70.2 raw, 69.5 filtered).
* §6 figure caption says "21 characters occurring at least 200 times"; they are
  21 letters (26 characters if combining marks, the full stop and the space
  are counted).
* §4 lists the Czech oracle picks (42.3, 31.9, 25.8) in descending order
  without naming the systems; they are CTC, AR-ADAPT, AR-CORPUS, a different
  order from the in-family list.
* §7 "none at 15 to 25%": the net there is +3 characters, a slight loss.

---

## Failure modes this ledger exists to prevent

Four classes of error occurred during development, all of which looked
plausible in output and none of which a clean build would catch.

1. **A claim asserted but never computed.** The original §5 control used two
   glyphs that occur zero times in both the corpus and the test references.
2. **A result found in one language and generalised.** A spacing-versus-combining
   split held on Latin and failed on French and Spanish.
3. **An undefined character set.** "Ordinary letters" was 21 characters chosen by
   an unstated occurrence threshold, and included an abbreviation mark.
4. **An unreported convention dependence.** The same quantity computed under NFC
   and NFD differed by a factor of five, and a claim of "every threshold" was
   false under one of them.

Notebook 06 now tests for the first and fourth directly. The second and third
are guarded by writing the convention next to every number here.
