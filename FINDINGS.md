# Findings and evidence

The submitted Milestone 4 deck is `reports/Can NLP understand math memes - submitted PM4.pdf`. Earlier milestone decks and draft figures are preserved in `reports/` and `output/png/`. Values below name their run because the OCR corpus and weighting changed between experiments.

## Main 410-image Tesseract experiment

The original dataset archive contains 10,003 images. A seed-42 sample of 2,000 produced 1,993 nonempty Tesseract OCR records. After preprocessing, 1,383 had at least five usable tokens, and 410 met the math-rich filter. The source is `work/run_math_segment.py`; the full 45-run grid is in `outputs/math_segment_results.json`.

| Setting | Values tried | Evidence |
| --- | --- | --- |
| OCR | Tesseract PSM 11 | `work/tesseract_sample.py`, `outputs/tesseract_ocr_2000.jsonl` |
| Shared vocabulary | `min_df=3`, `max_df=0.5`, 3,000 features, seed 42 | `work/run_math_segment.py` |
| Topic counts | 3, 4, 5, 6, 8 for LDA, NMF, and LSA | `outputs/math_segment_results.json` |
| Feature variants | baseline `(math=1, noise=1)`; math_2x `(2, 0.5)`; math_3x `(3, 0.35)` | `outputs/math_segment_results.json` |
| LDA | binary counts, batch learning, 40 iterations, 20% held-out split | `work/run_math_segment.py` |
| NMF | NNDSVDa, up to 800 iterations | `work/run_math_segment.py` |
| LSA | 50-dimensional truncated SVD; K-means with 20 initializations | `work/run_lsa_clusters.py`, `outputs/lsa_cluster_results.json` |

### LDA

The *baseline, unweighted* k=2–12 extension is in `output/png/lda_baseline_k2_to_k12.json`; `output/png/lda_k2_to_k12.json` is the separate math-weighted extension. In the baseline, k=2 has the lowest held-out perplexity (2,444.8). K=3 has the highest mean top-word NPMI (+0.0476, versus +0.0437 at k=2); k=12 is −0.074. At k=3, the top-word groups emphasize proof/theorem, group/topology/set, and a mixed set/function/integral pattern. The terms overlap, so these are broad word patterns, not validated subject labels.

The image audit used one top-posterior and one seeded random image from each topic for k=2, 3, and 12. Its rubric, filenames, and 34 ratings are in `output/png/lda_human_audit/`. For k=12, 17/24 reviewed images had a clear joke and 14/24 matched a leading topic term; the sample was small and unblinded. The deck's final k=3 choice favored the slight NPMI gain and a more readable third pattern, despite k=2's lower perplexity. The supporting plots are in `output/png/lda_matplotlib_evidence/`.

### NMF and LSA

The math_3x k=2–12 extension is in `output/png/main_410_k2_to_k12.json`. NMF k=4 had the best mean NPMI in that extension (−0.1705; k=2 was −0.1731), while reconstruction error kept decreasing through k=12. Its four top-term patterns were proof/theorem, set/topology, function/continuity, and number/sum. At k=4, the topic sizes were 74, 125, 135, and 76. Representative images were reviewed qualitatively; no blinded NMF precision score was measured.

LSA reduced the same weighted TF-IDF matrix to 50 dimensions and clustered it independently. At k=4, optimal label matching placed 323/410 images in corresponding NMF and LSA groups (78.8%); adjusted mutual information was 0.576. This measures model agreement, not accuracy against human labels. `results/results_model_agreement.txt` records the contingency tables. Across seeds 42, 1, 7, 11, and 23, NMF k=4 assignments were stable (AMI 1.0 against seed 42); LSA's mean AMI was 0.696 and LDA's was 0.064 in this stability check. See `results/results_stability_check.txt`.

## Other trials

| Trial | Parameters or comparison | Saved results |
| --- | --- | --- |
| Pix2Text pilot | OCR on 495 images; K-means, LDA, NMF, BERTopic model grids | `outputs/pix2text_ocr_495.jsonl`, `outputs/model_results_450.json`, `work/plan_analysis/model_results_94.json`, `model_results_182.json`, `model_results_450.json` |
| Classical topic models | Pix2Text OCR; k=4, 6, 8, 10, 12; math TF-IDF weight 0.45; LDA prose weight 2 | `outputs/classical_topic_results.json` |
| Prose-weighted topics | k=3, 4, 5, 6, 8; math TF-IDF weight 0.25 | `outputs/prose_topic_results.json` |
| MSC feature experiment | k=3, 4, 5, 6, 8; binary math terms | `outputs/msc_topic_results.json` |
| Extended Tesseract corpus | 45 LDA/NMF/LSA combinations on the broader document set | `outputs/extended_model_results.json` |
| Pix2Text parameter search | minimum words 3/5; math weight 0/0.15/0.3; domain weight 1/1.7; k=3/4/5/6/8 | `work/optimized_grid.json` (60 rows) |
| Pix2Text Milestone 4 sweep | original corpus versus ≤120-token filter; math weight 0.45 versus 1.5; k=2–12 | `output/png/m4_topic_sweep.json` (22 rows) |
| Math notation weighting | nine weights from 0.05 to 2 | `output/png/notation_weight_sweep.json` |
| OCR length filter | no limit, 120, or 80; k=2/4/12 | `output/png/ocr_length_filter_experiment.json` |
| Milestone 5 BERTopic | MiniLM-L6-v2 embeddings; UMAP 15 neighbors/5 dimensions; HDBSCAN minimum cluster sizes 8/15/25/40 | `outputs/milestone5_bertopic_results.json` |
| Milestone 5 zero-shot | Two label sets and hypothesis wordings on 410 documents | `outputs/milestone5_zsc_results.json`, `milestone5_zsc_rephrased_results.json` |

`results/run_index.csv` provides one searchable row per saved run, with the run's scalar settings and metrics. The original JSON files retain top words, representative filenames, topic sizes, and nested outputs. Figure PNGs and run logs are included alongside their scripts and results.

## Claim checks

- The submitted deck calls the NMF themes “bigrams.” The displayed labels summarize top terms; the k=4 NMF lists are mostly single words, with some merged phrases from preprocessing.
- The submitted deck describes k=2 LDA as a notation-heavy versus text-heavy split. The saved k=2 top words instead show a proof/theorem group and a set/function/group group. The repository has no quantitative notation-rate comparison for those two LDA assignments, so that wording remains an interpretation rather than a measured result.
- The submitted deck's LDA +0.048 and +0.044 NPMI values come from the **unweighted baseline** extension. The separately math-weighted LDA extension has different scores. Do not mix the two runs.
- The NMF k=4 human comparison was a visual review of examples. Only the LDA k=2/3/12 audit has per-image ratings in the saved files.
