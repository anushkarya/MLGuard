# Dataset Notes

## Source and composition

The source artifact is the project-local `dataset.csv`. The helper `download.py` identifies its Adaption dataset source as ID `d41b5841-d284-4190-9b98-ed19432c975c`; the repository does not include a source title, license, or richer provenance statement. The original CSV contains **145 rows**: 45 marked `original` and 100 marked `similar` in `expand_row_source`.

The separate `data/pilot.jsonl` contains **45 generated pilot cases** from `generate_pilot.py` (five cases for each of five issue types, five valid cases, and fifteen metric-check cases). It is not one of the train/validation/test partitions.

The Adaption dashboard also contains a separate augmented dataset named `pilot.jsonl` with **145 rows** (dataset ID `d41b5841-d284-4190-9b98-ed19432c975c`). That remote dataset is not the local 45-row generated pilot. Its 145 rows are not used for this training preparation because it predates the local cleaning/quarantine step.

## Cleaning

The cleaning script reads `dataset.csv` without writing to it. It retains **95 examples** in `data/cleaned_dataset.jsonl`: all 45 `original` rows and 50 `similar` rows. It writes **50 examples** to `data/quarantined_examples.jsonl`. In the recorded output, all 50 were quarantined because their prompts requested `metric_errors` while their completions used the incompatible `metric_checks` schema.

For retained generated rows, the script removed **35** reported/correct metric entries whose values were equal, since those entries did not represent an error. It recomputed two clearly incorrect `correct` metric values only where a prompt provided one explicit TP/FP/FN/TN confusion matrix. Those corrections are listed for source rows 12 and 55 in [the cleaning report](../reports/cleaning_report.md). Ambiguous examples were not rewritten.

The source CSV remains the source of truth and is not modified by the cleaning script. Detailed row-level source auditing is in `reports/dataset_row_audit.csv` and `reports/audit_summary.json`; the earlier structural audit recorded 144 structurally passing rows and one row requiring review for a reported metric outside the 0–1 range. Structural validity does not establish semantic label correctness.

## Train, validation, and test partitions

`scripts/clean_and_split.py` uses seed **20261217**, targets 80/10/10 proportions, and keeps identified similarity groups together. It normalizes the experiment portion of prompts, joins exact normalized matches and pairs with `SequenceMatcher` similarity of at least 0.84 into connected groups, then assigns whole groups deterministically using a seeded shuffle and greedy size balancing. The recorded run produced **47 groups**:

| Partition | Examples | Share of 95 |
| --- | ---: | ---: |
| Train | 71 | 74.7% |
| Validation | 15 | 15.8% |
| Test | 9 | 9.5% |
| **Total** | **95** | **100%** |

The counts differ from the target ratios because groups are assigned intact. The split artifacts are `data/train.jsonl`, `data/validation.jsonl`, and `data/test.jsonl`. See [the split report](../reports/split_report.md) for the method and limitations.

## Adaption training-data preparation snapshot

For the challenge workflow, only the **71 rows in `data/train.jsonl`** were uploaded as a new raw prompt/completion dataset (`4dbd6290-86b0-4f98-9246-7137a9b59759`). Validation and test rows remained local and were not included. A 929-row similar-example expansion was requested from that training-only dataset (new dataset ID `a6435ed8-f151-4d87-a75a-8f075cc28e71`). The estimate was **10 Adaption credits**; the request was accepted, but the latest status check still reported `running` with no row count or progress. It is not yet verified as usable training data. The original CSV and local split files were not changed.

Adaption's AutoScientist interface reported a minimum of **1,000 training rows**. No training run has been launched. The 71-row upload alone does not meet that minimum.

## Known limitations

- Only the source row counts and source marker are documented; the original upstream dataset title, license, collection procedure, and full provenance are not recorded in this project.
- “Similar” rows are identified by the source metadata; the project does not document how the upstream source generated them.
- The duplicate grouping is textual. It can miss paraphrased duplicates and can join unrelated scenarios that use similar wording.
- The held-out test partition has only 9 examples. It is too small to support robust performance claims, especially across five issue categories.
- Retaining structurally valid examples does not confirm that their labels are semantically correct. No exhaustive semantic relabeling was recorded.
- The 45-case pilot is programmatically generated and should not be treated as an independent real-world benchmark.