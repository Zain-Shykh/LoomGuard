# LoomGuard derived study results v1

These are derived scientific exports from frozen experimental revision `67fb7f6ca2dec0365b63a7454ffb57b3138b6875`. The original artifacts and correction evidence are retained privately. Hashes are integrity references to those inputs. The derived records have their own byte identities.

| File | Coverage and interpretation |
|---|---|
| `historical-original.jsonl` | 171 original-profile measurements and recorded historical thresholds |
| `corrected-rd4ad.jsonl` | 71 sealed RD4AD profiles, each with the historical measurement, both local thresholds, local effects and lineage |
| `final-comparative.jsonl` | Mixed-protocol view of 100 original PatchCore and 71 corrected RD4AD measurements |
| `historical-discrepancies.json` | Six historical review cases with exact failed fields, tolerances and aggregate rank sensitivity |
| `numerical-warnings.json` | 26 affected models, their model hashes and exact tensor names and counts |
| `science-summary.json` | Coverage, inactive AITEX identities, historical exits, correction state and derived counts |
| `matched-headlines.csv` | Equal-weight matched roll and pattern means for historical and mixed views |
| `paired-ablations.csv` | Per-unit paired mean deltas within the same dataset and method |
| `grading.csv` | Local before/after grading for 49 RAW-FABRID experimental roll entries |
| `operating-point-effects.png` | Aggregate results figure with source values in the science summary |
| `manifest.json` | Byte lengths and SHA-256 values for this version's files |
| `release.py` | Data-only generation, manifest and validation commands |

## Schema and interpretation

JSON Lines stores one object per profile, keyed by the relative canonical `profile` identifier. A canonical identifier is an experimental label, including when the historical record resides in the private archive. It need not resolve inside the public checkout. Historical rows include dataset, regime, method, unit, scientific config reference, stage and queue; original and actual owner roles A/B/C; seeds; named execution environment; original lineage hashes; original calibration and measurement; and allowlisted runtime and resources. Corrected rows carry the same model and original-result lineage, corrected calibration and sealed-result digests, protocol and row-set hashes, numerical and historical reproduction status, and the two local measurement objects. The mixed view chooses a single measurement by `measurement_protocol` for each profile. Join on `profile` when original execution provenance or flags beyond the mixed view are needed.

A measurement contains a numeric metrics object and test tile denominators. Where available it also includes tile and image confusion data, aggregate pixel overlap counts, fabric slices and roll grades. Fields in original metrics that were undefined are null. A blank CSV cell denotes an undefined metric. Precision, recall and overlap are unit fractions. False alarms are per 1,000 normal tiles. AUPRO is normalized at pixel false-positive rate 0.30. Pixel Dice and IoU use the frozen defective-tile pixel pool. Ranking compares model scores independently of the chosen operating threshold. Confusion `positive` and `negative` are true label counts. The `normal_to_anomalous` and `anomalous_to_normal` flip labels describe predicted decisions regardless of true class. Some test inputs recur across profiles.

`local-rtx-5060-ti` means Windows/WSL Ubuntu, RTX 5060 Ti, Python 3.12.3, PyTorch 2.11.0+cu128, CUDA 12.8. `kaggle-t4` denotes the recorded Tesla T4 environment, Python 3.13.16, PyTorch 2.11.0+cu130 and CUDA 13.0. `kaggle-t4-reported` means Tesla T4 as reported for the early historical MVTec PatchCore fits. Original times use their recorded boundaries. Fit minutes, scoring milliseconds per tile and GiB resource fields describe those environments. D-63 mini ablations combine calibration/model setting comparisons with the original environment difference. For RAW-FABRID and ZJU unified, use the profile record for a pooled metric and the headline table for the equal-weight fabric means. The matched headline tables exclude ablations.

`methodology_passed` means the historical parity check passed within its original tolerances. `review_required` preserves historical reproduction differences. Both statuses have complete, sealed corrected records. Three reviews concern one net false-positive tile each at the historical threshold. Seven ranking fields across the other three reviews exceed 0.0001 absolute. The two local rankings are identical. `nonfinite saved state` flags retained model limitations. The numerical inventory retains affected names and exact positive infinity, negative infinity and NaN counts. Individual images, private provenance, authorization records, signed locations, notebook identifiers, weights and datasets are outside this schema.

## Reproduce the published tables

Check the supplied package using Python 3.12 or later, from repository root.

```bash
release=results/derived/loomguard-study-v1
python3 "$release/release.py" check "$release"
```

An authorized archive holder can regenerate the data files in a separate output directory. Supply the original Member B intake evidence folder and full RD4AD correction evidence folder. The generator checks original JSON and calibration digests, lightweight correction seals, inventory coverage, table agreement, metric arithmetic and privacy-relevant field types. It uses the verified original model digests from the sealed inventory. Add `--figure` in an environment with Matplotlib to reproduce the aggregate figure. PNG rendering can differ across Matplotlib and font versions.

```bash
python3 "$release/release.py" generate --original "$ORIGINAL_STUDY" \
  --correction "$CORRECTION_STUDY" --output "$DERIVED_OUTPUT" --figure
for f in historical-original.jsonl corrected-rd4ad.jsonl final-comparative.jsonl \
  historical-discrepancies.json numerical-warnings.json science-summary.json \
  matched-headlines.csv paired-ablations.csv grading.csv; do
  cmp "$release/$f" "$DERIVED_OUTPUT/$f" || exit 1
done
```

The report explains the research conclusions, numerical caveats and known limitations. [Member A report](../../../docs/REPORT_MEMBER_A.md) · [Scientific disposition](../../../docs/SCIENTIFIC_DISPOSITION.md)
