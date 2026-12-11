# REEMap

REEMap provides experiments and derived data for geological language modelling and spatial ranking of recorded rare-earth occurrences.

- [Experiments](experiments/) include regional DistilBERT adaptation, geological attribute retrieval, mineral-name tests and spatial ranking.
- [Data](data/) include evaluation results, provenance and compact inputs for the country and source analyses.
- [Models](models/README.md) documents the regional geological DistilBERT checkpoints and tokenizer.

## Reproduce the results

With Python, NumPy and pandas, run from the repository root:

```sh
python scripts/check_results.py
python scripts/extend_georee.py data/extension_inputs.zip --output reproduced
```

Training and map acquisition require the underlying source data and model caches used by the original Windows experiments. To regenerate plots, first create a figures directory and run the relevant plotting script in scripts/.
