# REEMap

REEMap provides code and derived data for geological language modelling, rare-earth mineral identification and spatial ranking of recorded rare-earth occurrences.

- [Experiments](experiments/) includes regional DistilBERT adaptation, mineral-name tests, geological attribute retrieval and spatial ranking.
- [Data](data/) contains evaluation results, provenance and compact inputs for the country and source analyses.
- [Models](models/README.md) describes the six regional geological DistilBERT checkpoints and how to load them with the matching configuration and tokeniser. The checkpoints require separate download assets.

## Reproduce the archived results

Run these commands from the repository root. The first two require NumPy and pandas. The third uses Python 3.10 or later and the standard library.

~~~sh
python scripts/check_results.py
python scripts/extend_georee.py data/extension_inputs.zip --output reproduced
python scripts/reproduce_recent_results.py
~~~

The third command reads [REEMap_Reproducibility.zip](data/REEMap_Reproducibility.zip) and recomputes the mineral-identification scores from archived predictions. The archive contains the experimental protocols, per-probe predictions, result summaries and hashes.

| Experiment | Archived files | Runner |
| --- | --- | --- |
| Full-corpus masked-language pretraining across five seeds | `full_corpus/` holds the Canadian baseline and broad and REE-enriched runs, corpus coverage, training exposure and archived uncertainty intervals. | [reemap_full_corpus2.py](experiments/reemap_full_corpus2.py) |
| Matched MLM versus joint mineral supervision across five seeds | `mineral_supervision/` holds the matched conditions, frozen controls, protocol, per-probe predictions and summary statistics. | [mineral_identification.py](experiments/mineral_identification.py) |
| Hosted LLM passage-removal evaluation | `hosted_models/` holds the article licence manifest, candidate orders and prompt, predictions, scores and run status. Four endpoints completed the paired evaluation. | [reemap_six_models.py](experiments/reemap_six_models.py) |
| Supplement S1 | `supplement_s1/` holds the text-length frequencies, spatial group counts and the count-reproduction script. | `python supplement_s1/audit_counts.py` from the extracted archive |

The corpus and supervision experiments share a fresh held-out article split, with equal-mineral accuracy reported across five training seeds. The hosted evaluation compares context and list-only prompts on the same 188 probes from 140 articles.

To verify Supplement S1 separately, extract the archive and run its audit script:

~~~sh
python -m zipfile -e data/REEMap_Reproducibility.zip reproduced/recent
python reproduced/recent/supplement_s1/audit_counts.py
~~~

## Rerunning training and hosted inference

The archived predictions can be verified offline. Full retraining requires the original geological inputs, indices, matching weights and caches. The full-corpus and supervision runners accept local research paths through `--project`, `--g` and `--r`. The full-corpus runner also uses the prior mineral-identification run for split and checkpoint preparation. Consult the runner arguments and archived protocols for the original settings.

The hosted runner requires the original holdout preparation inputs and an OpenRouter key, and can incur API charges. Its local roots can be set using `REEMAP_PROJECT`, `REEMAP_GEOLOGYAI_ROOT` and `REEMAP_GEOREE_ROOT`. The archived predictions are sufficient for the offline score check.

The archive distributes derived results and provenance. Raw publication and locality text, private run caches and training weights are stored separately. `runner_provenance.json` records the archived and repository script digests. The repository copies use configurable or generic data paths.
