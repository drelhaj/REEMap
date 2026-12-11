# Regional Geological DistilBERT

The original training used continued masked-language modelling on regional locality descriptions. The three conditions were Asia, balanced North America, and the balanced three-region mixture. Each condition has two selected checkpoints (seeds 42 and 123). The 65.92% equal-region masked-token accuracy is a summary across seeds for the three-region condition. The global spatial experiment averaged the two seed rankings before validation selected the blend weight. A single checkpoint does not reproduce that ensemble, the structured spatial model or the BGE-M3/Qwen3 concept projections.

The original PyTorch files contain state_dict, condition, seed, best_epoch and selection_loss. The base configuration and tokenizer are shared across the six runs. Use only the matching tokenizer. Train and evaluate with experiments/regional_mlm.py. The model is a masked language model for geological text. It has no output calibrated as a probability of finding an REE deposit.

On Machine 2 the training script wrote the weights below C:\minerals-vietnam\GeoCorpus\nlp_experiments\mega_regional_dapt. Each run directory contains best_state.pt. The corresponding base configuration and vocabulary are under GeoCorpus\models\Canadian_DistilBERT. The model release script uses these original files, includes SHA-256 fingerprints, and can resume interrupted uploads. Download one .pt release asset and the shared tokenizer/configuration ZIP, extract the latter and load the checkpoint as follows.

```python
from transformers import AutoConfig, AutoModelForMaskedLM, AutoTokenizer
import torch

directory = "Canadian_DistilBERT_config"
tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True)
model = AutoModelForMaskedLM.from_config(AutoConfig.from_pretrained(directory, local_files_only=True))
selected = torch.load("AllRegions_balanced_seed42.pt", map_location="cpu", weights_only=True)
model.load_state_dict(selected["state_dict"], strict=True)
model.eval()
```
