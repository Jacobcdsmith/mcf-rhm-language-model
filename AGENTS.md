# Agent Notes: MCF / RHM Language Model

Experimental PyTorch repo for a custom character-level language model built around a gated recurrent cell (RHM) and manifold-flow modules (MCF). No tests, CI, or lint/format config.

## Entrypoints

- `python train.py` — Train on `tinyshakespeare.txt`, writes `rhm_checkpoint.pt`.
- `python inference.py` — Generate from `rhm_checkpoint.pt` with the default prompt `"ROMEO:"`.
- `python inference.py --interactive` — REPL; type `status` for checkpoint summary, `exit` to quit.

## Setup

```bash
pip install -r requirements.txt   # torch>=2.0.0, numpy>=1.21.0
```

GGUF export also needs `pip install gguf` (not in `requirements.txt`).

## Key architecture

- `rhmlib/model/rhm_language_model.py` — `RHMLanguageModel`: token embedding → `RHMCell` → `MCF_Flow` → `ConsciousnessIntegral` → vocab projection.
- `rhmlib/layers/rhm_cell.py` — `RHMCell`: GRU-style recurrent cell (`gate_r` reset, `gate_p` update, candidate projection, temporal bias).
- `rhmlib/manifold/` — `MCF_Flow` and `ConsciousnessIntegral` compute manifold coherence / consciousness-index metrics.
- `rhmlib/train/aster.py` — `ASTER_SFT_Dataset`, `CollapseStabilizer`, `train_epoch`.
- `rhmlib/utils/metrics.py` — `CoherenceMetrics` tracks CI/MC/H-index and reports QCET thresholds.
- `rhmlib/export/gguf_exporter.py` — `export_to_gguf()` for serializing to `arch="rhm"` GGUF.

## Gotchas

- **Do not treat `import torch.py` as an entrypoint.** The filename contains spaces and the file is old scratch content (MNIST experiments + notebook cells); nothing imports it.
- The tokenizer is character-level and derived from the training corpus. Mappings are stored inside `rhm_checkpoint.pt` as `char_to_idx` / `idx_to_char`; inference will fail without them.
- `MCF_LM_Framework.ipynb` is the real/revised language-model notebook. `Untitled-1.ipynb` is an unrelated consciousness-theory companion.
- `mcf_lm_v1.gguf` is a pre-exported model artifact; the live training pipeline writes `rhm_checkpoint.pt`.
- Training defaults to CUDA if available, otherwise CPU.
