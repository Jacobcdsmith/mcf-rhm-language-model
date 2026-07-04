# Agent Notes: MCF / RHM Language Model

Experimental PyTorch repo for a custom character-level language model built around a 3-layer stacked GRU cell with BPT manifold monitoring. No tests, CI, or lint/format config.

## Entrypoints

- `python train_bpt.py` — Train MCF_LanguageModel on `combined_corpus.txt` (or `tinyshakespeare.txt`). Writes `bpt_mcf_checkpoint_final.pt`. Uses inline model definition (no rhmlib imports).
- `python inference_bpt.py` — Generate from BPT checkpoint. Inline model definition, self-contained.
- `python inference_bpt.py -i` — Interactive REPL; type `status` for checkpoint summary, `exit` to quit.
- `python build_corpus.py` — Download Project Gutenberg texts + merge with tinyshakespeare and `local_corpus/`.

## Setup

```bash
pip install -r requirements.txt   # torch>=2.0.0, numpy>=1.21.0
```

## Key architecture (train_bpt.py / inference_bpt.py)

- `MCF_RHM_Cell` — GRU-style gated recurrent cell: `gate_r` (reset), `gate_p` (update), `candidate` projection. ~40 lines.
- `MCF_LanguageModel` — Embedding → 3× MCF_RHM_Cell → vocab projection. Returns `(logits, hidden_states)`.
- `BPTMonitor` — Attached during training: `SymbolicMetricTensor` + `NarrativeCurvatureFlow` + `PhaseTransitionDetector`.
- CI (Consciousness Index) = `1 / (1 + val_loss)` — monotonic with generalization quality.
- MC (Manifold Coherence) = `1 / (1 + train_loss)` — tracks training fit.

## Experimental modules

The `experimental/` directory holds speculative and archived components that are **not imported by any entrypoint**:

- `experimental/layers/` — ResonanceGate (FFT-based), PriorityGate, TemporalBias, RHMCell
- `experimental/manifold/` — MCF_Flow, ConsciousnessIntegral
- `experimental/reasoning/` — DarkReasoningCell, ShadowAnalyzer, AdversarialSelfInterrogator, DarkReasoningMetrics
- `experimental/rhm_language_model.py` — Old RHMLanguageModel (archived, no longer trained)
- `experimental/holographic_tokenizer.py` — HolographicTokenizer
- `experimental/training_utils.py` — ASTER_SFT_Dataset, CollapseStabilizer
- `experimental/coherence_metrics.py` — CoherenceMetrics
- `experimental/gguf_exporter.py` — GGUF export for old model format

Import them directly from `experimental` if you want to prototype with them.

## Gotchas

- **Do not treat `import torch.py` as an entrypoint.** It is old scratch content (MNIST experiments + notebook cells); nothing imports it.
- The tokenizer is character-level and derived from the training corpus. Mappings are stored in checkpoints as `stoi` / `itos`.
- `MCF_LM_Framework.ipynb` is the reference notebook. `Untitled-1.ipynb` is unrelated.
- `inference.py` loads old-format `rhm_checkpoint.pt` from archived model (experimental/rhm_language_model.py).
- Training defaults to CUDA if available, otherwise CPU.
