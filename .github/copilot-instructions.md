# Copilot instructions for `mcf-rhm-language-model`

## Build, test, and lint commands

This repository has no configured lint tooling or automated test suite (`pytest`, `unittest`, `ruff`, `flake8`, etc. are not wired in).

Primary runnable commands:

```bash
pip install -r requirements.txt
python build_corpus.py
python train_bpt.py
python inference_bpt.py
python inference_bpt.py -i
```

There is no single-test command because no test framework is configured.

## High-level architecture

The active training/inference path is the **BPT model**, centered on `train_bpt.py` and `inference_bpt.py`:

- `train_bpt.py` defines `MCF_RHM_Cell` and `MCF_LanguageModel` inline, trains a character-level model, and writes:
- `train_bpt.py` imports active model/monitoring components from `bpt/`, trains a character-level model, and writes:
  - `bpt_mcf_checkpoint.pt` (best validation checkpoint during training)
  - `bpt_mcf_checkpoint_final.pt` (final checkpoint)
- `inference_bpt.py` imports from `bpt/` and loads `bpt_mcf_checkpoint_final.pt` by default.
- Tokenization is character-level and derived from training text at runtime; checkpoint payload stores mappings in `stoi` / `itos`.

BPT metrics are integrated directly into training (not in a separate package):

- `BPTMonitor` wraps `NarrativeCurvatureFlow`, `SymbolicMetricTensor`, and `PhaseTransitionDetector`.
- Metrics logged each eval cycle include CI (`1/(1+val_loss)`), MC (`1/(1+train_loss)`), H-index, curvature, and phase-transition signal.

Data flow is file-based and script-driven:

- `build_corpus.py` downloads Project Gutenberg texts into `corpus_parts/`, merges them with `tinyshakespeare.txt` and optional `local_corpus/*.txt`, and writes `combined_corpus.txt`.
- `train_bpt.py` automatically uses `combined_corpus.txt` when present, otherwise falls back to `tinyshakespeare.txt`.

Legacy/archived path:

- `inference.py` + `experimental/rhm_language_model.py` target old `rhm_checkpoint.pt` format.
- `experimental/` contains speculative modules not imported by the active BPT entrypoints.
- `rhmlib/` is currently a skeleton package and not used by active scripts.

## Key conventions in this codebase

- **Active shared modules are in `bpt/`**: `train_bpt.py` and `inference_bpt.py` should import model/monitoring components from `bpt.model` and `bpt.monitoring` rather than re-defining them.
- **Checkpoint compatibility matters**: BPT checkpoint consumers expect keys like `model_state_dict`, `stoi`, `itos`, `vocab_size`, and `config`.
- **Current default workflow is BPT**: prefer `train_bpt.py` and `inference_bpt.py`; only touch `inference.py`/`experimental/` when explicitly working on legacy or archived functionality.
- **CTC experimentation is opt-in**: `train_bpt.py` keeps baseline behavior unless `--ctc on` is provided; keep new experimental controls default-off.
- **GPU fallback convention**: scripts use `torch.device("cuda" if torch.cuda.is_available() else "cpu")` and should preserve this behavior.
- **Experimental inspirations require approval-first proposals**: for speculative or against-the-grain ideas, document scope/impact/rollback and get approval before implementation.
