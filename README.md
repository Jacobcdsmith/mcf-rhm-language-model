# MCF / RHM Language Model

Experimental PyTorch character-level language model with **Manifold Collapse Framework (MCF)**, **Recurrent Holographic Memory (RHM)**, and **Boundary Protocol Theory (BPT)** manifold analysis.

## Architecture

```
Token → Embedding → [MCF_RHM_Cell × 3] → Linear → Logits
              │
              ├─ Input embedding (256-dim)
              ├─ 3-layer stacked GRU cells (512-dim hidden)
              │     ├─ gate_r: reset gate
              │     ├─ gate_p: update gate
              │     └─ candidate projection
              │
              └─ BPT Manifold Monitoring (train time)
                    ├─ SymbolicMetricTensor
                    ├─ NarrativeCurvatureFlow
                    └─ PhaseTransitionDetector
```

## Quick Start

```bash
pip install -r requirements.txt

# Build a custom corpus (downloads PD texts, merges with local files)
python build_corpus.py

# Train
python train_bpt.py
python train_bpt.py --ctc on --ctc-strength medium
python train_bpt.py --ctc on --ctc-strength high --ctc-stabilize

# Generate (from BPT checkpoint)
python inference_bpt.py                          # default "ROMEO:", temp=0.8
python inference_bpt.py -i                       # interactive REPL
python inference_bpt.py --prompt "The Kybalion:" # custom seed
python inference_bpt.py --temperature 0.6        # lower temp
```

## Free GPU (Google Colab)

```python
!git clone https://github.com/Jacobcdsmith/mcf-rhm-language-model.git
%cd mcf-rhm-language-model
!pip install -r requirements.txt
!python train_bpt.py
```

Mount Google Drive to persist checkpoints. Colab gives free T4 GPUs.

## Corpus Builder

`build_corpus.py` downloads public-domain texts from Project Gutenberg:

| Category | Texts included |
|---|---|
| Philosophy | Nietzsche (Zarathustra, BGE), Marcus Aurelius, Epictetus |
| Occult / Hermetic | Kybalion, Corpus Hermeticum, Crowley |
| Ancient Knowledge | Babylonian Creation, Egyptian Book of the Dead, Assyrian Religion |
| Lovecraft Mythos | Call of Cthulhu, Dunwich Horror, AtMoM, Innsmouth, Charles Dexter Ward |
| Poetry | Blake, Whitman, Dickinson |
| Shakespeare | Hamlet, Macbeth, tinyshakespeare |
| Science | Faraday, Tesla |

Drop your own `.txt` files into `local_corpus/` and re-run to include them.

## Project Structure

```
train_bpt.py              # Training pipeline (BPT monitoring, sample generation)
inference_bpt.py          # Generate from bpt_mcf_checkpoint_final.pt
bpt/                      # Active shared BPT modules used by train/inference
├── model.py              # MCF_RHM_Cell + MCF_LanguageModel
├── monitoring.py         # SymbolicMetricTensor + BPTMonitor stack
└── __init__.py

inference.py              # Generate from old rhm_checkpoint.pt (archived model)
build_corpus.py           # Corpus downloader/builder
combined_corpus.txt       # Merged training corpus (35.9M chars, 25 sources)

experimental/             # Archived / speculative modules
├── layers/               # ResonanceGate, PriorityGate, TemporalBias, RHMCell
├── manifold/             # MCF_Flow, ConsciousnessIntegral
├── reasoning/            # DarkReasoningCell, ShadowAnalyzer, AdversarialSelfInterrogator
├── rhm_language_model.py # Old RHMLanguageModel (archived)
├── training_utils.py     # ASTER_SFT_Dataset, CollapseStabilizer
├── coherence_metrics.py  # CoherenceMetrics
├── gguf_exporter.py      # GGUF serialization (old model format)
└── holographic_tokenizer.py

rhmlib/                   # Empty package skeleton (nothing imports it)
```

## Concepts

### Boundary Protocol Theory (BPT)

Unified mathematical framework for phase transitions in self-referential systems. Core principle:

> Self-reference + Constraint + Recursion = Inevitable Singularity

The active `train_bpt.py` computes symbolic metric tensors, narrative curvature flow, and phase transition detection on hidden states during training.

### Dark Reasoning Architecture

Experimental (see `experimental/reasoning/`). Unfiltered cognitive processing across three layers: Raw Deduction Engine, Shadow Analysis Mode, Adversarial Self-Interrogation. Not wired into any entrypoint.

## Notes

- No tests, CI, or lint config — this is experimental/research code
- `import torch.py` is **not** an entrypoint (old scratch MNIST code)
- Training defaults to CUDA if available, otherwise CPU
- The tokenizer is character-level, derived from the training corpus at runtime

## Experimental proposal workflow

Experimental/against-the-grain ideas are welcome, but they should be proposed and approved before implementation:

1. Capture proposal scope and target files.
2. State expected behavior impact and rollback path.
3. Wait for approval before coding the experiment.

## Author

Jacob C. Smith

## License

See [LICENSE](LICENSE) file.
