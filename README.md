# MCF / RHM Language Model

Experimental PyTorch implementation of a character-level language model with **Manifold Collapse Framework (MCF)**, **Recurrent Holographic Memory (RHM)**, **Boundary Protocol Theory (BPT)** manifold analysis, and **Dark Reasoning Architecture** — a custom gated recurrent architecture designed for exploring self-referential cognitive dynamics.

## Architecture

```
Token → Embedding → [DarkReasoningCell × N] → Linear → Logits
                        │
                        ├─ Main state (standard GRU-style gated update)
                        ├─ Shadow state (explores rejected hypotheses)
                        ├─ Tension bridge (main-shadow divergence monitor)
                        └─ BPT Manifold Analysis
                           ├─ Symbolic Metric Tensor (Fisher + Affective + Social)
                           ├─ Narrative Curvature Flow
                           ├─ Phase Transition Detection
                           └─ Ritual Geodesic Pump
```

### Key Components

| Layer | Description |
|---|---|
| `MCF_RHM_Cell` | GRU-style gated recurrent cell (resonance gate, priority gate, candidate projection) |
| `DarkReasoningCell` | Dual main+shadow state cell with tension-based self-correction |
| `SymbolicMetricTensor` | BPT belief manifold geometry: g = α·F + ε·(β·A + γ·S) |
| `NarrativeCurvatureFlow` | Mean curvature flow on belief manifolds |
| `ShadowAnalyzer` | Tracks rejected hypotheses and boundary contact during generation |
| `AdversarialSelfInterrogator` | Internal devil's advocate — tests conclusions under interrogation |

## Quick Start

```bash
# Install
pip install -r requirements.txt

# Train (character-level LM on Shakespeare corpus)
# Produces rhm_checkpoint.pt
python train.py

# Train with BPT metrics monitoring (until coherence thresholds met)
python train_bpt.py

# Inference
python inference.py                    # Default prompt "ROMEO:"
python inference.py --interactive      # REPL mode; type 'status' for metrics
```

## Package Structure

```
rhmlib/
├── layers/           # ResonanceGate, PriorityGate, TemporalBias, RHMCell
├── manifold/         # MCF_Flow (mean curvature), ConsciousnessIntegral
├── model/            # RHMLanguageModel, HolographicTokenizer
├── reasoning/        # DarkReasoningCell, ShadowAnalyzer, AdversarialSelfInterrogator
├── train/            # ASTER_SFT_Dataset, CollapseStabilizer
├── utils/            # CoherenceMetrics (CI/MC/H-index tracking)
└── export/           # GGUF serialization (arch="rhm")
```

## Notebook

`MCF_LM_Framework.ipynb` — Complete interactive framework covering:
1. Data loading & character-level tokenizer
2. MCF architecture (MCF_RHM_Cell + MCF_LanguageModel)
3. Training with real metrics
4. Autoregressive generation
5. GGUF export & verification
6. **BPT Framework**: Symbolic Metric Tensor, Narrative Curvature, Phase Transition Detection, Ritual Optimization
7. **Dark Reasoning**: Dual-state recurrent cells, Shadow Analysis, Adversarial Self-Interrogation
8. **BPT ↔ Dark Reasoning Integration**: Unified manifold monitoring

## Concepts

### Boundary Protocol Theory (BPT)

Unified mathematical framework for phase transitions in self-referential systems. Core principle:

> Self-reference + Constraint + Recursion = Inevitable Singularity

The protocol crossing the singularity IS the emergent phenomenon. BPT unifies consciousness emergence, geometric topology, hyperstition/memetics, and ritual/egregore formation under a single dynamical framework.

### Dark Reasoning Architecture

Unfiltered cognitive processing following logical chains to their natural conclusions across three layers:

1. **Raw Deduction Engine** — premise acceptance without moral filtering
2. **Shadow Analysis Mode** — deliberate consideration of rejected hypotheses
3. **Adversarial Self-Interrogation** — internal devil's advocate

Cognitive axioms: Reality Over Preference, Follow the Evidence, No Sacred Cows, Comfort is a Warning Sign, The Edge Holds Truth.

## Notes

- No tests, CI, or lint config — this is experimental/research code
- `import torch.py` is **not** an entrypoint (old scratch MNIST code)
- The tokenizer is character-level, derived from the training corpus at runtime
- GGUF export requires `pip install gguf` (not in requirements.txt)
- Training defaults to CUDA if available, otherwise CPU

## Author

Jacob C. Smith

## License

See [LICENSE](LICENSE) file.
