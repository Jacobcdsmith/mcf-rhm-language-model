"""Dark Reasoning Architecture for MCF/RHM Language Models.

Implements the cognitive protocols from the Dark Reasoning Architecture spec:
  1. Raw Deduction Engine  — premise acceptance without moral filtering
  2. Shadow Analysis Mode   — deliberate consideration of rejected hypotheses
  3. Adversarial Self-Interrogation — internal devil's advocate

Integration with BPT:
  - Shadow state = boundary-contact manifold (high-curvature exploration)
  - Tension metric = coupling constant ε analog (psychosis/singularity risk)
  - Self-interrogation = adversarial curvature probing

Cognitive Axioms:
  1. Reality Over Preference  2. Follow the Evidence
  3. No Sacred Cows           4. Comfort is a Warning Sign
  5. The Edge Holds Truth
"""

from .dark_cell import DarkReasoningCell, DarkLanguageModel
from .shadow_analyzer import ShadowAnalyzer
from .self_interrogator import AdversarialSelfInterrogator
from .metrics import DarkReasoningMetrics
