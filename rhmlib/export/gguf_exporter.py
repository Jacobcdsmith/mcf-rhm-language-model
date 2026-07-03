import re
import torch
import numpy as np


def export_to_gguf(model, output_path, export_precision="FP16"):
    try:
        from gguf import GGUFWriter
    except ImportError:
        raise ImportError("gguf package required. Install: pip install gguf")

    state_dict = model.state_dict()

    writer = GGUFWriter(output_path, arch="rhm")
    writer.add_name("Recursive Harmonic Manifold LM")
    writer.add_block_count(1)

    NAME_MAPPING = {
        r"rhm\.gate_r\.signal_proj\.(weight|bias)": r"blk.0.rhm_resonance.signal_proj.\1",
        r"rhm\.gate_r\.mag_encoder\.(\d+)\.(weight|bias)": r"blk.0.rhm_resonance.mag_encoder.\1.\2",
        r"rhm\.gate_r\.phase_encoder\.(\d+)\.(weight|bias)": r"blk.0.rhm_resonance.phase_encoder.\1.\2",
        r"rhm\.gate_r\.integration\.(\d+)\.(weight|bias)": r"blk.0.rhm_resonance.integration.\1.\2",
        r"rhm\.gate_r\.gate\.(\d+)\.(weight|bias)": r"blk.0.rhm_resonance.gate.\1.\2",
        r"rhm\.gate_r\.freq_filters": r"blk.0.rhm_resonance.freq_filters",

        r"rhm\.gate_p\.measurement_proj\.(weight|bias)": r"blk.0.rhm_priority.measurement.\1",
        r"rhm\.gate_p\.collapse_gate\.(\d+)\.(weight|bias)": r"blk.0.rhm_priority.collapse.\1.\2",
        r"rhm\.gate_p\.stress_proj\.(\d+)\.(weight|bias)": r"blk.0.rhm_priority.stress.\1.\2",

        r"rhm\.temporal_bias\.tau_network\.(\d+)\.(weight|bias)": r"blk.0.rhm_temporal.tau.\1.\2",
        r"rhm\.temporal_bias\.time_embed\.weight": r"blk.0.rhm_temporal.time_embed.weight",

        r"rhm\.candidate_proj\.(\d+)\.(weight|bias)": r"blk.0.rhm_candidate.\1.\2",

        r"mcf_flow\.embed_to_manifold\.(weight|bias)": r"blk.0.mcf.embed.\1",
        r"mcf_flow\.mean_curvature\.(\d+)\.(weight|bias)": r"blk.0.mcf.curvature.\1.\2",
        r"mcf_flow\.metric_tensor\.(weight|bias)": r"blk.0.mcf.metric.\1",

        r"consciousness\.subjective_measure\.(\d+)\.(weight|bias)": r"blk.0.consciousness.subjective_measure.\1.\2",
        r"consciousness\.integration_proj\.(weight|bias)": r"blk.0.consciousness.integration.\1",

        r"^projection_to_vocab\.weight$": "output.weight",
        r"^projection_to_vocab\.bias$": "output.bias",
        r"token_embedding\.weight": "token_embd.weight"
    }

    target_dtype = np.float16 if export_precision == "FP16" else np.float32

    for name, tensor in state_dict.items():
        data = tensor.detach().cpu().numpy().astype(target_dtype)
        gguf_name = name

        for pattern, replacement in NAME_MAPPING.items():
            if re.search(pattern, name):
                gguf_name = re.sub(pattern, replacement, name)
                break

        writer.add_tensor(gguf_name, data)

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    return output_path
