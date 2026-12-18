#!/usr/bin/env python3
"""Streaming layer-by-layer Hessian-calibrated FP8 to EXL3 Metal converter for Ling-3.2-flash."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from tools.exl3_quant.convert_ling32_convert import convert
from tools.exl3_quant.convert_ling32_helpers import (
    DEFAULT_CAL_DIR,
    DEFAULT_EXL3_LIB,
    ShardedReader,
    _build_ling_tool_cal_rows,
    atomic_save_safetensors,
    build_calibration_tokens,
    clamped_swiglu,
    forward_kda_mps,
    forward_mla_mps,
    rms_norm,
    route_ling,
)

__all__ = [
    "DEFAULT_CAL_DIR",
    "DEFAULT_EXL3_LIB",
    "ShardedReader",
    "_build_ling_tool_cal_rows",
    "atomic_save_safetensors",
    "build_calibration_tokens",
    "clamped_swiglu",
    "convert",
    "forward_kda_mps",
    "forward_mla_mps",
    "main",
    "rms_norm",
    "route_ling",
]

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", required=True, help="Source FP8/BF16 Ling checkpoint dir")
    ap.add_argument("--output", required=True, help="Destination standalone EXL3 checkpoint dir")
    ap.add_argument("--exl3-lib", default=str(DEFAULT_EXL3_LIB), help="Path to libtf_exl3_quant.dylib")
    ap.add_argument("--cal-dir", default=str(DEFAULT_CAL_DIR), help="Directory with ExLlamaV3 standard_cal_data")
    ap.add_argument("--cal-rows", type=int, default=128, help="Calibration sequences (default: 128)")
    ap.add_argument("--cal-cols", type=int, default=512, help="Tokens per calibration sequence (default: 512)")
    ap.add_argument("--micro-batch", type=int, default=16, help="MPS micro-batch size for KDA/MLA")
    ap.add_argument("--batch-experts", type=int, default=16, help="Experts batched per Metal EXL3 gate+up call")
    ap.add_argument("--bits", type=float, default=4.0, help="EXL3 bits per weight (default: 4.0)")
    ap.add_argument("--high-bits", type=float, default=0.0, help="Higher EXL3 bits for layers >= --high-start (0 = uniform)")
    ap.add_argument("--high-start", type=int, default=64, help="First layer index for --high-bits (default: 64)")
    ap.add_argument("--tool-cal-frac", type=float, default=0.0, help="Fraction of calibration rows for Ling XML tool-calling trajectories (e.g. 0.25)")
    ap.add_argument("--codebook", default="mul1", choices=["mul1", "mcg", "inst3"], help="EXL3 codebook")
    ap.add_argument("--fast-sram", action="store_true", default=False, help="Use fast approximate SRAM Viterbi (default: exact TG-SRAM in v3)")
    ap.add_argument("--no-fast-sram", dest="fast_sram", action="store_false")
    ap.add_argument("--use-v3-batch", action="store_true", default=True, help="Use v3 PreparedHessian + concurrent batched MoE quantization")
    ap.add_argument("--no-v3-batch", dest="use_v3_batch", action="store_false")
    ap.add_argument("--per-group-g", action="store_true", default=False, help="Enable v3 per-group scale search")
    ap.add_argument("--intra-tile-weights", action="store_true", default=False, help="Enable v3 intra-tile Hessian weighting")
    ap.add_argument("--block-actorder", action="store_true", default=False, help="Enable v3 block activation ordering")
    ap.add_argument("--refine-pass", action="store_true", default=False, help="Enable v3 second-pass Viterbi refinement")
    ap.add_argument("--suh-alpha", type=float, default=0.0, help="Input scale damping exponent (0.0..0.5)")
    ap.add_argument("--workspace-mib", type=int, default=2048, help="Metal EXL3 quantizer workspace MiB (default: 2048)")
    ap.add_argument("--end-layer", type=int, default=0, help="Stop after layer < end_layer (0 = all layers)")
    ap.add_argument("--seed", type=int, default=0x5446_4558_4C33_0001)
    ap.add_argument("--cpu-cal", action="store_true", help="Force CPU calibration instead of MPS")
    ap.add_argument("--keep-cal-state", action="store_true", help="Keep _cal_state directory after completion")
    args = ap.parse_args()
    convert(args)


if __name__ == "__main__":
    main()
