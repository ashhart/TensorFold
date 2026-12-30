//! DeepSeek V4.1 on Metal: family-rooted package exposing attn_shape.zig and metal/.
const impl = @import("metal/metal.zig");

pub const attn_shape = @import("attn_shape.zig"); // prompt attention runs complete head pairs
pub const csa2_attn = @import("metal/csa2_attn.zig"); // the CSA2 prompt encoder that launches them
pub const csa2_sgmm = @import("metal/csa2_sgmm.zig");
pub const csa2_nax = @import("metal/csa2_nax.zig");

test {
    _ = @import("metal/target_logprob.zig");
    _ = @import("metal/target_launch.zig");
    _ = @import("metal/pick_mask.zig");
}

pub const host = impl.host;
pub const pipelines = impl.pipelines;
pub const glue = impl.glue;
pub const mv = impl.mv;
pub const mv_mma = impl.mv_mma;
pub const gate_fast = impl.gate_fast;
pub const weights = impl.weights;
pub const fsr = impl.fsr;
pub const ssd_macro = impl.ssd_macro;
pub const mapped = impl.mapped;
pub const model_weights = impl.model_weights;
pub const kv = impl.kv;
pub const pool = impl.pool;
pub const pool_bufs = impl.pool_bufs;
pub const rope = impl.rope;
pub const scratch = impl.scratch;
pub const ctx = impl.ctx;
pub const layer = impl.layer;
pub const attn = impl.attn;
pub const indexer = impl.indexer;
pub const segs = impl.segs;
pub const moe = impl.moe;
pub const forward = impl.forward;
pub const round_prof = impl.round_prof;
pub const prompt = impl.prompt;
pub const prompt_layer = impl.prompt_layer;
pub const prompt_scratch = impl.prompt_scratch;
pub const dspark = impl.dspark;
pub const dspark_plan = impl.dspark_plan;
pub const dspark_stage = impl.dspark_stage;
pub const dspark_weights = impl.dspark_weights;
pub const engram = impl.engram;
pub const engram_safetensors = impl.engram_safetensors;
pub const snapshots = impl.snapshots;
pub const picks = impl.picks;
pub const pick = impl.pick;
pub const target = impl.target;
pub const tree = impl.tree;
pub const early = impl.early;
pub const early_picks = impl.early_picks;
pub const markov = impl.markov;
pub const pass = impl.pass;
pub const serve = impl.serve;
pub const vision = impl.vision;
pub const vision_weights = impl.vision_weights;
pub const vision_tower = impl.vision_tower;
pub const vision_prep = impl.vision_prep;
pub const vision_rows = impl.vision_rows;
pub const vision_prepare = impl.vision_prepare;
pub const video_prepare = impl.video_prepare;
pub const boot = impl.boot;
pub const pocket = impl.pocket;
pub const calib = impl.calib;
pub const exl3_lane = impl.exl3_lane;
pub const exl3_exact_dense = impl.exl3_exact_dense;
pub const experts_exl3 = impl.experts_exl3;
pub const weights_exl3 = impl.weights_exl3;
pub const moe_exl3 = impl.moe_exl3;
pub const weights_tfq6 = impl.weights_tfq6;
pub const moe_tfq6 = impl.moe_tfq6;
pub const exl3_fixture = impl.exl3_fixture;
pub const tail_input = impl.tail_input;
pub const tail_target = impl.tail_target;

test {
    _ = impl;
    _ = attn_shape;
    _ = csa2_attn;
    _ = csa2_sgmm;
    _ = csa2_nax;
    _ = weights_tfq6;
    _ = moe_tfq6;
    _ = @import("metal/tfq6_arithmetic_test.zig");
    _ = @import("metal/prompt_chunk.zig");
}
