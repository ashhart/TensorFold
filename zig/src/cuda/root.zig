//! TensorFold's CUDA runtime: the driver, cuBLASLt and NCCL through dlopen, our kernels and Triton's, no Python.

pub const sm120_test_override = @import("sm120_test_override.zig");
pub const abi = @import("abi.zig");
pub const Driver = @import("driver.zig").Driver;
pub const priority_copies = @import("priority_copies.zig");
pub const copy_source = @import("copy_source.zig");
pub const completion = @import("completion.zig");
pub const paging_test_device = if (@import("builtin").is_test) @import("paging_test_device.zig") else struct {};
pub const Error = @import("driver.zig").Error;
pub const Context = @import("context.zig").Context;
pub const DeviceBuffer = @import("memory.zig").DeviceBuffer;
pub const HostBuffer = @import("memory.zig").HostBuffer;
pub const memory = @import("memory.zig");
pub const download_stage = @import("download_stage.zig");
pub const prefill_attribution = @import("prefill_attribution.zig");
pub const memory_receipt = @import("memory_receipt.zig");
pub const setAllocationLimit = @import("memory.zig").setAllocationLimit;
pub const usage = @import("memory.zig").usage;
pub const Usage = @import("memory.zig").Usage;
pub const carveout = @import("carveout.zig");
pub const Carveout = carveout.Carveout;
pub const Stream = @import("stream.zig").Stream;
pub const Event = @import("stream.zig").Event;
pub const Module = @import("module.zig").Module;
pub const Function = @import("module.zig").Function;
pub const launch = @import("launch.zig");
pub const Args = launch.Args;
pub const Config = launch.Config;
pub const Dim3 = launch.Dim3;
pub const graph = @import("graph.zig");
pub const cublaslt = @import("cublaslt.zig");
pub const one_row = @import("one_row.zig");
pub const nccl = @import("nccl.zig");
pub const peer_fabric = @import("peer_fabric.zig");
pub const peer_fabric_roce = @import("peer_fabric_roce.zig");
pub const peer_fabric_nccl = @import("peer_fabric_nccl.zig");
pub const peer_fabric_policy = @import("peer_fabric_policy.zig");
pub const peer_fabric_deadline = @import("peer_fabric_deadline.zig");
pub const roce = @import("roce.zig");
pub const roce_bulk = @import("roce_bulk.zig");
pub const p2p_collective = @import("p2p_collective.zig");
pub const roce_pair_rule = @import("roce_pair_rule.zig");
pub const host_wait = @import("host_wait.zig");
pub const triton = @import("triton.zig");
pub const aot = @import("aot.zig");
pub const aot_pdl = @import("aot_pdl.zig");
pub const kernels = @import("kernels.zig");
pub const affine4_kernels = @import("affine4_kernels.zig");
pub const qmmf_shared = @import("qmmf_shared.zig");
pub const qmmf = @import("qmmf.zig");
pub const qmmf_part_bytes = @import("qmmf_part_bytes.zig");
pub const qmmf_group = @import("qmmf_group.zig");
pub const qmmf_half = @import("qmmf_half.zig");
pub const fp8 = @import("fp8.zig");
pub const mxfp8 = @import("mxfp8.zig");
pub const exlr8 = @import("exlr8.zig");
pub const experts_tile = @import("experts_tile.zig");
pub const nvfp4 = @import("nvfp4.zig");
pub const nvfp4_prefill = @import("nvfp4_prefill.zig");
pub const segments = @import("segments.zig");
pub const grouped = @import("grouped.zig");
pub const qlinear = @import("qlinear.zig");
pub const volta_affine = @import("volta_affine.zig");
pub const affine_chunks = @import("affine_chunks.zig");
pub const w4a8 = @import("w4a8.zig");
pub const norms = @import("norms.zig");
pub const embed_rows = @import("embed_rows.zig");
pub const nvfp4_round = @import("nvfp4_round.zig");
pub const route_rows = @import("route_rows.zig");
pub const vit = @import("vit.zig");
pub const tree_round = @import("tree_round.zig");
pub const act_rows = @import("act_rows.zig");
pub const kda = @import("kda.zig");
pub const gdn_prep = @import("gdn_prep.zig");
pub const qk_rows = @import("qk_rows.zig");
pub const experts = @import("experts.zig");
pub const pair_experts = @import("experts_pair.zig");
pub const affine_experts = @import("affine_experts.zig");
/// GPTQ int4 g128 routed experts and the dense head (fn_int4.cu): the packer and the launches.
pub const int4 = @import("int4.zig");
pub const utq = @import("utq.zig");
pub const utq_store = @import("utq_store.zig");
/// FITQ A8 CUDA kernels (fitq_*.cu): repack, producer, dense decode/prefill, fused producers, routed experts.
pub const fitq = @import("fitq.zig");
/// SiOQ v0.9.8 HI6 + 64B int8 LUT, uniform HI6, FWHT-128 quant, and ReSET nvfp4r decode kernels.
pub const sioq_hi6_lut64 = @import("sioq_hi6_lut64.zig");
/// SiOQ v0.9.8 HSQ4_GAUSS_G16 quant, cast, scale broadcast, and routed MoE kernels.
pub const sioq_hi6_lut64_ops = @import("sioq_hi6_lut64_ops.zig");
/// SiOQ v0.9.8 HSQ4_GAUSS_G16 blk128/rot and uniform HI6 CUDA launcher.
pub const sioq_hsq4_g16 = @import("sioq_hsq4_g16.zig");
pub const experts32 = @import("experts32.zig");
pub const experts_waves = @import("experts_waves.zig");
pub const sample = @import("sample.zig");
pub const step_graph = @import("step_graph.zig");
pub const rank_scatter = @import("rank_scatter.zig");
pub const relay_plan = @import("relay_plan.zig");
pub const tp_group = @import("tp_group.zig");
pub const tp_watch = @import("tp_watch.zig");
pub const rendezvous = @import("rendezvous.zig");
pub const startup_log = @import("startup_log.zig");
pub const startup_watch = @import("startup_watch.zig");
pub const p2p_report = @import("p2p_report.zig");
pub const ck = @import("ck.zig");
pub const modelopt = @import("modelopt.zig");
pub const tree_attention = @import("tree_attention.zig");
pub const block_attention = @import("block_attention.zig");
pub const sparse_attention = @import("sparse_attention.zig");
pub const topk_rows = @import("topk_rows.zig");
pub const sparse_index = @import("sparse_index.zig");
pub const sparse_rows = @import("sparse_rows.zig");
pub const sparse_pool = @import("sparse_pool.zig");
pub const window_attention = @import("window_attention.zig");
pub const window_vonly = @import("window_vonly.zig");
pub const moe_glue = @import("moe_glue.zig");
pub const mla = @import("mla.zig");
pub const dense_rows = @import("dense_rows.zig");
pub const eagle3 = @import("eagle3.zig");
pub const exl3 = @import("exl3.zig");
pub const exl3_experts = @import("exl3_experts.zig");
pub const exl3_upload = @import("exl3_upload.zig");
pub const exl3_candidate = @import("exl3_candidate.zig");
pub const exl3_grouped = @import("exl3_grouped.zig");
pub const tfq3_format = @import("tfq3_format.zig");
pub const tfq3 = @import("tfq3.zig");
pub const tfq3_tp = @import("tfq3_tp.zig");
pub const tfq3_groups = @import("tfq3_groups.zig");
pub const tfq4 = @import("tfq4.zig");
pub const tfq5 = @import("tfq5.zig");
pub const tfq5_prompt = @import("tfq5_moe_prompt.zig");
pub const tfq5_shared = @import("tfq5_moe_shared.zig");
pub const tfq6 = @import("tfq6.zig");
pub const tfq6_format = @import("tfq3_format.zig").tfq6;
pub const tfq6_moe_layout = @import("tfq3_format.zig").tfq6_moe_layout;
pub const ergo_kernels = @import("ergo_kernels.zig");
pub const ergo = @import("ergo.zig");

pub const arena = @import("arena.zig");
pub const pack = @import("pack.zig");
pub const graph_cache = @import("graph_cache.zig");
pub const keyed_graph = @import("keyed_graph.zig");
pub const round_attribution = @import("round_attribution.zig");

test {
    _ = one_row;
    _ = priority_copies;
    _ = nccl;
    _ = @import("p2p_nvml.zig");
    _ = @import("p2p_probe.zig");
    _ = @import("p2p_nccl_log_test.zig");
    _ = startup_log;
    _ = startup_watch;
    _ = @import("p2p_report_test.zig");
    _ = exl3_grouped;
    _ = kda;
    _ = gdn_train;
    _ = train_q4;
    _ = train_attn;
    _ = @import("memory.zig");
    _ = @import("host_wait.zig");
    _ = @import("memory_release_test.zig");
    _ = @import("download_stage_test.zig");
    _ = memory_receipt;
    _ = @import("grouped.zig");
    _ = @import("qlinear.zig");
    _ = @import("proposal_head_test.zig");
    _ = @import("norms.zig");
    _ = @import("embed_rows.zig");
    _ = @import("nvfp4_round.zig");
    _ = @import("route_rows.zig");
    _ = @import("vit.zig");
    _ = @import("tree_round.zig");
    _ = @import("act_rows.zig");
    _ = @import("eagle3.zig");
    _ = @import("gdn_prep.zig");
    _ = @import("qk_rows.zig");
    _ = @import("exl3_candidate.zig");
    _ = @import("experts.zig");
    _ = @import("experts_fact.zig");
    _ = @import("experts32.zig");
    _ = @import("experts_waves.zig");
    _ = int4;
    _ = @import("sample.zig");
    _ = @import("roce.zig");
    _ = @import("roce_bulk.zig");
    _ = @import("p2p_collective.zig");
    _ = @import("roce_nap.zig");
    _ = @import("roce_layout.zig");
    _ = @import("roce_pairs.zig");
    _ = @import("roce_pair_rule.zig");
    _ = @import("rank_scatter.zig");
    _ = @import("relay_plan.zig");
    _ = launch;
    _ = graph;
    _ = abi;
    _ = aot;
    _ = @import("aot_pdl_test.zig");
    _ = segments;
    _ = @import("qmmf.zig");
    _ = @import("qmmf_shared.zig");
    _ = @import("qmmf_group.zig");
    _ = @import("qmmf_half.zig");
    _ = @import("fp8.zig");
    _ = @import("mxfp8.zig");
    _ = carveout;
    _ = @import("nvfp4.zig");
    _ = @import("experts_tile.zig");
    _ = exl3;
    _ = exl3_experts;
    _ = exl3_upload;
    _ = tfq3_format;
    _ = tfq3;
    _ = tfq3_tp;
    _ = tfq4;
    _ = tfq5;
    _ = tfq5_prompt;
    _ = tfq5_shared;
    _ = tfq6;
    _ = ergo_kernels;
    _ = ergo;
    _ = @import("modelopt.zig");
    _ = @import("ck.zig");
    _ = @import("tp_watch.zig");
    _ = @import("rendezvous.zig");
    _ = @import("tp_line.zig");
    _ = @import("shared_test.zig");
    _ = @import("tree_attention.zig");
    _ = @import("block_attention.zig");
    _ = @import("sparse_attention.zig");
    _ = @import("topk_rows.zig");
    _ = @import("sparse_index.zig");
    _ = @import("sparse_rows.zig");
    _ = @import("sparse_pool.zig");
    _ = @import("window_attention.zig");
    _ = @import("window_vonly.zig");
    _ = @import("moe_glue.zig");
    _ = @import("mla.zig");
    _ = @import("dense_rows.zig");
}

pub const moe = @import("moe.zig");
test {
    _ = moe;
}

pub const experts3 = @import("experts3.zig");
test {
    _ = experts3;
}

pub const ggml = @import("ggml.zig");

pub const gdn_train = @import("gdn_train.zig");
pub const train_q4 = @import("train_q4.zig");
pub const train_attn = @import("train_attn.zig");

test {
    _ = tp_group;
    _ = arena;
    _ = pack;
    _ = graph_cache;
    _ = step_graph;
    _ = @import("graph_registry.zig");
    _ = @import("graph_cache_regression_test.zig");
    _ = @import("graph_cache_ranks_test.zig");
    _ = @import("graph_cache_shapes_test.zig");
    _ = @import("graph_cache_refresh_test.zig");
    _ = @import("graph_cache_retry_test.zig");
    _ = @import("keyed_graph_test.zig");
    _ = exl3.block.dense;
    _ = exl3.block.experts;
    _ = exl3.block.lin2;
    _ = exl3.block.x3gm;
}

test {
    _ = @import("context_health.zig");
}

test {
    _ = @import("graph_instantiate_failure_test.zig");
}
pub const qwen35_bf16_rows = @import("qwen35_bf16_rows.zig");

test {
    _ = @import("tfq3_lifecycle_test.zig");
    _ = @import("tfq3_prompt.zig");
}

test {
    _ = @import("prefill_attribution_test.zig");
    _ = volta_affine;
}
