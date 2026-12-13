//! The model-free kernels on a real GPU: every kernel resolves, and each launch matches its host reference.
const std = @import("std");

/// Flash Next's model-free side: its config, caches, window plan and mixers, on this module as `hip`.
pub fn flashnext() type {
    return flashnext_mod;
}
const flashnext_mod = @import("flashnext_kernel");
pub const cache = flashnext_mod.cache;
pub const kv_pages = flashnext_mod.kv_pages;
pub const gdn_replay = flashnext_mod.gdn_replay;
pub const forward = flashnext_mod.forward;
pub const mixers = flashnext_mod.mixers;
pub const model = flashnext_mod.model;

const hipmod = @import("root.zig");
pub const launches = hipmod.launches;
pub const Launcher = hipmod.Launcher;
pub const Runtime = hipmod.Runtime;
pub const Context = hipmod.Context;
pub const kernels = hipmod.kernels;
pub const raw = hipmod.raw;
pub const usage = hipmod.usage;
pub const ops = hipmod.ops;
pub const plan_ops = hipmod.plan_ops;
pub const counting = hipmod.counting;
pub const moe = hipmod.moe;
pub const moe_exl3 = hipmod.moe_exl3;
pub const collective = hipmod.collective;
pub const abi = hipmod.abi;
pub const runtime = hipmod.runtime;
pub const vmm = hipmod.vmm;
pub const Stream = hipmod.Stream;
pub const DeviceBuffer = hipmod.DeviceBuffer;
pub const HostBuffer = hipmod.HostBuffer;

test "the code objects load on this device and every kernel the launchers use resolves" {
    var r = try Runtime.open();
    defer r.close();
    var ctx = try Context.init(&r, 0);
    defer ctx.deinit();
    var arch_buffer: [256]u8 = undefined;
    const arch = try @import("device_arch.zig").query(&r, 0, &arch_buffer);
    try std.testing.expect(@import("caps.zig").compatible(kernels.arch, arch));
    var l = try Launcher.load(&r, .{ .products = .{ .gfx12 = true } }, kernels.images);
    defer l.unload();
}

test {
    _ = @import("kernel_tests/gdn.zig");
    _ = @import("kernel_tests/gdn_bits.zig");
    _ = @import("kernel_tests/gdn_plan.zig");
    _ = @import("kernel_tests/gdn_window.zig");
    _ = @import("kernel_tests/mamba.zig");
    _ = @import("kernel_tests/decode.zig");
    _ = @import("kernel_tests/route.zig");
    _ = @import("kernel_tests/tail_pin.zig");
    _ = @import("kernel_tests/chain.zig");
    _ = @import("kernel_tests/attention.zig");
    _ = @import("kernel_tests/attention_pin.zig");
    _ = @import("kernel_tests/plan_pin.zig");
    _ = @import("kernel_tests/attention_edge.zig");
    _ = @import("kernel_tests/stats.zig");
    _ = @import("kernel_tests/tap.zig");
    _ = @import("kernel_tests/draft.zig");
    _ = @import("kernel_tests/exl3.zig");
    _ = @import("kernel_tests/exl3_routed.zig");
    _ = @import("kernel_tests/exl3_serving.zig");
    _ = @import("kernel_tests/gdn_wy.zig");
    _ = @import("kernel_tests/flashnext_qsa_index.zig");
    _ = @import("kernel_tests/flashnext_qsa_prefill.zig");
    _ = @import("kernel_tests/flashnext_qsa_rope.zig");
    _ = @import("kernel_tests/flashnext_qsa_pair_rope.zig");
    _ = @import("kernel_tests/exl3_prefill.zig");
    _ = @import("kernel_tests/exl3_fp8.zig");
    _ = @import("kernel_tests/exl3_w4a8_test.zig");
    _ = @import("kernel_tests/exl3_w4a8_exact_test.zig");
    _ = @import("kernel_tests/exl3_w4a8_hc_wide_test.zig");
    _ = @import("kernel_tests/exl3_w4a8_ptw1_test.zig");
    _ = @import("kernel_tests/tfq6_wmma.zig");
    _ = @import("kernel_tests/dsv41.zig");
    _ = @import("kernel_tests/dsv41_route.zig");
    _ = @import("kernel_tests/ops.zig");
    _ = @import("kernel_tests/conv_split.zig");
    _ = @import("kernel_tests/dense.zig");
    _ = @import("kernel_tests/nvfp4.zig");
    _ = @import("kernel_tests/fp8.zig");
    _ = @import("kernel_tests/silu_fuse.zig");
    _ = @import("kernel_tests/argmax.zig");
    _ = @import("kernel_tests/embed.zig");
    _ = @import("kernel_tests/tp.zig");
    _ = @import("kernel_tests/affine/affine.zig");
    _ = @import("kernel_tests/affine/rows.zig");
    _ = @import("kernel_tests/affine/order.zig");
    _ = @import("kernel_tests/affine/item_few.zig");
    _ = @import("kernel_tests/affine/round.zig");
    _ = @import("kernel_tests/affine/items.zig");
    _ = @import("kernel_tests/affine/layout.zig");
    _ = @import("kernel_tests/affine/golden.zig");
    _ = @import("kernel_tests/graph_split.zig");
    _ = @import("kernel_tests/flashnext.zig");
    _ = @import("kernel_tests/flashnext_attn.zig");
    _ = @import("kernel_tests/flashnext_idx_select.zig");
    _ = @import("kernel_tests/flashnext_tree.zig");
    _ = @import("kernel_tests/flashnext_tree_bf16.zig");
    _ = @import("kernel_tests/moe_gate.zig");
    _ = @import("kernel_tests/moe_live.zig");
    _ = @import("kernel_tests/flashnext_sparse.zig");
    _ = @import("kernel_tests/flashnext_kv_pages.zig");
    _ = @import("kernel_tests/flashnext_decode_gdn.zig");
    _ = @import("kernel_tests/flashnext_decode_batch.zig");
    _ = @import("kernel_tests/nemotron/moe.zig");
    _ = @import("kernel_tests/nemotron/pick.zig");
    _ = @import("kernel_tests/nemotron/attention.zig");
    _ = @import("kernel_tests/nemotron/fixture.zig");
    _ = @import("kernel_tests/nemotron/fused.zig");
    _ = @import("kernel_tests/nemotron/window.zig");
    _ = @import("kernel_tests/nemotron/epilogue.zig");
}
