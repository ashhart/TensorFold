//! Host tests for Qwen3.8-27B Metal Living Weights (`qwen27_memory`) layout validation and arch signatures.
const std = @import("std");
const living = @import("living");
const mem = living.memory;
const q27_mem = @import("qwen27_memory");

fn makeSpec() mem.ArchSpec {
    return .{
        .family = .qwen27,
        .hidden = 512,
        .num_layers = 4,
        .layer_lex = 1,
        .layer_sem = 2,
        .num_attn = 1,
        .kv_heads = 4,
        .head_dim = 256,
        .rotary_dim = 64,
        .rope_theta = 10_000_000.0,
        .num_rec = 3,
        .rec_heads = 48,
        .rec_rows = 128,
        .rec_cols = 128,
        .conv_elems = 3 * 10240,
    };
}

test "qwen27 living memory: raw state layout validation accepts exact geometry and rejects mismatches" {
    const a = std.testing.allocator;
    const arch = makeSpec();
    var raw = try mem.RawState.init(a, arch, 8);
    defer raw.deinit(a);
    try q27_mem.validateRawLayout(arch.num_rec, arch.recStateElems(), arch.conv_elems, arch.num_attn, arch.kv_heads, arch.head_dim, &raw, 8);

    // Planted controls: wrong len, wrong rec_state layer count, wrong kv_k count, wrong conv width.
    try std.testing.expectError(error.SnapshotLayout, q27_mem.validateRawLayout(arch.num_rec, arch.recStateElems(), arch.conv_elems, arch.num_attn, arch.kv_heads, arch.head_dim, &raw, 7));
    try std.testing.expectError(error.SnapshotLayout, q27_mem.validateRawLayout(arch.num_rec + 1, arch.recStateElems(), arch.conv_elems, arch.num_attn, arch.kv_heads, arch.head_dim, &raw, 8));
    try std.testing.expectError(error.SnapshotLayout, q27_mem.validateRawLayout(arch.num_rec, arch.recStateElems(), arch.conv_elems + 1, arch.num_attn, arch.kv_heads, arch.head_dim, &raw, 8));
    try std.testing.expectError(error.SnapshotLayout, q27_mem.validateRawLayout(arch.num_rec, arch.recStateElems(), arch.conv_elems, arch.num_attn + 1, arch.kv_heads, arch.head_dim, &raw, 8));
    try std.testing.expectError(error.SnapshotLayout, q27_mem.validateRawLayout(arch.num_rec, arch.recStateElems(), arch.conv_elems, arch.num_attn, arch.kv_heads + 1, arch.head_dim, &raw, 8));
}

test "qwen27 living memory: ArchSpec signature pins family and full Qwen3.8-27B geometry" {
    const a = std.testing.allocator;
    const s27 = mem.ArchSpec{
        .family = .qwen27,
        .hidden = 5120,
        .num_layers = 64,
        .layer_lex = 1,
        .layer_sem = 42,
        .num_attn = 16,
        .kv_heads = 4,
        .head_dim = 256,
        .rotary_dim = 64,
        .rope_theta = 10_000_000.0,
        .num_rec = 48,
        .rec_heads = 48,
        .rec_rows = 128,
        .rec_cols = 128,
        .conv_elems = 3 * 10240,
    };
    const sig = try s27.signature(a);
    defer a.free(sig);
    try std.testing.expect(std.mem.startsWith(u8, sig, "qwen27;h5120;l64;x1;s42;a16;kv4;hd256;r64;"));
    var altered = s27;
    altered.num_attn = 17;
    const sig2 = try altered.signature(a);
    defer a.free(sig2);
    try std.testing.expect(!std.mem.eql(u8, sig, sig2));
}
