//! A one-part prompt chunk's attention tiles and delta-rule chain (uncaptured: the host passes the stream's pointers).
const std = @import("std");
const cuda = @import("cuda");
const E = @import("cuda_engine.zig");
const geometry = @import("cuda_geometry.zig");
const Seg = @import("cuda_cache.zig").Seg;
const head_dim = geometry.head_dim;
const split = @import("cuda_prompt_split.zig");
const coop = @import("cuda_prompt_coop.zig");

/// Two 32-key slots of 256 dims beside eight warps' staged queries (hpattn_kernel<256, 8, 2, 2>).
pub const smem: u32 = 98304;
/// Volta sm_70 prompt attention dynamic shared memory (Qs + Ks + Vt = 64 KiB, well inside 96 KiB opt-in).
pub const volta_smem: u32 = 65536;
/// hpattn_p256_ids_kernel's page ids in shared memory past smem: 3 KiB, so the block stays within 99 KiB.
pub const page_ids: u32 = 768;
/// Query heads a block (the kernels' HPC) and rows a block (16 a warp, four warp rows; 8 a warp on Volta).
const hpc = 2;
const block_rows = 16 * (8 / hpc);
const volta_block_rows = 8 * (8 / hpc);

pub const Fns = struct { bf16: cuda.Function, fp8: cuda.Function, bf16_whole: cuda.Function, fp8_whole: cuda.Function, bf16_p256: cuda.Function, bf16_p256_ids: cuda.Function, chain: cuda.Function, split: split.Fns, coop: coop.Fns, volta: bool = false };

pub const symbols = struct {
    pub const bf16 = "_ZN20tf_prefill_attention13hpattn_kernelILi256ELi8ELi2ELi2EEEvPK13__nv_bfloat16S3_S3_PS1_iiiiifiPKixi";
    pub const fp8 = "_ZN20tf_prefill_attention14hpattn8_kernelILi256ELi8ELi2ELi2EEEvPK13__nv_bfloat16PKhS5_PKfS7_PS1_iiiiifiPKixi";
    pub const bf16_whole = "_ZN20tf_prefill_attention19hpattn_whole_kernelILi256ELi8ELi2ELi2EEEvPK13__nv_bfloat16S3_S3_PS1_iiiiifi";
    pub const fp8_whole = "_ZN20tf_prefill_attention20hpattn8_whole_kernelILi256ELi8ELi2ELi2EEEvPK13__nv_bfloat16PKhS5_PKfS7_PS1_iiiiifi";
    pub const bf16_p256 = "_ZN20tf_prefill_attention18hpattn_p256_kernelILi256ELi8ELi2ELi2EEEvPK13__nv_bfloat16S3_S3_PS1_iiiiifiPKixi";
    pub const bf16_p256_ids = "_ZN20tf_prefill_attention22hpattn_p256_ids_kernelILi256ELi8ELi2ELi2EEEvPK13__nv_bfloat16S3_S3_PS1_iiiiifiPKixi";
    pub const chain = "_ZN14tf_gdn_prefill12chain_kernelI13__nv_bfloat16S1_Li64ELi32EEEvPKT_S4_PKS1_PKfPKT0_S8_PfPS1_iii";
};
/// gdn_prefill.cu's value rows a block (two threads a row).
const chain_rows = 64;

pub fn resolve(attention: cuda.Module, gdn: cuda.Module, sms: usize) !Fns {
    const f: Fns = .{ .bf16 = try attention.function(symbols.bf16), .fp8 = try attention.function(symbols.fp8), .bf16_whole = try attention.function(symbols.bf16_whole), .fp8_whole = try attention.function(symbols.fp8_whole), .bf16_p256 = try attention.function(symbols.bf16_p256), .bf16_p256_ids = try attention.function(symbols.bf16_p256_ids), .chain = try gdn.function(symbols.chain), .split = try split.resolve(attention), .coop = try coop.resolve(attention, sms), .volta = false };
    try f.bf16.allowDynamicShared(smem);
    try f.fp8.allowDynamicShared(smem);
    try f.bf16_whole.allowDynamicShared(smem);
    try f.fp8_whole.allowDynamicShared(smem);
    try f.bf16_p256.allowDynamicShared(smem);
    try f.bf16_p256_ids.allowDynamicShared(smem + 4 * page_ids);
    return f;
}

/// Volta (sm_70): resolve only the BF16 prompt attention and GDN chain symbols within 96 KiB opt-in shared memory.
pub fn resolveVolta(attention: cuda.Module, gdn: cuda.Module) !Fns {
    var f: Fns = undefined;
    f.bf16 = try attention.function(symbols.bf16);
    f.bf16_whole = try attention.function(symbols.bf16_whole);
    f.bf16_p256 = try attention.function(symbols.bf16_p256);
    f.bf16_p256_ids = try attention.function(symbols.bf16_p256_ids);
    f.chain = try gdn.function(symbols.chain);
    f.volta = true;
    try f.bf16.allowDynamicShared(volta_smem);
    try f.bf16_whole.allowDynamicShared(volta_smem);
    try f.bf16_p256.allowDynamicShared(volta_smem);
    try f.bf16_p256_ids.allowDynamicShared(volta_smem + 4 * page_ids);
    return f;
}

fn arguments(e: *const E.Engine, sg: Seg, layer: usize, rows: usize, at: u64) cuda.Args {
    return argumentsInto(e, sg, layer, rows, at, e.y + at);
}

/// `arguments` with the rows written at `out`.
fn argumentsInto(e: *const E.Engine, sg: Seg, layer: usize, rows: usize, at: u64, out: u64) cuda.Args {
    const g = e.g;
    const kvh: u64 = g.kv_heads;
    const cap: u64 = @intCast(sg.cap);
    const paged = sg.pt != 0;
    const heads = kvh * (if (paged) @as(u64, @intCast(sg.ptok)) else cap); // rows of one layer's keys (or values): a slab's, or a page's
    const group = g.q_heads / g.kv_heads;
    var a: cuda.Args = .{};
    if (e.kv8) {
        const base = sg.kv + layer * 2 * heads * (head_dim + 4);
        const keys = base;
        const values = keys + heads * head_dim;
        const kscale = values + heads * head_dim;
        for ([_]u64{ e.qn + at, keys, values, kscale, kscale + heads * 4, out }) |v| a.add(v);
    } else {
        const base = sg.kv + layer * 2 * heads * head_dim * 2;
        for ([_]u64{ e.qn + at, base, base + heads * head_dim * 2, out }) |v| a.add(v);
    }
    for ([_]usize{ @intCast(sg.len), rows, g.q_heads, g.kv_heads, group }) |v| a.add(@as(c_int, @intCast(v)));
    a.add(@as(f32, 1.0 / 16.0));
    a.add(@as(c_int, @intCast(cap)));
    if (paged) {
        a.add(sg.pt);
        a.add(@as(i64, @intCast(sg.ps)));
        a.add(@as(c_int, if (p256(e, sg)) @intCast(pageIds(sg, rows)) else sg.ptok));
    }
    return a;
}

/// Whether a chunk takes hpattn_p256_kernel: bf16 pages of 256 positions.
fn p256(e: *const E.Engine, sg: Seg) bool {
    return sg.pt != 0 and !e.kv8 and sg.ptok == 256;
}

/// The page ids hpattn_p256_ids_kernel keeps in shared memory: every page the chunk reads; 0 past page_ids.
pub fn pageIds(sg: Seg, rows: usize) u32 {
    const pages = (@as(usize, @intCast(sg.len)) + rows + 255) / 256;
    return if (pages <= page_ids) @intCast(pages) else 0;
}

/// Attention layer `layer` into e.y: a chunk's queries (e.qn) over cache positions 0 .. len + row (rope wrote its own).
pub fn run(e: *E.Engine, layer: usize, rows: usize) !void {
    return runFrom(e, layer, 0, rows);
}

/// `run` for the chunk's rows from `from` to `end` only: each row's queries over its own keys, the same key tiles.
pub fn runFrom(e: *E.Engine, layer: usize, from: usize, end: usize) !void {
    const g = e.g;
    const group = g.q_heads / g.kv_heads;
    const rows = end - from;
    var sg = std.mem.bytesToValue(Seg, e.staged.bytes[E.Engine.segs_at..][0..@sizeOf(Seg)]);
    sg.len += @intCast(from); // row `from` is the first query: its keys end at len + from
    const paged = sg.pt != 0;
    var a = arguments(e, sg, layer, rows, from * g.q_heads * head_dim * 2);
    const ids = if (p256(e, sg)) pageIds(sg, rows) else 0;
    const br: usize = if (e.prompt_attn.volta) volta_block_rows else block_rows;
    const base_smem: u32 = if (e.prompt_attn.volta) volta_smem else smem;
    const cfg: cuda.Config = .{ .grid = .{ .x = @intCast((rows + br - 1) / br), .y = @intCast(g.kv_heads * (group / hpc)) }, .block = .{ .x = 256 }, .shared = base_smem + 4 * ids };
    // 256-position pages: the kernel with the page size a constant, page ids in shared memory if they fit
    const f = if (paged) (if (e.kv8) e.prompt_attn.fp8 else if (sg.ptok == 256) (if (ids > 0) e.prompt_attn.bf16_p256_ids else e.prompt_attn.bf16_p256) else e.prompt_attn.bf16) else (if (e.kv8) e.prompt_attn.fp8_whole else e.prompt_attn.bf16_whole);
    if (!e.prompt_attn.volta and coop.admits(e, sg, rows)) {
        const at = from * g.q_heads * head_dim * 2;
        try coop.run(e, sg, layer, rows, at, e.y + at);
        if (!coop.verifies()) return;
        // the tile kernel's rows into e.po, which a prompt chunk leaves unused, and every word compared
        var b = argumentsInto(e, sg, layer, rows, at, e.po);
        try cuda.launch.launch(f, cfg, e.stream, &b);
        return split.same(e, e.y + at, e.po, rows * g.q_heads * head_dim, layer, rows);
    }
    if (!e.prompt_attn.volta and split.admits(e, sg, rows)) {
        const at = from * g.q_heads * head_dim * 2;
        try split.run(e, sg, layer, rows, at, e.y + at);
        if (!split.verifies()) return;
        // the tile kernel's rows into e.pm, which a prompt chunk leaves unused, and every word compared
        var b = argumentsInto(e, sg, layer, rows, at, e.pm);
        try cuda.launch.launch(f, cfg, e.stream, &b);
        return split.same(e, e.y + at, e.pm, rows * g.q_heads * head_dim, layer, rows);
    }
    try cuda.launch.launch(f, cfg, e.stream, &a);
}

/// Linear layer `layer`'s delta rule: e.q, e.k, e.v, e.g_, e.beta into e.y, the stream's recurrence updated in place.
pub fn delta(e: *E.Engine, layer: usize, rows: usize) !void {
    const g = e.g;
    const sg = std.mem.bytesToValue(Seg, e.staged.bytes[E.Engine.segs_at..][0..@sizeOf(Seg)]);
    // a pool lane: its state table's entry; else layer's recurrence in the stream's block, as on main
    const state = if (e.prompt_states.len > 0) e.prompt_states[layer] else sg.rec + layer * g.v_heads * geometry.dk * geometry.dk * 4;
    const capture = e.checkpoint orelse return chain(e, 0, rows, state, state);
    if (capture.layers != layer or capture.prefix >= rows or layer >= g.deltas()) return error.InvalidCheckpoint;
    const buf = capture.state.ptr;
    const middle = buf + layer * g.recBytes();
    try chain(e, 0, capture.prefix, state, middle);
    try chain(e, capture.prefix, rows - capture.prefix, middle, state);
    const tail = buf + g.deltas() * g.recBytes() + layer * g.convBytes();
    const src = e.qkv + capture.prefix * g.convWidth() * 2 - g.convBytes();
    try e.d.check(e.d.api.cuMemcpyDtoDAsync_v2(tail, src, g.convBytes(), e.stream.handle), "cuMemcpyDtoDAsync");
    capture.layers += 1;
}

fn chain(e: *E.Engine, start: usize, rows: usize, state: u64, last: u64) !void {
    const g = e.g;
    const k = start * g.k_heads * geometry.dk * 2;
    const heads = start * g.v_heads;
    const v_off = heads * geometry.dk * 2;
    var a: cuda.Args = .{};
    for ([_]u64{ e.q + k, e.k + k, e.v + v_off, e.g_ + heads * 4, e.beta + heads * 2, state, last, e.y + v_off }) |v| a.add(v);
    for ([_]usize{ rows, g.k_heads, g.v_heads }) |v| a.add(@as(c_int, @intCast(v)));
    const cfg: cuda.Config = .{ .grid = .{ .x = @intCast(g.v_heads), .y = @intCast(geometry.dk / chain_rows) }, .block = .{ .x = 2 * chain_rows } };
    try cuda.launch.launch(e.prompt_attn.chain, cfg, e.stream, &a);
}

test "Qwen prompt layout: whole ABI omits page metadata and keeps original layer and head strides" {
    const t = std.testing;
    var e: E.Engine = undefined;
    e.g.q_heads = 24;
    e.g.kv_heads = 4;
    e.qn = 0x10000;
    e.y = 0x20000;
    for ([_]bool{ false, true }) |fp8| for ([_]bool{ false, true }) |paged| {
        e.kv8 = fp8;
        var sg = std.mem.zeroes(Seg);
        sg.kv = 0x400000;
        sg.cap = 65536;
        sg.len = 8191;
        sg.pt = if (paged) 0xdead0000 else 0;
        sg.ps = if (paged) 0x100000 else std.math.maxInt(u64);
        sg.ptok = if (paged) 48 else 0;
        for ([_]usize{ 0, 1, 15 }) |layer| for ([_]usize{ 1, 63, 64, 65, 2048 }) |rows| {
            const a = arguments(&e, sg, layer, rows, 0);
            const np: usize = if (fp8) 6 else 4;
            const heads: u64 = 4 * @as(u64, if (paged) 48 else 65536);
            const base = sg.kv + layer * 2 * heads * @as(u64, if (fp8) head_dim + 4 else head_dim * 2);
            try t.expectEqual(np + 7 + @as(usize, if (paged) 3 else 0), a.count);
            try t.expectEqual(e.qn, a.integer(0).?);
            try t.expectEqual(base, a.integer(1).?);
            try t.expectEqual(base + heads * head_dim * @as(u64, if (fp8) 1 else 2), a.integer(2).?);
            if (fp8) {
                try t.expectEqual(base + heads * head_dim * 2, a.integer(3).?);
                try t.expectEqual(base + heads * (head_dim * 2 + 4), a.integer(4).?);
            }
            try t.expectEqual(e.y, a.integer(np - 1).?);
            for ([_]usize{ 8191, rows, 24, 4, 6 }, 0..) |v, i| try t.expectEqual(v, a.integer(np + i).?);
            try t.expectEqual(@as(u32, @bitCast(@as(f32, 1.0 / 16.0))), a.integer(np + 5).?);
            try t.expectEqual(@as(u64, 65536), a.integer(np + 6).?);
            if (paged) {
                try t.expectEqual(sg.pt, a.integer(np + 7).?);
                try t.expectEqual(sg.ps, a.integer(np + 8).?);
                try t.expectEqual(@as(u64, 48), a.integer(np + 9).?);
            }
        };
    };
}

test "Qwen prompt layout: 256-position pages pass their page-id count while every id fits shared memory, else 0" {
    const t = std.testing;
    var e: E.Engine = undefined;
    e.g.q_heads = 24;
    e.g.kv_heads = 4;
    e.qn = 0x10000;
    e.y = 0x20000;
    var sg = std.mem.zeroes(Seg);
    sg.kv = 0x400000;
    sg.cap = 1 << 20;
    sg.pt = 0xdead0000;
    sg.ps = 0x100000;
    sg.ptok = 256;
    // filled positions (prefix + chunk) against the ids it passes: 768 pages of 256 is the shared table's ceiling
    for ([_][3]usize{ .{ 0, 1, 1 }, .{ 255, 1, 1 }, .{ 256, 1, 2 }, .{ 28672, 4096, 128 }, .{ 192512, 4096, 768 }, .{ 192513, 4096, 0 }, .{ 196608, 1, 0 } }) |c| {
        sg.len = @intCast(c[0]);
        for ([_]bool{ false, true }) |fp8| {
            e.kv8 = fp8;
            const a = arguments(&e, sg, 1, c[1], 0);
            const np: usize = if (fp8) 6 else 4;
            // fp8 pages take hpattn8_kernel, which takes the page size
            try t.expectEqual(@as(u64, if (fp8) 256 else c[2]), a.integer(np + 9).?);
        }
        try t.expectEqual(@as(u32, @intCast(c[2])), pageIds(sg, c[1]));
    }
}
