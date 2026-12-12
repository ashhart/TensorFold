//! The draft vocabulary borrows exact rows of the checkpoint's dense or affine language head.
const std = @import("std");
const cuda = @import("cuda");
const wt = @import("cuda_prompt_wt.zig");
const core = @import("core");
const projection = @import("cuda_projection.zig");
const environment = @import("sys").environment;

const name = "TF_FLASHNEXT_DRAFT_HEAD";

/// How a bf16 language head's draft rows are held; the order is the setting's accepted words.
pub const Mode = enum { bf16, affine4 };

/// What an unset or blank TF_FLASHNEXT_DRAFT_HEAD selects: the rows as 4-bit affine groups of 32.
pub const default_mode: Mode = .affine4;

/// The setting's text as its reader takes it: unset or blank is the default, anything malformed is refused by name.
fn parse(raw: ?[]const u8) !Mode {
    return @fromBackingInt(@intCast(try environment.value(u1, name, raw, @backingInt(default_mode))));
}

pub fn mode() !Mode {
    return @fromBackingInt(@intCast(try environment.read(u1, name, @backingInt(default_mode))));
}

pub fn draft(a: std.mem.Allocator, d: *cuda.Driver, store: *wt.Store, artifact: *const core.proposal_vocab.Artifact, role: Mode) !wt.Q4 {
    const ids = artifact.ids();
    const affine = role == .affine4;
    if (store.has("language_model.lm_head.trellis")) {
        const rows = try draftRowsExl3(a, store, ids);
        defer a.free(rows);
        if (affine) return quantized(a, d, rows, ids.len);
        return projection.dense(a, d, .{ .dtype = .bf16, .rank = 2, .shape = .{ ids.len, wt.dims, 1, 1, 1 }, .bytes = rows });
    }
    const tensor = try store.tensor("language_model.lm_head.weight");
    if (tensor.dtype == .bf16) {
        if (!tensor.is(.bf16, &.{ wt.vocab, wt.dims })) return error.UnexpectedTensor;
        var selected = try (core.proposal_rows.Source{ .identity = artifact.identity(), .storage = .bf16, .recipe = .qlinear_decode, .codes = .{ .bytes = tensor.bytes, .stride = wt.dims * 2 } }).extract(a, artifact, 1, std.math.maxInt(usize));
        defer selected.deinit();
        const rows = selected.codes;
        if (affine) return quantized(a, d, rows, ids.len);
        return projection.dense(a, d, .{ .dtype = .bf16, .rank = 2, .shape = .{ ids.len, wt.dims, 1, 1, 1 }, .bytes = rows });
    }
    if (tensor.dtype == .u32 and tensor.rank == 2 and tensor.dim(1) == wt.dims / 4) {
        const rows = try @import("cuda_tfq3.zig").draftRows8(a, store, ids);
        defer a.free(rows);
        if (affine) return quantized(a, d, rows, ids.len);
        return projection.dense(a, d, .{ .dtype = .bf16, .rank = 2, .shape = .{ ids.len, wt.dims, 1, 1, 1 }, .bytes = rows });
    }
    var buf: [120]u8 = undefined;
    const head = try wt.join3(a, store, &buf, "language_model.lm_head", "");
    defer a.free(head.w);
    defer a.free(head.s);
    defer a.free(head.b);
    const wrow = wt.dims / 2;
    const grow = wt.dims / 32 * 2;
    if (head.w.len != wt.vocab * wrow or head.s.len != wt.vocab * grow) return error.UnexpectedTensor;
    var selected = try (core.proposal_rows.Source{ .identity = artifact.identity(), .storage = .affine, .recipe = .qlinear_decode, .scale_dtype = .bf16, .bias_dtype = .bf16, .codes = .{ .bytes = head.w, .stride = wrow }, .scales = .{ .bytes = head.s, .stride = grow }, .biases = .{ .bytes = head.b, .stride = grow } }).extract(a, artifact, 1, std.math.maxInt(usize));
    defer selected.deinit();
    return wt.uploadQ4(a, d, selected.codes, selected.scales, selected.biases, ids.len, wt.dims / 8);
}

fn quantized(a: std.mem.Allocator, d: *cuda.Driver, rows: []const u8, n: usize) !wt.Q4 {
    const words = try a.alloc(u8, n * wt.dims / 2);
    defer a.free(words);
    const scales = try a.alloc(u8, n * wt.dims / 16);
    defer a.free(scales);
    const biases = try a.alloc(u8, scales.len);
    defer a.free(biases);
    for (0..n) |i| try @import("cuda_draft_affine.zig").row(rows[i * wt.dims * 2 ..][0 .. wt.dims * 2], words[i * wt.dims / 2 ..][0 .. wt.dims / 2], scales[i * wt.dims / 16 ..][0 .. wt.dims / 16], biases[i * wt.dims / 16 ..][0 .. wt.dims / 16]);
    return wt.uploadQ4(a, d, words, scales, biases, n, wt.dims / 8);
}

/// Shared prompt-chunk streams buffer on Head (max_segments == 1): saves 255.5 MiB/stream across C32/C64 lanes.
pub fn ensurePrefillStreams(h: anytype, driver: *const cuda.Driver, rows: usize) !u64 {
    const need = rows * wt.wide * 2;
    if (h.prefill_streams) |b| if (b.len >= need) return b.ptr;
    const fresh = try cuda.DeviceBuffer.alloc(driver, need);
    if (h.prefill_streams) |*old| old.free();
    h.prefill_streams = fresh;
    return fresh.ptr;
}

fn fwht128(v: *[128]f32) void {
    var step: usize = 1;
    while (step < 128) : (step <<= 1) {
        var i: usize = 0;
        while (i < 128) : (i += step * 2) {
            for (0..step) |j| {
                const x = v[i + j];
                const y = v[i + j + step];
                v[i + j] = x + y;
                v[i + j + step] = x - y;
            }
        }
    }
}

/// Dequantize one 128x128 (K-block x N-block) tile of an EXL3 matrix into `[128, 128]` f32 (`W[r, c]`).
fn decodeExl3Block128(
    w: core.exl3_format.Width,
    cb_lut: *const [65536]f32,
    placement: *const [256]core.exl3_format.Placement,
    trellis_bytes: []const u8,
    nt: usize,
    kb: usize,
    nb: usize,
    suh_block: []const f32,
    svh_block: []const f32,
    block: *[128 * 128]f32,
) void {
    const words_per_tile = w.tileWords();
    const tile_bytes = words_per_tile * 2;
    var tile_i16: [128]i16 = undefined;
    var states: [256]u32 = undefined;
    for (0..8) |tk_sub| {
        const tk = kb * 8 + tk_sub;
        for (0..8) |tn_sub| {
            const tn = nb * 8 + tn_sub;
            const off = (tk * nt + tn) * tile_bytes;
            const raw = trellis_bytes[off..][0..tile_bytes];
            for (0..words_per_tile) |wi| {
                tile_i16[wi] = std.mem.readInt(i16, raw[2 * wi ..][0..2], .little);
            }
            core.exl3_format.tileStates(w, tile_i16[0..words_per_tile], &states);
            for (0..256) |p| {
                const r = tk_sub * 16 + placement[p].row;
                const c = tn_sub * 16 + placement[p].col;
                block[r * 128 + c] = cb_lut[@intCast(states[p])];
            }
        }
    }
    const had_scale: f32 = 1.0 / 128.0; // (1/sqrt(128))^2 from H_K and H_N
    // Rotate along K (columns) and apply suh[r]
    var col_buf: [128]f32 = undefined;
    for (0..128) |c| {
        for (0..128) |r| col_buf[r] = block[r * 128 + c];
        fwht128(&col_buf);
        for (0..128) |r| block[r * 128 + c] = col_buf[r] * suh_block[r];
    }
    // Rotate along N (rows) and apply svh[c] * had_scale
    for (0..128) |r| {
        var row_ptr: *[128]f32 = block[r * 128 ..][0..128];
        fwht128(row_ptr);
        for (0..128) |c| row_ptr[c] *= svh_block[c] * had_scale;
    }
}

/// Dequantize selected proposal vocabulary rows (`ids`) from an EXL3 `lm_head` into contiguous BF16 bytes `[ids.len, dims]`.
fn draftRowsExl3(a: std.mem.Allocator, store: *wt.Store, ids: []const u32) ![]u8 {
    const prefix = "language_model.lm_head";
    const proj_load = @import("cuda_projection_load.zig");
    const cb_cuda = try proj_load.detectExl3Codebook(store, prefix);
    const cb: core.exl3_format.Codebook = switch (cb_cuda) {
        .inst3 => .inst3,
        .mcg => .mcg,
        .mul1 => .mul1,
    };
    const t = try store.tensor(prefix ++ ".trellis");
    const kt = wt.dims / 16;
    const nt = wt.vocab / 16;
    if (t.dtype != .i16 or t.rank != 3 or t.dim(0) != kt or t.dim(1) != nt or t.dim(2) % 8 != 0)
        return error.UnexpectedTensor;
    const halves = t.dim(2) / 8;
    if (halves < 2 or halves > 16 or t.bytes.len != kt * nt * halves * 16) return error.UnexpectedTensor;
    const trellis_copy = try a.dupe(u8, t.bytes);
    defer a.free(trellis_copy);

    const suh_f32 = try a.alloc(f32, wt.dims);
    defer a.free(suh_f32);
    const svh_f32 = try a.alloc(f32, wt.vocab);
    defer a.free(svh_f32);
    if (store.has(prefix ++ ".suh")) {
        const suh = try store.tensor(prefix ++ ".suh");
        if (suh.dtype != .f16 or suh.bytes.len != wt.dims * 2) return error.UnexpectedTensor;
        for (suh_f32, 0..) |*o, i| o.* = wt.promoteF16(std.mem.readInt(u16, suh.bytes[2 * i ..][0..2], .little));
    } else {
        const su = try store.tensor(prefix ++ ".su");
        const expanded = try a.alloc(u8, wt.dims * 2);
        defer a.free(expanded);
        try proj_load.expandSigns(su.bytes, expanded);
        for (suh_f32, 0..) |*o, i| o.* = wt.promoteF16(std.mem.readInt(u16, expanded[2 * i ..][0..2], .little));
    }
    if (store.has(prefix ++ ".svh")) {
        const svh = try store.tensor(prefix ++ ".svh");
        if (svh.dtype != .f16 or svh.bytes.len != wt.vocab * 2) return error.UnexpectedTensor;
        for (svh_f32, 0..) |*o, i| o.* = wt.promoteF16(std.mem.readInt(u16, svh.bytes[2 * i ..][0..2], .little));
    } else {
        const sv = try store.tensor(prefix ++ ".sv");
        const expanded = try a.alloc(u8, wt.vocab * 2);
        defer a.free(expanded);
        try proj_load.expandSigns(sv.bytes, expanded);
        for (svh_f32, 0..) |*o, i| o.* = wt.promoteF16(std.mem.readInt(u16, expanded[2 * i ..][0..2], .little));
    }

    // Group requested vocab ids by 128-col N-block so each needed block is decoded once.
    const n_blocks = wt.vocab / 128;
    const block_counts = try a.alloc(u32, n_blocks);
    defer a.free(block_counts);
    @memset(block_counts, 0);
    for (ids) |id| {
        if (id >= wt.vocab) return error.UnexpectedTensor;
        block_counts[id / 128] += 1;
    }
    const block_starts = try a.alloc(u32, n_blocks + 1);
    defer a.free(block_starts);
    var acc: u32 = 0;
    for (0..n_blocks) |b| {
        block_starts[b] = acc;
        acc += block_counts[b];
    }
    block_starts[n_blocks] = acc;
    const Entry = struct { out_idx: u32, col: u8 };
    const entries = try a.alloc(Entry, ids.len);
    defer a.free(entries);
    const cursor = try a.dupe(u32, block_starts[0..n_blocks]);
    defer a.free(cursor);
    for (ids, 0..) |id, idx| {
        const b = id / 128;
        const pos = cursor[b];
        cursor[b] = pos + 1;
        entries[pos] = .{ .out_idx = @intCast(idx), .col = @intCast(id % 128) };
    }

    const cb_lut = try a.create([65536]f32);
    defer a.destroy(cb_lut);
    for (0..65536) |s| cb_lut[s] = @floatCast(core.exl3_format.codebookValue(cb, @intCast(s)));
    var placement: [256]core.exl3_format.Placement = undefined;
    core.exl3_format.tilePlacement(&placement);

    const out = try a.alloc(u8, ids.len * wt.dims * 2);
    errdefer a.free(out);
    const w_fmt: core.exl3_format.Width = .{ .halves = @intCast(halves) };
    const k_blocks = wt.dims / 128;

    const Ctx = struct {
        w_fmt: core.exl3_format.Width,
        cb_lut: *const [65536]f32,
        placement: *const [256]core.exl3_format.Placement,
        trellis: []const u8,
        nt: usize,
        k_blocks: usize,
        n_blocks: usize,
        suh: []const f32,
        svh: []const f32,
        block_starts: []const u32,
        entries: []const Entry,
        out: []u8,
        next_nb: std.atomic.Value(usize),

        fn worker(ctx: *@This()) void {
            var block: [128 * 128]f32 = undefined;
            while (true) {
                const nb = ctx.next_nb.fetchAdd(1, .monotonic);
                if (nb >= ctx.n_blocks) break;
                const lo = ctx.block_starts[nb];
                const hi = ctx.block_starts[nb + 1];
                if (lo == hi) continue;
                const svh_b = ctx.svh[nb * 128 ..][0..128];
                for (0..ctx.k_blocks) |kb| {
                    decodeExl3Block128(
                        ctx.w_fmt,
                        ctx.cb_lut,
                        ctx.placement,
                        ctx.trellis,
                        ctx.nt,
                        kb,
                        nb,
                        ctx.suh[kb * 128 ..][0..128],
                        svh_b,
                        &block,
                    );
                    for (ctx.entries[lo..hi]) |ent| {
                        const row_off = (@as(usize, ent.out_idx) * wt.dims + kb * 128) * 2;
                        for (0..128) |r| {
                            const bf = wt.toBf16(block[r * 128 + ent.col]);
                            std.mem.writeInt(u16, ctx.out[row_off + r * 2 ..][0..2], bf, .little);
                        }
                    }
                }
            }
        }
    };

    var ctx: Ctx = .{
        .w_fmt = w_fmt,
        .cb_lut = cb_lut,
        .placement = &placement,
        .trellis = trellis_copy,
        .nt = nt,
        .k_blocks = k_blocks,
        .n_blocks = n_blocks,
        .suh = suh_f32,
        .svh = svh_f32,
        .block_starts = block_starts,
        .entries = entries,
        .out = out,
        .next_nb = .init(0),
    };
    const cpus = std.Thread.getCpuCount() catch 1;
    const workers_n = @min(@as(usize, 8), @max(@as(usize, 1), cpus));
    var threads: [8]?std.Thread = @splat(null);
    var spawned: usize = 0;
    for (1..workers_n) |wi| {
        threads[wi] = std.Thread.spawn(.{}, Ctx.worker, .{&ctx}) catch null;
        if (threads[wi] != null) spawned += 1;
    }
    Ctx.worker(&ctx);
    for (threads[1..workers_n]) |mt| if (mt) |th| th.join();
    return out;
}

test "EXL3 decodeExl3Block128 matches core.exl3_format.dequantize across a 128x128 mul1 block" {
    const a = std.testing.allocator;
    const w_fmt: core.exl3_format.Width = .{ .halves = 12 };
    const words = w_fmt.tileWords();
    const trellis_i16 = try a.alloc(i16, 64 * words);
    defer a.free(trellis_i16);
    for (trellis_i16, 0..) |*v, i| v.* = @bitCast(@as(u16, @truncate((i * 2654435761) ^ (i >> 3))));
    var suh_f16: [128]f16 = undefined;
    var svh_f16: [128]f16 = undefined;
    var suh_f32: [128]f32 = undefined;
    var svh_f32: [128]f32 = undefined;
    for (0..128) |i| {
        suh_f16[i] = @floatCast(if ((i & 1) == 0) @as(f32, 1.0) else -0.75);
        svh_f16[i] = @floatCast(if ((i & 2) == 0) @as(f32, 0.5) else -1.25);
        suh_f32[i] = @floatCast(suh_f16[i]);
        svh_f32[i] = @floatCast(svh_f16[i]);
    }
    const ref_out = try a.alloc(f64, 128 * 128);
    defer a.free(ref_out);
    const scratch = try a.alloc(f64, 2 * 128 * 128);
    defer a.free(scratch);
    core.exl3_format.dequantize(w_fmt, .mul1, trellis_i16, 8, 8, &suh_f16, &svh_f16, ref_out, scratch);

    const cb_lut = try a.create([65536]f32);
    defer a.destroy(cb_lut);
    for (0..65536) |s| cb_lut[s] = @floatCast(core.exl3_format.codebookValue(.mul1, @intCast(s)));
    var placement: [256]core.exl3_format.Placement = undefined;
    core.exl3_format.tilePlacement(&placement);
    var got: [128 * 128]f32 = undefined;
    decodeExl3Block128(w_fmt, cb_lut, &placement, std.mem.sliceAsBytes(trellis_i16), 8, 0, 0, &suh_f32, &svh_f32, &got);
    for (ref_out, got) |want, actual| {
        try std.testing.expectApproxEqAbs(@as(f32, @floatCast(want)), actual, 1e-4);
    }
}

test "unset and blank read affine4, the two words read as themselves, and other text is refused" {
    for ([_]?[]const u8{ null, "", " ", "\t", " \t\r\n" }) |raw| try std.testing.expectEqual(Mode.affine4, try parse(raw));
    try std.testing.expectEqual(Mode.bf16, try parse("bf16"));
    try std.testing.expectEqual(Mode.affine4, try parse("affine4"));
    for ([_][]const u8{ "BF16", "affine", "fp8", "1", "bf16 ", "checkpoint" }) |raw| try std.testing.expectError(error.InvalidEnvironment, parse(raw));
}
