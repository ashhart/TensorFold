//! DFlash2's checkpoint onto the device: the config checked, linears tiled for glm_mm, scratch carved from one buffer.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const mm = @import("cuda_mm.zig");
const q4 = @import("cuda_q4.zig");
const quant = @import("cuda_quant.zig");
const taps_mod = @import("cuda_taps.zig");
const df = @import("dflash.zig");
const FF = df.FF;
const Drafter = df.Drafter;

const Ent = struct { off: u64, n: u64 };

const Loader = struct {
    gpa: std.mem.Allocator,
    io: std.Io,
    file: std.Io.File,
    ents: *const std.StringHashMap(Ent),
    buf: std.ArrayList(u8) = .empty,
    sub: std.ArrayList(u16) = .empty, // a rank's share of a split linear
    w: *cuda.DeviceBuffer,
    tmp: *cuda.DeviceBuffer,
    mk: *const mm.Kernels,
    qk: *const quant.Kernels,
    pk: *const q4.Kernels,
    qraw: *cuda.DeviceBuffer, // a 4-bit linear's MLX words, scales and biases before tiling
    bits: u8,
    stream: cuda.Stream,
    at: u64 = 0,

    fn take(l: *Loader, n: u64) !u64 {
        if (l.at + n > l.w.len) return error.DrafterLayout; // the size estimate is short: never write past it
        const p = l.at;
        l.at += std.mem.alignForward(u64, n, 256);
        return l.w.ptr + p;
    }

    fn read(l: *Loader, name: []const u8, want: u64) ![]u8 {
        const e = l.ents.get(name) orelse {
            std.log.err("dflash2: no {s} in the drafter's checkpoint", .{name});
            return error.DrafterTensorMissing;
        };
        if (e.n != want) {
            std.log.err("dflash2: {s} holds {d} bytes, not {d}", .{ name, e.n, want });
            return error.DrafterTensorShape;
        }
        try l.buf.resize(l.gpa, e.n);
        if (try l.file.readPositionalAll(l.io, l.buf.items, e.off) != e.n) return error.BadDrafterHeader;
        return l.buf.items;
    }

    /// A small bf16 tensor as stored.
    fn raw(l: *Loader, name: []const u8, n: u64) !u64 {
        const p = try l.take(n);
        try l.w.upload(p - l.w.ptr, try l.read(name, n));
        return p;
    }

    /// `names` stacked as linear(), at the drafter's bits: quantize4 then q4's tiling, or glm_mm's.
    fn linear(l: *Loader, names: []const []const u8, rows: []const usize, kk: usize, part: ?[4]usize) !df.Lin {
        if (l.bits == 0) return .{ .bf16 = try l.linearB(names, rows, kk, part) };
        const n = try l.stack(names, rows, kk, part);
        const k = if (part) |p| p[3] else kk;
        const sz = q4.bytes(n, k);
        const words = l.qraw.ptr;
        const scales = words + std.mem.alignForward(u64, n * k / 2, 256);
        const biases = scales + std.mem.alignForward(u64, n * k / 32, 256);
        try quant.q4(l.qk, l.stream, l.tmp.ptr, n, k, words, scales, biases);
        const q: q4.Q4 = .{ .w = try l.take(sz[0]), .s = try l.take(sz[1]), .b = try l.take(sz[2]), .n = n, .k = k, .npad = q4.npadOf(n) };
        try q4.pack(l.pk, l.stream, words, scales, biases, q);
        try l.stream.synchronize(); // tmp and raw are reused by the next linear
        return .{ .q4 = q };
    }

    /// Rows row0.. (rn of each tensor's `rows`) and columns col0.. (cn of `kk`) of `names`, stacked and tiled bf16.
    fn linearB(l: *Loader, names: []const []const u8, rows: []const usize, kk: usize, part: ?[4]usize) !mm.Tiled {
        const n = try l.stack(names, rows, kk, part);
        const cn = if (part) |p| p[3] else kk;
        const dst = try l.take(n * cn * 2);
        try mm.tile(l.mk, l.stream, l.tmp.ptr, dst, n, cn);
        try l.stream.synchronize(); // tmp is reused by the next linear
        return .{ .w = dst, .n = n, .k = cn };
    }

    /// `names` (their `rows` rows of `kk`, or `part`'s rows and columns) stacked bf16 into tmp; the rows.
    fn stack(l: *Loader, names: []const []const u8, rows: []const usize, kk: usize, part: ?[4]usize) !usize {
        const p: [4]usize = part orelse .{ 0, 0, 0, kk };
        const cn = p[3];
        var n: usize = 0;
        var r0: usize = 0;
        for (names, rows) |name, r| {
            const rn = if (part != null and p[1] > 0) p[1] else r;
            const src: []const u16 = @alignCast(std.mem.bytesAsSlice(u16, try l.read(name, r * kk * 2)));
            if (part == null) {
                try l.tmp.upload(r0 * kk * 2, std.mem.sliceAsBytes(src));
            } else {
                if (p[0] + rn > r or p[2] + cn > kk) return error.DrafterTensorShape;
                try l.sub.resize(l.gpa, rn * cn);
                for (0..rn) |i| @memcpy(l.sub.items[i * cn ..][0..cn], src[(p[0] + i) * kk + p[2] ..][0..cn]);
                try l.tmp.upload(r0 * cn * 2, std.mem.sliceAsBytes(l.sub.items));
            }
            r0 += rn;
            n += rn;
        }
        return n;
    }
};

/// The drafter's tensors from `json`, a header of `data_len` data bytes: core's checks, then every tensor BF16.
fn addEntries(arena: std.mem.Allocator, json: []const u8, data_len: u64, ents: *std.StringHashMap(Ent)) !void {
    const names = try core.safetensors.parseHeader(arena, json, std.math.cast(usize, data_len) orelse return error.BadDrafterHeader);
    for (names.keys(), names.values()) |name, e| {
        if (e.dtype != .bf16) return error.DrafterNotBf16;
        try ents.put(name, .{ .off = 8 + json.len + e.begin, .n = e.end - e.begin });
    }
}

fn layerName(b: *[96]u8, li: usize, s: []const u8) ![]const u8 {
    return std.fmt.bufPrint(b, "layers.{d}.{s}", .{ li, s });
}

/// The drafter from `dir` (config.json and model.safetensors, bf16) for rank `rank` of `world`, on engine `e`.
pub fn load(gpa: std.mem.Allocator, io: std.Io, e: anytype, dir: []const u8, rank: usize, world: usize, bits: u8) !*Drafter {
    if (bits != 0 and bits != 4) return error.BadDrafterBits;
    if (e.w.config.vocab < df.VOCAB) return error.TargetVocab;
    const shape: df.Shape = if (e.w.config.loop.body > 0) df.loop else df.flash;
    const D = shape.d;
    const KVW = shape.kvw;
    try checkConfig(gpa, io, dir, shape);
    if (e.c.vocab != df.VOCAB) return error.DrafterConfigUnexpected; // MASK and drafts embed via the target's table
    const checkpoint_digest = try core.checkpoint_identity.fullIdentity(gpa, io, dir);
    const d = e.d;
    const head = e.w.draftHead() orelse return error.DrafterNeedsDraftHead;
    const path = try std.fs.path.join(gpa, &.{ dir, "model.safetensors" });
    defer gpa.free(path);
    const file = try std.Io.Dir.cwd().openFile(io, path, .{});
    defer file.close(io);
    const size = try file.length(io);
    var lenb: [8]u8 = undefined;
    if (size < 8 or try file.readPositionalAll(io, &lenb, 0) != 8) return error.BadDrafterHeader;
    const hlen = core.safetensors.headerSize(std.mem.readInt(u64, &lenb, .little), size) catch return error.BadDrafterHeader;
    if (hlen > 1 << 20) return error.BadDrafterHeader;
    var names: std.heap.ArenaAllocator = .init(gpa);
    defer names.deinit();
    const text = try names.allocator().alloc(u8, hlen);
    if (try file.readPositionalAll(io, text, 8) != hlen) return error.BadDrafterHeader;
    var ents = std.StringHashMap(Ent).init(gpa);
    defer ents.deinit();
    try addEntries(names.allocator(), text, size - 8 - hlen, &ents);
    const mlp = df.mlpSplit(world, e.settings.draftWide()); // the MLP split across the ranks, or whole
    const split = mlp.split;
    const ff = mlp.ff;
    const small: u64 = 6 * D * 2 + 2 * shape.hd * 2 + 2 * 2 * 2 * D * 2 + 16 * 256;
    const per: u64 = if (bits == 4) 1 else 4; // quarter-bytes a weight: 4 bits (plus scales and biases below) or bf16
    const lin_elems: u64 = shape.qkv() * D + 2 * KVW * D + D * D + 2 * ff * D + 2 * shape.dyn() * D + 5 * D * D / df.LAYERS;
    const total: u64 = df.LAYERS * (lin_elems * per / 2 + lin_elems / 16 + D * ff * 2 + small + 32 * 256) + df.RANK * D * 2 + 2 * D * 2 + 64 * 256;
    var wbuf = try cuda.DeviceBuffer.alloc(d, total);
    errdefer wbuf.free();
    var tmp = try cuda.DeviceBuffer.alloc(d, shape.largest(FF) * 2); // the largest linear as stored
    defer tmp.free();
    var raw = try cuda.DeviceBuffer.alloc(d, df.rawBytes(shape, bits, world, e.settings.draftWide()));
    defer raw.free();
    var module = try cuda.Module.load(d, if (shape.streams == 1) cuda.kernels.glm_loop_dflash else cuda.kernels.glm_dflash);
    errdefer module.unload();
    var l: Loader = .{ .gpa = gpa, .io = io, .file = file, .ents = &ents, .w = &wbuf, .tmp = &tmp, .mk = &e.m.mm, .qk = &e.m.quant, .pk = &e.m.q4, .qraw = &raw, .bits = bits, .stream = e.stream };
    defer {
        l.buf.deinit(gpa);
        l.sub.deinit(gpa);
    }
    const dr = try gpa.create(Drafter);
    errdefer gpa.destroy(dr);
    dr.* = .{ .checkpoint_digest = checkpoint_digest, .bits = bits, .shape = shape, .tap_row = shape.tapRow(), .gpa = gpa, .d = d, .module = module, .k = try df.Kernels.load(module), .weights = wbuf, .split = split, .ff = ff, .rank = rank, .world = world, .tap_rows = df.tapRows(e.bp.rows) };
    defer @import("cuda_load_owner.zig").drain(e.stream, d);
    var nb: [4][96]u8 = undefined;
    for (&dr.layers, 0..) |*lw, i| {
        lw.in_norm = try l.raw(try layerName(&nb[0], i, "input_layernorm.weight"), D * 2);
        lw.post_norm = try l.raw(try layerName(&nb[0], i, "post_attention_layernorm.weight"), D * 2);
        lw.qn = try l.raw(try layerName(&nb[0], i, "self_attn.q_norm.weight"), shape.hd * 2);
        lw.kn = try l.raw(try layerName(&nb[0], i, "self_attn.k_norm.weight"), shape.hd * 2);
        lw.a_base = try l.raw(try layerName(&nb[0], i, "attention_conv.base_kernel"), 2 * 2 * D * 2);
        lw.m_base = try l.raw(try layerName(&nb[0], i, "mlp_conv.base_kernel"), 2 * 2 * D * 2);
        const q = try layerName(&nb[1], i, "self_attn.q_proj.weight");
        const kq = try layerName(&nb[2], i, "self_attn.k_proj.weight");
        const v = try layerName(&nb[3], i, "self_attn.v_proj.weight");
        lw.qkv = try l.linear(&.{ q, kq, v }, &.{ D, KVW, KVW }, D, null);
        lw.kv = try l.linear(&.{ kq, v }, &.{ KVW, KVW }, D, null);
        lw.o = try l.linear(&.{try layerName(&nb[1], i, "self_attn.o_proj.weight")}, &.{D}, D, null);
        const gate = try layerName(&nb[1], i, "mlp.gate_proj.weight");
        const up = try layerName(&nb[2], i, "mlp.up_proj.weight");
        const down = try layerName(&nb[3], i, "mlp.down_proj.weight");
        if (split) { // this rank's share of the MLP width: gate and up rows, down columns, at rank * ff
            lw.gu = try l.linear(&.{ gate, up }, &.{ FF, FF }, D, .{ rank * ff, ff, 0, D });
            lw.down = try l.linearB(&.{down}, &.{D}, FF, .{ 0, 0, rank * ff, ff });
        } else {
            lw.gu = try l.linear(&.{ gate, up }, &.{ FF, FF }, D, null);
            lw.down = try l.linearB(&.{down}, &.{D}, FF, null);
        }
        lw.a_proj = try l.linear(&.{try layerName(&nb[1], i, "attention_conv.kernel_projection.weight")}, &.{shape.dyn()}, D, null);
        lw.m_proj = try l.linear(&.{try layerName(&nb[1], i, "mlp_conv.kernel_projection.weight")}, &.{shape.dyn()}, D, null);
    }
    dr.fc = try l.linear(&.{"fc.weight"}, &.{D}, 5 * D, null);
    dr.hproj = try l.linearB(&.{"candidate_selector.hidden_projection.weight"}, &.{df.RANK}, D, null);
    dr.hnorm = try l.raw("hidden_norm.weight", D * 2);
    dr.norm = try l.raw("norm.weight", D * 2);
    if (l.at > total) return error.DrafterLayout;
    var tail: Tail = .{ .loader = &l, .head_n = head.outputs() };
    const candidates = @import("dflash_candidates.zig").Layout.init(world, df.MAX_M, df.CW);
    try @import("dflash_load_owner.zig").acquire(gpa, dr, &tail, Tail, .{ .book = df.VOCAB * df.RANK, .ctx = df.MAX_CTX, .cand = candidates.host, .hidden = df.MAX_M * df.RANK });
    dr.log = try @import("sys").environment.read(u64, "TF_GLM_DFLASH2_LOG", dr.log);
    dr.knobs = try @import("dflash_draw.zig").Knobs.read();
    const kn = dr.knobs;
    std.log.info("dflash2: TF_GLM_DRAFT_NOISE={d} TF_GLM_DRAFT_EDGE={d} TF_GLM_DRAFT_BETA={?d} TF_GLM_DRAFT_CUTS={any}", .{ kn.noise, kn.edge, kn.beta, kn.cuts[0..kn.n_cuts] });
    if (std.c.getenv("TF_GLM_DFLASH2_PROF") != null) dr.prof = io;
    std.log.info("dflash2: drafter from {s}, linears at {d} bits, {d:.2} GiB on the device", .{ dir, if (bits == 0) 16 else bits, @as(f64, @floatFromInt(l.at)) / (1 << 30) });
    return dr;
}

const Tail = struct {
    loader: *Loader,
    head_n: usize,

    pub fn readBook(t: *Tail, i: usize, dst: []u16) !void {
        const name = if (i == 0) "candidate_selector.predecessor_codebook" else "candidate_selector.successor_codebook";
        @memcpy(std.mem.sliceAsBytes(dst), try t.loader.read(name, dst.len * 2));
    }

    pub fn scratch(t: *Tail, dr: *Drafter) !void {
        try carve(dr, t.loader.w.d, t.head_n);
    }

    pub fn freeScratch(_: *Tail, dr: *Drafter) void {
        dr.scratch.free();
    }
};

/// The drafter's scratch, every field one carved piece of one buffer.
fn carve(dr: *Drafter, d: *const cuda.Driver, head_n: usize) !void {
    const D: u64 = dr.shape.d;
    const KVW: u64 = dr.shape.kvw;
    const M: u64 = df.MAX_M;
    const C: u64 = df.MAX_CTX;
    const chunks: u64 = (head_n + 4095) / 4096;
    var part: u64 = 16;
    for (dr.layers) |l| {
        for ([_]df.Lin{ l.qkv, l.kv, l.o, l.gu, l.a_proj, l.m_proj }) |w| if (w == .bf16) {
            part = @max(part, mm.partBytes(64, w.bf16));
        };
        part = @max(part, mm.partBytes(64, l.down));
    }
    if (dr.fc == .bf16) part = @max(part, mm.partBytes(64, dr.fc.bf16));
    part = @max(part, mm.partBytes(64, dr.hproj));
    const fields = .{
        .{ "x", M * D * 2 },                                                                     .{ "y", M * D * 2 },                 .{ "y2", M * D * 2 },                                     .{ "dyn", M * dr.shape.dyn() * 2 },
        .{ "qkv", M * dr.shape.qkv() * 2 },                                                      .{ "q", M * D * 2 },                 .{ "kb", M * KVW * 2 },                                   .{ "vb", M * KVW * 2 },
        .{ "att", M * D * 2 },                                                                   .{ "a", M * D * 2 },                 .{ "gu", M * 2 * FF * 2 },                                .{ "act", M * FF * 2 },
        .{ "hn", M * D * 2 },                                                                    .{ "xs", M * (D / 64) * 4 },         .{ "g", M * df.RANK * 4 },                                .{ "logits", M * head_n * 2 },
        .{ "part", part },                                                                       .{ "gs", C * 5 * (D / 64) * 4 },     .{ "sums", (if (dr.split) dr.world else 1) * M * D * 4 }, .{ "cin", C * dr.tap_row },
        .{ "c1", C * D * 2 },                                                                    .{ "ctx", C * D * 2 },               .{ "ckv", C * 2 * KVW * 2 },                              .{ "taps_step", df.STEP_ROWS * dr.tap_row },
        .{ "taps_prefill", dr.tap_rows * dr.tap_row },                                           .{ "ids", M * 4 },                   .{ "bpos", M * 4 },                                       .{ "rings", df.MAX_S * 8 },
        .{ "starts", df.MAX_S * 8 },                                                             .{ "froms", df.MAX_S * 8 },          .{ "cpos", C * 8 },                                       .{ "crings", C * 8 },
        .{ "gtk", @import("dflash_candidates.zig").Layout.init(dr.world, M, df.CW).device * 4 }, .{ "pv", M * chunks * df.TOPK * 4 }, .{ "pi", M * chunks * df.TOPK * 4 },                      .{ "pm", M * dr.shape.qh * df.CH * 4 },
        .{ "pl", M * dr.shape.qh * df.CH * 4 },                                                  .{ "pacc", M * D * df.CH * 4 },
    };
    var at: u64 = 0;
    inline for (fields) |f| {
        @field(dr, f[0]) = at;
        at += std.mem.alignForward(u64, f[1], 256);
    }
    dr.scratch = try cuda.DeviceBuffer.alloc(d, at);
    errdefer dr.scratch.free();
    inline for (fields) |f| @field(dr, f[0]) += dr.scratch.ptr;
    try d.check(d.api.cuMemsetD8_v2(dr.scratch.ptr, 0, at), "cuMemsetD8");
}

/// Device bytes the drafter's scratch takes beside its weights (the memory budget's share, before loading).
pub fn checkConfig(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, shape: df.Shape) !void {
    const path = try std.fs.path.join(gpa, &.{ dir, "config.json" });
    defer gpa.free(path);
    const text = try std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(64 << 20));
    defer gpa.free(text);
    const p = try std.json.parseFromSlice(std.json.Value, gpa, text, .{});
    defer p.deinit();
    return if (shape.streams == 1) speculators(p.value, shape) else configValue(p.value);
}

/// Whether `key` is there and is the integer `want`: the file may hold any JSON in a field's place.
fn is(o: std.json.ObjectMap, key: []const u8, want: i64) bool {
    const v = o.get(key) orelse return false;
    return v == .integer and v.integer == want;
}

/// GLM-5.4's drafter, in the Speculators library's layout; its tap ids count the passes before each tap.
fn speculators(root: std.json.Value, shape: df.Shape) !void {
    if (root != .object) return error.NotDFlash2;
    const o = root.object;
    const held = o.get("transformer_layer_config") orelse return error.NotDFlash2;
    if (held != .object) return error.NotDFlash2;
    const tc = held.object;
    const ok = is(tc, "hidden_size", @intCast(shape.d)) and is(tc, "num_hidden_layers", df.LAYERS) and
        is(tc, "num_attention_heads", @intCast(shape.qh)) and is(tc, "num_key_value_heads", @intCast(shape.kvw / shape.hd)) and
        is(tc, "head_dim", @intCast(shape.hd)) and is(tc, "intermediate_size", FF) and is(tc, "vocab_size", df.VOCAB) and
        is(tc, "sliding_window", df.WIN) and is(o, "block_size", df.BLOCK) and is(o, "mask_token_id", df.MASK) and
        is(o, "selector_top_k", df.TOPK) and is(o, "selector_rank", df.RANK) and
        is(o, "conv_kernel_size", 2) and is(o, "conv_group_size", 16);
    if (!ok) return error.DrafterConfigUnexpected;
    const rope = tc.get("rope_parameters") orelse return error.DrafterConfigUnexpected;
    if (rope != .object) return error.DrafterConfigUnexpected;
    const theta = rope.object.get("rope_theta") orelse return error.DrafterConfigUnexpected;
    if (theta != .float or theta.float != shape.theta) return error.DrafterConfigUnexpected;
    const ids = o.get("aux_hidden_state_layer_ids") orelse return error.DrafterConfigUnexpected;
    if (ids != .array or ids.array.items.len != shape.taps.len) return error.DrafterConfigUnexpected;
    for (ids.array.items, shape.taps) |t, w| if (t != .integer or t.integer != w + 1) return error.DrafterConfigUnexpected;
}

fn configValue(root: std.json.Value) !void {
    if (root != .object) return error.NotDFlash2;
    const o = root.object;
    const held = o.get("dflash_config") orelse return error.NotDFlash2;
    if (held != .object) return error.NotDFlash2;
    const dc = held.object;
    const ok = is(o, "hidden_size", df.D) and is(o, "num_hidden_layers", df.LAYERS) and
        is(o, "num_attention_heads", 32) and is(o, "num_key_value_heads", 8) and
        is(o, "intermediate_size", FF) and is(o, "vocab_size", df.VOCAB) and
        is(dc, "block_size", df.BLOCK) and is(dc, "mask_token_id", df.MASK) and
        is(dc, "selector_top_k", df.TOPK) and is(dc, "selector_rank", df.RANK) and
        is(dc, "conv_kernel_size", 2) and is(dc, "conv_group_size", 16);
    if (!ok) return error.DrafterConfigUnexpected;
    const taps = dc.get("target_layer_ids") orelse return error.DrafterConfigUnexpected;
    if (taps != .array or taps.array.items.len != taps_mod.layers.len) return error.DrafterConfigUnexpected;
    for (taps.array.items, taps_mod.layers) |t, w| if (t != .integer or t.integer != w) return error.DrafterConfigUnexpected;
}

test "a malformed drafter header is refused with an error, and a range past the data is refused" {
    const bad = [_][]const u8{
        "[]",
        "{\"a\":1}",
        "{\"a\":{\"shape\":[1],\"data_offsets\":[0,2]}}",
        "{\"a\":{\"dtype\":\"BF16\",\"shape\":[1],\"data_offsets\":[0]}}",
        "{\"a\":{\"dtype\":\"BF16\",\"shape\":[1],\"data_offsets\":[4,2]}}",
        "{\"a\":{\"dtype\":\"BF16\",\"shape\":[1],\"data_offsets\":[0.0,2]}}",
        "{\"a\":{\"dtype\":\"BF16\",\"shape\":[1],\"data_offsets\":[0,999999]}}",
    };
    for (bad) |json| {
        var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
        defer arena.deinit();
        var ents = std.StringHashMap(Ent).init(std.testing.allocator);
        defer ents.deinit();
        try std.testing.expectError(error.BadSafetensors, addEntries(arena.allocator(), json, 4, &ents));
    }
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    var ents = std.StringHashMap(Ent).init(std.testing.allocator);
    defer ents.deinit();
    const json = "{\"a\":{\"dtype\":\"BF16\",\"shape\":[2],\"data_offsets\":[0,4]}}";
    try addEntries(arena.allocator(), json, 4, &ents);
    try std.testing.expectEqual(Ent{ .off = 8 + json.len, .n = 4 }, ents.get("a").?);
    try std.testing.expectError(error.DrafterNotBf16, addEntries(arena.allocator(), "{\"f\":{\"dtype\":\"F16\",\"shape\":[2],\"data_offsets\":[0,4]}}", 4, &ents));
}

test "GLM embedding: DFlash refuses a small target before checkpoint I/O" {
    var e: @import("cuda_engine.zig").Engine = undefined;
    e.w.config.vocab = 128;
    try std.testing.expectError(error.TargetVocab, load(std.testing.allocator, std.testing.io, &e, "missing-dflash-small-target", 0, 1, 0));
    e.w.config.vocab = 154880;
    try std.testing.expectError(error.FileNotFound, load(std.testing.allocator, std.testing.io, &e, "missing-dflash-valid-target", 0, 1, 0));
}

test "GLM embedding: drafter checkConfig refuses missing fields and wrong JSON types" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const good = try std.json.Stringify.valueAlloc(a, .{
        .hidden_size = df.D,
        .num_hidden_layers = df.LAYERS,
        .num_attention_heads = 32,
        .num_key_value_heads = 8,
        .intermediate_size = FF,
        .vocab_size = df.VOCAB,
        .dflash_config = .{
            .block_size = df.BLOCK,
            .mask_token_id = df.MASK,
            .selector_top_k = df.TOPK,
            .selector_rank = df.RANK,
            .conv_kernel_size = 2,
            .conv_group_size = 16,
            .target_layer_ids = taps_mod.layers,
        },
    }, .{});
    try configValue(try std.json.parseFromSliceLeaky(std.json.Value, a, good, .{}));
    const swaps = [_][2][]const u8{
        .{ "\"hidden_size\"", "\"hidden\"" },
        .{ "\"num_attention_heads\":32", "\"num_attention_heads\":\"32\"" },
        .{ "\"vocab_size\"", "\"vocab\"" },
        .{ "\"conv_group_size\":16", "\"conv_group_size\":[16]" },
        .{ "\"selector_rank\"", "\"rank\"" },
        .{ "\"target_layer_ids\":", "\"target_layer_ids\":7,\"was\":" },
        .{ "\"target_layer_ids\":", "\"target_layer_ids\":\"12345\",\"was\":" },
        .{ "\"target_layer_ids\":[", "\"target_layer_ids\":[\"1\"," },
        .{ "\"target_layer_ids\"", "\"targets\"" },
    };
    for (swaps) |swap| {
        const bad = try std.mem.replaceOwned(u8, a, good, swap[0], swap[1]);
        try std.testing.expect(!std.mem.eql(u8, bad, good));
        try std.testing.expectError(error.DrafterConfigUnexpected, configValue(try std.json.parseFromSliceLeaky(std.json.Value, a, bad, .{})));
    }
    const str_dc = try std.mem.replaceOwned(u8, a, good, "\"dflash_config\":{", "\"dflash_config\":\"bad\",\"was\":{");
    const arr_dc = try std.mem.replaceOwned(u8, a, good, "\"dflash_config\":{", "\"dflash_config\":[],\"was\":{");
    for ([_][]const u8{ str_dc, arr_dc, "[1]", "7", "{}" }) |bad| {
        try std.testing.expectError(error.NotDFlash2, configValue(try std.json.parseFromSliceLeaky(std.json.Value, a, bad, .{})));
    }
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", std.testing.allocator);
    defer std.testing.allocator.free(path);
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "config.json", .data = "[1]" });
    try std.testing.expectError(error.NotDFlash2, checkConfig(std.testing.allocator, std.testing.io, path, df.flash));
    try std.testing.expectError(error.NotDFlash2, checkConfig(std.testing.allocator, std.testing.io, path, df.loop));
}

test "GLM-5.4 drafter: its published config is taken, and a wrong size, tap or rope base is refused" {
    const good =
        \\{"aux_hidden_state_layer_ids":[82,88,94,100,106],"block_size":8,"conv_group_size":16,"conv_kernel_size":2,
        \\"mask_token_id":154856,"selector_rank":256,"selector_top_k":16,"transformer_layer_config":{"head_dim":64,
        \\"hidden_size":6144,"intermediate_size":12288,"num_attention_heads":96,"num_hidden_layers":5,
        \\"num_key_value_heads":12,"rope_parameters":{"rope_theta":8000000.0},"sliding_window":2048,"vocab_size":154880}}
    ;
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    try speculators(try std.json.parseFromSliceLeaky(std.json.Value, a, good, .{}), df.loop);
    for ([_][2][]const u8{ .{ "[82,", "[81," }, .{ "\"head_dim\":64", "\"head_dim\":128" }, .{ "8000000.0", "10000.0" }, .{ ":2048", ":1024" }, .{ "106]", "106,107]" } }) |swap| {
        const bad = try std.mem.replaceOwned(u8, a, good, swap[0], swap[1]);
        try std.testing.expect(!std.mem.eql(u8, bad, good));
        try std.testing.expectError(error.DrafterConfigUnexpected, speculators(try std.json.parseFromSliceLeaky(std.json.Value, a, bad, .{}), df.loop));
    }
    // read from its folder, by the shape the target asks for: Flash's drafter is not this one
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "config.json", .data = good });
    const path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", a);
    try checkConfig(std.testing.allocator, std.testing.io, path, df.loop);
    try std.testing.expectError(error.NotDFlash2, checkConfig(std.testing.allocator, std.testing.io, path, df.flash));
}
