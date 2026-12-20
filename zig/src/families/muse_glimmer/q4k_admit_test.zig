//! GGUF Q4_K admission: a tiny two-layer Muse Glimmer GGUF is admitted, and each single defect is refused by name.
const std = @import("std");
const gguf = @import("core_bridge").gguf;
const config = @import("config.zig");
const admit = @import("q4k_admit.zig");
const fixture = @import("q4k_fixture.zig");

const t = std.testing;

pub fn tiny() config.Config {
    return .{ .layers = 2, .hidden = 256, .intermediate = 512, .n_heads = 2, .n_kv = 1, .head_dim = 128, .vocab = 8, .max_pos = 64 };
}

const Info = struct { name: []const u8, shape: [2]u64, rank: u8, kind: gguf.TensorKind };

/// One defect at a time; the default builds a file `admit` must accept.
pub const Defect = struct {
    arch: []const u8 = admit.arch,
    block_count: ?u64 = null,
    drop_key: []const u8 = "",
    split: ?u64 = null,
    kind: ?struct { name: []const u8, kind: gguf.TensorKind } = null,
    shape: ?struct { name: []const u8, shape: [2]u64 } = null,
    missing: []const u8 = "",
    extra: []const u8 = "",
    norm_kind: gguf.TensorKind = .f32,
    inexact: []const u8 = "",
    alignment: ?u32 = null,
    padding: u1 = 0,
    odd_output: bool = false,
};

pub const Doc = struct {
    bytes: []u8,
    infos: []Info,
    offsets: []u64,
    pub fn deinit(d: Doc) void {
        t.allocator.free(d.bytes);
        t.allocator.free(d.infos);
        t.allocator.free(d.offsets);
    }
};

fn infosFor(c: config.Config, d: Defect) ![]Info {
    var list: std.ArrayList(Info) = .empty;
    errdefer list.deinit(t.allocator);
    const H: u64 = c.hidden;
    const names = [_][]const u8{ "attn_norm", "attn_q", "attn_k", "attn_v", "attn_gate", "attn_output", "post_attention_norm", "ffn_norm", "ffn_gate", "ffn_up", "ffn_down", "post_ffw_norm" };
    const shapes = [_][2]u64{ .{ H, 1 }, .{ H, c.qDim() }, .{ H, c.kvDim() }, .{ H, c.kvDim() }, .{ H, c.qDim() }, .{ c.qDim(), H }, .{ H, 1 }, .{ H, 1 }, .{ H, c.intermediate }, .{ H, c.intermediate }, .{ c.intermediate, H }, .{ H, 1 } };
    try list.append(t.allocator, .{ .name = "token_embd.weight", .shape = .{ H, c.vocab }, .rank = 2, .kind = .bf16 });
    for (0..c.layers) |li| for (names, shapes) |n, s| {
        const name = try std.fmt.allocPrint(t.allocator, "blk.{d}.{s}.weight", .{ li, n });
        const norm = s[1] == 1;
        try list.append(t.allocator, .{ .name = name, .shape = s, .rank = if (norm) 1 else 2, .kind = if (norm) d.norm_kind else .q4_k });
    };
    try list.append(t.allocator, .{ .name = "output_norm.weight", .shape = .{ H, 1 }, .rank = 1, .kind = d.norm_kind });
    try list.append(t.allocator, .{ .name = "output.weight", .shape = .{ H, c.vocab }, .rank = 2, .kind = .bf16 });
    if (d.extra.len > 0) try list.append(t.allocator, .{ .name = try t.allocator.dupe(u8, d.extra), .shape = .{ H, 1 }, .rank = 1, .kind = .f32 });
    var out: std.ArrayList(Info) = .empty;
    for (list.items) |info| {
        var i = info;
        if (std.mem.eql(u8, i.name, d.missing)) {
            t.allocator.free(i.name);
            continue;
        }
        if (d.kind) |k| if (std.mem.eql(u8, i.name, k.name)) {
            i.kind = k.kind;
        };
        if (d.shape) |s| if (std.mem.eql(u8, i.name, s.name)) {
            i.shape = s.shape;
        };
        try out.append(t.allocator, i);
    }
    list.deinit(t.allocator);
    return out.toOwnedSlice(t.allocator);
}

pub fn freeNames(infos: []const Info) void {
    for (infos) |i| if (std.mem.startsWith(u8, i.name, "blk.")) t.allocator.free(i.name);
}

fn str(w: *std.ArrayList(u8), s: []const u8) !void {
    try w.appendSlice(t.allocator, std.mem.asBytes(&@as(u64, s.len)));
    try w.appendSlice(t.allocator, s);
}

fn int(w: *std.ArrayList(u8), comptime T: type, v: T) !void {
    try w.appendSlice(t.allocator, std.mem.asBytes(&std.mem.nativeToLittle(T, v)));
}

fn kvU32(w: *std.ArrayList(u8), key: []const u8, v: u64) !void {
    try str(w, key);
    try int(w, u32, @backingInt(gguf.MetadataKind.uint32));
    try int(w, u32, @intCast(v));
}

pub fn build(c: config.Config, d: Defect) !Doc {
    const infos = try infosFor(c, d);
    errdefer {
        freeNames(infos);
        t.allocator.free(infos);
    }
    var w: std.ArrayList(u8) = .empty;
    errdefer w.deinit(t.allocator);
    const keys = [_]struct { k: []const u8, v: u64 }{
        .{ .k = admit.arch ++ ".block_count", .v = d.block_count orelse c.layers },
        .{ .k = admit.arch ++ ".embedding_length", .v = c.hidden },
        .{ .k = admit.arch ++ ".feed_forward_length", .v = c.intermediate },
        .{ .k = admit.arch ++ ".attention.head_count", .v = c.n_heads },
        .{ .k = admit.arch ++ ".attention.head_count_kv", .v = c.n_kv },
        .{ .k = admit.arch ++ ".attention.key_length", .v = c.head_dim },
        .{ .k = admit.arch ++ ".context_length", .v = c.max_pos },
    };
    var n_kv: u64 = 1 + @as(u64, @intFromBool(d.split != null)) + @as(u64, if (d.alignment != null) 2 else 0);
    for (keys) |kv| n_kv += @intFromBool(!std.mem.eql(u8, kv.k, d.drop_key));
    try w.appendSlice(t.allocator, "GGUF");
    try int(&w, u32, 3);
    try int(&w, u64, infos.len);
    try int(&w, u64, n_kv);
    try str(&w, "general.architecture");
    try int(&w, u32, @backingInt(gguf.MetadataKind.string));
    try str(&w, d.arch);
    if (d.split) |n| try kvU32(&w, "split.count", n);
    if (d.alignment) |alignment| {
        try kvU32(&w, "general.alignment", alignment);
        try str(&w, "q4k.fixture.padding");
        try int(&w, u32, @backingInt(gguf.MetadataKind.string));
        try str(&w, if (d.padding == 0) "" else "x");
    }
    for (keys) |kv| if (!std.mem.eql(u8, kv.k, d.drop_key)) try kvU32(&w, kv.k, kv.v);
    const offsets = try t.allocator.alloc(u64, infos.len);
    errdefer t.allocator.free(offsets);
    var at: u64 = 0;
    for (infos, offsets) |i, *off| {
        if (d.odd_output and std.mem.eql(u8, i.name, "output.weight")) at += 1;
        off.* = at;
        try str(&w, i.name);
        try int(&w, u32, i.rank);
        for (i.shape[0..i.rank]) |dim| try int(&w, u64, dim);
        try int(&w, u32, @backingInt(i.kind));
        try int(&w, u64, at);
        at = std.mem.alignForward(u64, at + bytesOf(i), d.alignment orelse 32);
    }
    try w.appendNTimes(t.allocator, 0, std.mem.alignForward(usize, w.items.len, d.alignment orelse 32) - w.items.len);
    const base = w.items.len;
    try w.appendNTimes(t.allocator, 0, @intCast(at));
    var prng = std.Random.DefaultPrng.init(0x51ae);
    for (infos, offsets) |i, off| {
        const data = w.items[base + @as(usize, @intCast(off)) ..][0..@intCast(bytesOf(i))];
        switch (i.kind) {
            .q4_k => fixture.fillBlocks(prng.random(), data),
            .f32 => for (0..data.len / 4) |e| {
                const low: u32 = if (std.mem.eql(u8, i.name, d.inexact) and e == 3) 1 else 0;
                std.mem.writeInt(u32, data[e * 4 ..][0..4], (0x3F80 + @as(u32, @intCast(e % 64))) << 16 | low, .little);
            },
            else => prng.random().bytes(data),
        }
    }
    return .{ .bytes = try w.toOwnedSlice(t.allocator), .infos = infos, .offsets = offsets };
}

fn bytesOf(i: Info) u64 {
    const b = i.kind.block();
    return i.shape[0] * (if (i.rank == 2) i.shape[1] else 1) / b.values * b.bytes;
}

fn expectRefused(want: anyerror, name: []const u8, d: Defect) !void {
    const c = tiny();
    const doc = try build(c, d);
    defer {
        freeNames(doc.infos);
        doc.deinit();
    }
    var parsed = try gguf.Document.parse(t.allocator, doc.bytes, .{});
    defer parsed.deinit();
    var problem: admit.Problem = .{};
    try t.expectError(want, admit.admit(t.allocator, c, &parsed, &problem));
    try t.expectEqualStrings(name, diagnostic(&problem));
    try t.expect(problem.why.len > 0);
}

test "q4k admit: a two-layer Q4_K GGUF is admitted and every slot names its own bytes" {
    const c = tiny();
    for ([_]gguf.TensorKind{ .f32, .bf16 }) |nk| {
        const doc = try build(c, .{ .norm_kind = nk });
        defer {
            freeNames(doc.infos);
            doc.deinit();
        }
        var parsed = try gguf.Document.parse(t.allocator, doc.bytes, .{});
        defer parsed.deinit();
        var problem: admit.Problem = .{};
        var plan = try admit.admit(t.allocator, c, &parsed, &problem);
        defer plan.deinit(t.allocator);
        try t.expectEqual(@as(usize, 2), plan.layers.len);
        for (doc.infos, doc.offsets) |i, off| {
            const want = parsed.data_offset + off;
            const got: admit.Slot = if (std.mem.eql(u8, i.name, "blk.1.attn_k.weight")) plan.layers[1].k_proj else if (std.mem.eql(u8, i.name, "blk.0.ffn_down.weight")) plan.layers[0].mlp_down else if (std.mem.eql(u8, i.name, "blk.1.post_ffw_norm.weight")) plan.layers[1].post_ffn_norm else if (std.mem.eql(u8, i.name, "output.weight")) plan.lm_head else continue;
            try t.expectEqual(want, got.offset);
            try t.expectEqual(bytesOf(i), got.bytes);
            try t.expectEqual(i.kind, got.kind);
        }
        try t.expectEqual(gguf.TensorKind.q4_k, plan.layers[0].gate_proj.kind);
        try t.expectEqual(@as(u64, 256 / 256 * 144 * c.qDim()), plan.layers[0].q_proj.bytes);
    }
}

test "q4k admit: architecture, split and config metadata disagreements are refused by key" {
    try expectRefused(error.NotMuseGlimmerGguf, "general.architecture", .{ .arch = "llama" });
    try expectRefused(error.SplitGguf, "split.count", .{ .split = 2 });
    try expectRefused(error.GgufConfigMismatch, "muse_glimmer.block_count", .{ .block_count = 3 });
    try expectRefused(error.GgufConfigMismatch, "muse_glimmer.attention.head_count_kv", .{ .drop_key = "muse_glimmer.attention.head_count_kv" });
}

test "q4k admit: a non-Q4_K projection, a quantized embedding or head, and a Q8 norm are refused by name" {
    try expectRefused(error.UnsupportedTensorKind, "blk.1.attn_q.weight", .{ .kind = .{ .name = "blk.1.attn_q.weight", .kind = .q6_k } });
    try expectRefused(error.UnsupportedTensorKind, "blk.0.ffn_down.weight", .{ .kind = .{ .name = "blk.0.ffn_down.weight", .kind = .bf16 } });
    try expectRefused(error.UnsupportedTensorKind, "token_embd.weight", .{ .kind = .{ .name = "token_embd.weight", .kind = .q4_k } });
    try expectRefused(error.UnsupportedTensorKind, "output.weight", .{ .kind = .{ .name = "output.weight", .kind = .q8_0 } });
    try expectRefused(error.UnsupportedTensorKind, "blk.0.attn_norm.weight", .{ .kind = .{ .name = "blk.0.attn_norm.weight", .kind = .f16 } });
}

test "q4k admit: missing, extra, misshapen and inexact tensors are refused by name" {
    try expectRefused(error.MissingTensor, "blk.1.ffn_up.weight", .{ .missing = "blk.1.ffn_up.weight" });
    try expectRefused(error.UnexpectedTensor, "blk.0.attn_q.bias", .{ .extra = "blk.0.attn_q.bias" });
    try expectRefused(error.UnexpectedTensor, "blk.2.attn_norm.weight", .{ .extra = "blk.2.attn_norm.weight" });
    try expectRefused(error.UnexpectedTensor, "blk.01.attn_norm.weight", .{ .extra = "blk.01.attn_norm.weight" });
    try expectRefused(error.TensorShape, "blk.0.attn_k.weight", .{ .shape = .{ .name = "blk.0.attn_k.weight", .shape = .{ 256, 256 } } });
    try expectRefused(error.TensorShape, "blk.1.attn_output.weight", .{ .shape = .{ .name = "blk.1.attn_output.weight", .shape = .{ 512, 256 } } });
    try expectRefused(error.InexactNorm, "blk.1.ffn_norm.weight", .{ .inexact = "blk.1.ffn_norm.weight" });
    try expectRefused(error.InexactNorm, "output_norm.weight", .{ .inexact = "output_norm.weight" });
}

test "q4k admit: one gguf selects GGUF weights; none keeps safetensors; two are ambiguous" {
    try t.expectEqual(admit.Weights.safetensors, try admit.detect(&.{ "config.json", "model.safetensors", ".gguf" }));
    const one = try admit.detect(&.{ "config.json", "Glimmer-Q4_K.GGUF", "model.safetensors" });
    try t.expectEqualStrings("Glimmer-Q4_K.GGUF", one.gguf);
    try t.expectError(error.AmbiguousGguf, admit.detect(&.{ "a.gguf", "config.json", "b.gguf" }));
}

test "q4k admit: the Muse Glimmer 1.5 30B config's GGUF layout fits Q4_K blocks and 4 GiB Metal windows" {
    const c: config.Config = .{};
    const upload = @import("q4k_upload.zig");
    var spans: std.ArrayList(upload.Span) = .empty;
    defer spans.deinit(t.allocator);
    var at: u64 = 4096;
    var q4k_bytes: u64 = 0;
    for (0..c.layers) |_| inline for (admit.layer_specs) |s| {
        const shape = admit.layerShape(c, s.field);
        if (s.class == .q4k) {
            try t.expectEqual(@as(u64, 0), shape[0] % 256);
            const bytes = shape[1] * shape[0] / 256 * 144;
            q4k_bytes += bytes;
            try spans.append(t.allocator, .{ .offset = at, .bytes = bytes });
            at = std.mem.alignForward(u64, at + bytes, 32);
        }
    };
    try t.expectEqual(@as(u64, 14_154_596_352), q4k_bytes);
    for (0..2) |_| {
        const bytes = @as(u64, c.vocab) * c.hidden * 2;
        try spans.append(t.allocator, .{ .offset = at, .bytes = bytes });
        at = std.mem.alignForward(u64, at + bytes, 32);
    }
    var p = try upload.plan(t.allocator, spans.items, at, 16384, 4 << 30);
    defer p.deinit(t.allocator);
    try t.expect(p.windows.len >= 5);
    for (spans.items, p.places) |s, pl| try t.expect(pl.offset + s.bytes <= p.windows[pl.window].len);
}

pub fn diagnostic(problem: *const admit.Problem) []const u8 {
    if (comptime @hasDecl(admit.Problem, "name")) return problem.name();
    return problem.name;
}
