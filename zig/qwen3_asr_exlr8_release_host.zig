//! Qwen3-ASR EXLR8 (Kindling AI's release): a synthetic release checked whole and decoded to every BF16 slot.
const std = @import("std");
const cfg = @import("src/families/qwen3_asr/config.zig");
const names = @import("src/families/qwen3_asr/names.zig");
const plan = @import("src/families/qwen3_asr/exlr8_plan.zig");
const exlr8 = @import("src/families/qwen3_asr/exlr8.zig");
const ex = @import("asr_exlr8_core");
const shared = @import("asr_qwen_exlr8");
const R = exlr8.Release(ex, shared);
const a = std.testing.allocator;
const io = std.testing.io;

test "qwen3-asr EXLR8: BF16 rounding is to nearest, ties to even" {
    try std.testing.expectEqual(@as(u16, 0x3f80), exlr8.bf16(1.0));
    try std.testing.expectEqual(@as(u16, 0x3f80), exlr8.bf16(@bitCast(@as(u32, 0x3f80_8000))));
    try std.testing.expectEqual(@as(u16, 0x3f82), exlr8.bf16(@bitCast(@as(u32, 0x3f81_8000))));
    try std.testing.expectEqual(@as(u16, 0x3f81), exlr8.bf16(@bitCast(@as(u32, 0x3f80_8001))));
    try std.testing.expectEqual(@as(u16, 0xbf80), exlr8.bf16(-1.0));
    try std.testing.expect(exlr8.bf16(std.math.nan(f32)) & 0x7fc0 == 0x7fc0);
}

/// A config small enough to write whole: every matrix a multiple of 128, some not square.
const tiny: cfg.Config = .{
    .audio = .{ .d = 128, .layers = 1, .heads = 1, .ffn = 256, .mels = 128, .conv = 16, .out = 128, .window = 50, .window_infer = 100, .positions = 1500, .conv_chunks = 500 },
    .text = .{ .hidden = 128, .layers = 1, .heads = 1, .kv_heads = 1, .head_dim = 128, .intermediate = 256, .vocab = 256, .eps = 1e-6, .theta = 1e6, .context = 4096 },
    .audio_token = 1,
    .audio_start = 2,
    .audio_end = 3,
};

const Kind = enum { trellis_out, trellis_in, int4_out, int4_in, fp8_row };
const Part = struct { name: []const u8, dtype: []const u8, shape: []const usize, bytes: []const u8 };

const Writer = struct {
    al: std.mem.Allocator,
    rng: std.Random.DefaultPrng = .init(0x51a5),
    parts: std.ArrayList(Part) = .empty,
    fn bytes(w: *Writer, n: usize) ![]u8 {
        const b = try w.al.alloc(u8, n);
        w.rng.random().bytes(b);
        return b;
    }
    fn halves(w: *Writer, n: usize) ![]u8 {
        const b = try w.al.alloc(u8, 2 * n);
        for (0..n) |i| {
            const v: f16 = @floatCast((0.5 + w.rng.random().float(f32)) * (if (w.rng.random().boolean()) @as(f32, 1) else -1));
            std.mem.writeInt(u16, b[2 * i ..][0..2], @bitCast(v), .little);
        }
        return b;
    }
    fn put(w: *Writer, name: []const u8, dtype: []const u8, shape: []const usize, b: []const u8) !void {
        try w.parts.append(w.al, .{ .name = try w.al.dupe(u8, name), .dtype = dtype, .shape = try w.al.dupe(usize, shape), .bytes = b });
    }
    /// One matrix in `kind`, its record and its block checksums as FORMAT.md words them.
    fn matrix(w: *Writer, base: []const u8, kind: Kind, out: usize, in: usize) !void {
        const al = w.al;
        const side: i64 = switch (kind) {
            .trellis_in, .int4_in => 2,
            .fp8_row => 0,
            else => 1,
        };
        const format: i64 = switch (kind) {
            .trellis_out, .trellis_in => 1,
            .int4_out, .int4_in => 2,
            .fp8_row => 5,
        };
        const rec = try al.alloc(u8, 64);
        for ([8]i64{ format, @intCast(out), @intCast(in), if (format == 1) 4 else 0, side, if (side == 0) 0 else 128, 0, 1 }, 0..) |v, i| std.mem.writeInt(i64, rec[8 * i ..][0..8], v, .little);
        try w.put(try std.fmt.allocPrint(al, "{s}.record", .{base}), "I64", &.{8}, rec);
        const blocks = if (side == 2) in / 128 else (out + 127) / 128;
        const sums = try al.alloc(u8, 8 * blocks);
        var data: [2][]u8 = undefined;
        var row: [2]usize = undefined; // bytes a checksum block takes of each data tensor
        switch (kind) {
            .trellis_out, .trellis_in => {
                const other = if (side == 2) out else in;
                const codes = try w.bytes(blocks * other * 64);
                const suh = try w.halves(in);
                const svh = try w.halves(out);
                try w.put(try std.fmt.allocPrint(al, "{s}.trellis", .{base}), "U8", &.{ blocks, other * 64 }, codes);
                try w.put(try std.fmt.allocPrint(al, "{s}.suh", .{base}), "F16", &.{in}, suh);
                try w.put(try std.fmt.allocPrint(al, "{s}.svh", .{base}), "F16", &.{out}, svh);
                const own, const rest = if (side == 2) .{ suh, svh } else .{ svh, suh };
                for (0..blocks) |b| {
                    var x = ex.xxhash64.Hasher.init(0);
                    x.update(codes[b * other * 64 ..][0 .. other * 64]);
                    x.update(own[b * 256 ..][0..256]);
                    x.update(rest);
                    std.mem.writeInt(u64, sums[8 * b ..][0..8], x.final(), .little);
                }
            },
            .int4_out, .int4_in, .fp8_row => {
                if (kind == .fp8_row) {
                    data = .{ try w.bytes(out * in), try al.alloc(u8, 4 * out) };
                    for (data[0]) |*q| q.* &= 0xf7; // no 0x7f or 0xff, the NaN codes
                    for (0..out) |o| std.mem.writeInt(u32, data[1][4 * o ..][0..4], @bitCast(@as(f32, @floatFromInt(o + 1)) / 64), .little);
                    row = .{ 128 * in, 128 * 4 };
                    try w.put(try std.fmt.allocPrint(al, "{s}.fp8", .{base}), "U8", &.{ out, in }, data[0]);
                    try w.put(try std.fmt.allocPrint(al, "{s}.scale", .{base}), "F32", &.{out}, data[1]);
                } else {
                    data = .{ try w.bytes(out * in / 2), try w.halves(out * in / 32) };
                    row = if (side == 2) .{ out * 64, out * 4 * 2 } else .{ 128 * in / 2, 128 * in / 32 * 2 };
                    const q_shape: []const usize = if (side == 2) &.{ in / 128, out, 64 } else &.{ out, in / 2 };
                    const s_shape: []const usize = if (side == 2) &.{ in / 128, out, 4 } else &.{ out, in / 32 };
                    try w.put(try std.fmt.allocPrint(al, "{s}.q4", .{base}), "U8", q_shape, data[0]);
                    try w.put(try std.fmt.allocPrint(al, "{s}.s4", .{base}), "F16", s_shape, data[1]);
                }
                for (0..blocks) |b| {
                    var x = ex.xxhash64.Hasher.init(0);
                    for (data, row) |d, n| x.update(d[@min(b * n, d.len)..@min((b + 1) * n, d.len)]);
                    std.mem.writeInt(u64, sums[8 * b ..][0..8], x.final(), .little);
                }
            },
        }
        try w.put(try std.fmt.allocPrint(al, "{s}.checksum", .{base}), "U64", &.{blocks}, sums);
    }
    /// The parts so far as one safetensors file with `meta`, then a padding tensor; its SHA-256 digest beside it.
    fn flush(w: *Writer, dir: std.Io.Dir, name: []const u8, meta: []const u8) !void {
        const al = w.al;
        try w.put("__pad.0", "U8", &.{8}, try al.alloc(u8, 8));
        @memset(@constCast(w.parts.items[w.parts.items.len - 1].bytes), 0);
        var head: std.Io.Writer.Allocating = .init(al);
        try head.writer.print("{{\"__metadata__\":{s}", .{meta});
        var at: usize = 0;
        for (w.parts.items) |p| {
            try head.writer.print(",\"{s}\":{{\"dtype\":\"{s}\",\"shape\":[", .{ p.name, p.dtype });
            for (p.shape, 0..) |d, i| try head.writer.print("{s}{d}", .{ if (i == 0) "" else ",", d });
            try head.writer.print("],\"data_offsets\":[{d},{d}]}}", .{ at, at + p.bytes.len });
            at += p.bytes.len;
        }
        try head.writer.writeByte('}');
        while (head.written().len % 8 != 0) try head.writer.writeByte(' ');
        var file: std.ArrayList(u8) = .empty;
        var len: [8]u8 = undefined;
        std.mem.writeInt(u64, &len, head.written().len, .little);
        try file.appendSlice(al, &len);
        try file.appendSlice(al, head.written());
        for (w.parts.items) |p| try file.appendSlice(al, p.bytes);
        try dir.writeFile(io, .{ .sub_path = name, .data = file.items });
        try hash(dir, name, file.items);
        w.parts.clearRetainingCapacity();
    }
};

fn hash(dir: std.Io.Dir, name: []const u8, data: []const u8) !void {
    var sum: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(data, &sum, .{});
    var buf: [256]u8 = undefined;
    const line = try std.fmt.bufPrint(&buf, "{x} {d}\n", .{ sum[0..], data.len });
    var path: [256]u8 = undefined;
    try dir.writeFile(io, .{ .sub_path = try std.fmt.bufPrint(&path, "hashes/{s}.sha256", .{name}), .data = line });
}

fn dense(group: []const u8, prefix: []const u8) ![]const u8 {
    return std.fmt.allocPrint(std.heap.page_allocator, "{{\"format\":\"exlr8-v2\",\"scheme\":\"exlr8-e4m3-v2\",\"model_profile\":\"qwen3_asr\",\"contents\":\"dense\",\"group\":\"{s}\",\"layer\":\"0\",\"hf_prefix\":\"{s}\"}}", .{ group, prefix });
}

/// The tiny config's whole release in `dir`: each form on some slot, both sides of trellis and int4.
fn writeRelease(al: std.mem.Allocator, dir: std.Io.Dir) !void {
    try dir.createDirPath(io, "hashes");
    var w: Writer = .{ .al = al };
    const t = tiny;
    const conv = t.audio.conv;
    try w.put("thinker.audio_tower.conv2d1.weight", "BF16", &.{ conv, 1, 3, 3 }, try w.bytes(conv * 9 * 2));
    for ([_][]const u8{ "conv2d2.weight", "conv2d3.weight" }) |n| try w.put(try std.mem.concat(al, u8, &.{ names.tower, n }), "BF16", &.{ conv, conv, 3, 3 }, try w.bytes(conv * conv * 9 * 2));
    for ([_][]const u8{ "conv2d1.bias", "conv2d2.bias", "conv2d3.bias" }) |n| try w.put(try std.mem.concat(al, u8, &.{ names.tower, n }), "BF16", &.{conv}, try w.bytes(2 * conv));
    for ([_][]const u8{ "ln_post.weight", "ln_post.bias", "proj1.bias" }) |n| try w.put(try std.mem.concat(al, u8, &.{ names.tower, n }), "BF16", &.{128}, try w.bytes(256));
    try w.put(names.tower ++ "proj2.bias", "BF16", &.{128}, try w.bytes(256));
    try w.matrix(names.tower ++ "conv_out", .trellis_out, 128, conv * 16);
    try w.matrix(names.tower ++ "proj1", .int4_out, 128, 128);
    try w.matrix(names.tower ++ "proj2", .trellis_in, 128, 128);
    try w.flush(dir, "exlr8-dense-global-000.safetensors", try dense("global", ""));
    for ([_][]const u8{ "q_proj", "k_proj", "v_proj", "out_proj" }, [_]Kind{ .trellis_out, .int4_in, .fp8_row, .trellis_in }) |n, k| {
        try w.matrix(try std.fmt.allocPrint(al, "self_attn.{s}", .{n}), k, 128, 128);
        try w.put(try std.fmt.allocPrint(al, "self_attn.{s}.bias", .{n}), "BF16", &.{128}, try w.bytes(256));
    }
    for ([_][]const u8{ "self_attn_layer_norm.weight", "self_attn_layer_norm.bias", "final_layer_norm.weight", "final_layer_norm.bias", "fc2.bias" }) |n| try w.put(n, "BF16", &.{128}, try w.bytes(256));
    try w.matrix("fc1", .trellis_out, 256, 128);
    try w.put("fc1.bias", "BF16", &.{256}, try w.bytes(512));
    try w.matrix("fc2", .int4_out, 128, 256);
    try w.flush(dir, "exlr8-dense-audio-000.safetensors", try dense("audio", names.tower ++ "layers.0."));
    for ([_][]const u8{ "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj" }, [_]Kind{ .trellis_out, .trellis_in, .int4_out, .trellis_out, .trellis_out, .int4_out, .int4_in }, [_][2]usize{ .{ 128, 128 }, .{ 128, 128 }, .{ 128, 128 }, .{ 128, 128 }, .{ 256, 128 }, .{ 256, 128 }, .{ 128, 256 } }) |n, k, s| try w.matrix(n, k, s[0], s[1]);
    for ([_][]const u8{ "input_layernorm.weight", "post_attention_layernorm.weight", "self_attn.q_norm.weight", "self_attn.k_norm.weight" }) |n| try w.put(n, "BF16", &.{128}, try w.bytes(256));
    try w.flush(dir, "exlr8-dense-text-000.safetensors", try dense("text", names.lm ++ "layers.0."));
    try w.matrix("embed_tokens", .fp8_row, 256, 128);
    const embed = w.parts.items.len;
    try w.matrix("lm_head", .fp8_row, 256, 128);
    for (w.parts.items[embed..], w.parts.items[embed - 4 .. embed]) |*head, e| head.bytes = e.bytes; // tied: the same bytes
    try w.put("norm.weight", "BF16", &.{128}, try w.bytes(256));
    try w.flush(dir, plan.vocab_file, "{\"format\":\"exlr8-v2\",\"scheme\":\"exlr8-e4m3-v2\",\"model_profile\":\"qwen3_asr\",\"contents\":\"vocab\",\"hf_names\":\"{\\\"embed_tokens\\\": \\\"thinker.model.embed_tokens\\\", \\\"lm_head\\\": \\\"thinker.lm_head\\\", \\\"norm.weight\\\": \\\"thinker.model.norm.weight\\\"}\"}");
}

const Tmp = struct {
    tmp: std.testing.TmpDir,
    arena: std.heap.ArenaAllocator,
    root: []const u8,
    fn make() !Tmp {
        var t: Tmp = .{ .tmp = std.testing.tmpDir(.{}), .arena = std.heap.ArenaAllocator.init(a), .root = "" };
        t.root = try std.fmt.allocPrint(t.arena.allocator(), ".zig-cache/tmp/{s}", .{t.tmp.sub_path});
        try writeRelease(t.arena.allocator(), t.tmp.dir);
        return t;
    }
    fn done(t: *Tmp) void {
        t.tmp.cleanup();
        t.arena.deinit();
    }
};

fn f16At(b: []const u8, i: usize) f32 {
    return @as(f16, @bitCast(std.mem.readInt(u16, b[2 * i ..][0..2], .little)));
}

/// E4M3 (bias 7, no infinities) from its definition, for the reference.
fn e4m3(q: u8) f32 {
    const e: i32 = (q >> 3) & 15;
    const m: f32 = @floatFromInt(q & 7);
    const v = if (e == 0) m * std.math.pow(f32, 2, -9) else (1 + m / 8) * std.math.pow(f32, 2, @floatFromInt(e - 7));
    return if (q & 0x80 != 0) -v else v;
}

/// The slot's HF weight [out, in] in FP32 from the stored bytes and FORMAT.md's formulas, not the core's.
fn reference(view: ex.metadata.View, base: []const u8, out: usize, in: usize, w: []f32) !void {
    var buf: [256]u8 = undefined;
    if (view.get(try std.fmt.bufPrint(&buf, "{s}.fp8", .{base}))) |fp8| {
        const scale = view.get(try std.fmt.bufPrint(&buf, "{s}.scale", .{base})).?.bytes;
        for (0..out) |o| for (0..in) |i| {
            w[o * in + i] = e4m3(fp8.bytes[o * in + i]) * @as(f32, @bitCast(std.mem.readInt(u32, scale[4 * o ..][0..4], .little)));
        };
        return;
    }
    const q4 = view.get(try std.fmt.bufPrint(&buf, "{s}.q4", .{base})).?;
    const s4 = view.get(try std.fmt.bufPrint(&buf, "{s}.s4", .{base})).?.bytes;
    for (0..out) |o| for (0..in) |i| {
        const by_in = q4.rank == 3;
        const q = if (by_in) q4.bytes[((i / 128) * out + o) * 64 + (i % 128) / 2] else q4.bytes[o * (in / 2) + i / 2];
        const s = if (by_in) f16At(s4, ((i / 128) * out + o) * 4 + (i % 128) / 32) else f16At(s4, o * (in / 32) + i / 32);
        const nibble: i32 = if (i % 2 == 0) q & 15 else q >> 4;
        w[o * in + i] = @as(f32, @floatFromInt(nibble - 8)) * s;
    };
}

test "qwen3-asr EXLR8 synthetic release: every slot bound, int4 and FP8 rows by formula, trellis as the core decodes" {
    var t = try Tmp.make();
    defer t.done();
    var why: R.Problem = .{};
    const rel = R.open(a, io, t.root, tiny, &why) catch |e| {
        std.debug.print("{s}\n", .{why.text()});
        return e;
    };
    defer rel.deinit(io);
    try std.testing.expect(exlr8.probe(io, t.root));
    var checked: usize = 0;
    for (rel.plan.entries, 0..) |e, i| {
        if (!e.matrix()) {
            const got = try rel.expect(e.name, .bf16, e.shape);
            try std.testing.expectEqual(got.bytes.ptr, (try rel.mapped(e.file)).get(e.stored).?.bytes.ptr);
            continue;
        }
        const out, const in = .{ e.shape[0], e.shape[1] };
        const want = try a.alloc(f32, out * in);
        defer a.free(want);
        if (e.form == .trellis) try ex.dense.decode(rel.matrices[i].?, a, want) else try reference(try rel.mapped(e.file), e.stored, out, in, want);
        const got = try rel.tower().expect(e.name, e.shape);
        for (want, 0..) |x, j| try std.testing.expectEqual(exlr8.bf16(x), std.mem.readInt(u16, got[2 * j ..][0..2], .little));
        checked += 1;
    }
    try std.testing.expectEqual(@as(usize, 18), checked);
    try std.testing.expectEqual(@as(usize, 0), rel.unused());
    rel.scope = names.lm;
    try std.testing.expectEqual((try rel.expect("norm.weight", .bf16, &.{128})).bytes.ptr, (try rel.tower().expect(names.lm ++ "norm.weight", &.{128})).ptr);
}

/// `name`'s bytes in the release changed by `edit`, its SHA-256 digest rewritten so only the deeper check can see it.
fn corrupt(t: *Tmp, name: []const u8, edit: *const fn ([]u8) void) !void {
    const al = t.arena.allocator();
    const data = try t.tmp.dir.readFileAlloc(io, name, al, .unlimited);
    edit(data);
    try t.tmp.dir.writeFile(io, .{ .sub_path = name, .data = data });
    try hash(t.tmp.dir, name, data);
}

test "qwen3-asr EXLR8 synthetic release: digest, block checksum, record and padding faults refuse by name" {
    const Case = struct { file: []const u8, edit: *const fn ([]u8) void, err: anyerror, needle: []const u8, hashed: bool = true };
    const cases = [_]Case{
        .{
            .file = plan.vocab_file,
            .edit = struct {
                fn f(d: []u8) void {
                    d[d.len - 100] ^= 1; // a byte of norm.weight
                }
            }.f,
            .err = error.QwenExlr8Hash,
            .needle = "sha256",
            .hashed = false,
        },
        .{
            .file = "exlr8-dense-text-000.safetensors",
            .edit = struct {
                fn f(d: []u8) void {
                    const start = 8 + std.mem.readInt(u64, d[0..8], .little);
                    d[start + 64 + 5] ^= 1; // a trellis byte of q_proj, which follows its record
                }
            }.f,
            .err = error.Exlr8ChecksumMismatch,
            .needle = "self_attn.q_proj",
        },
        .{
            .file = "exlr8-dense-text-000.safetensors",
            .edit = struct {
                fn f(d: []u8) void {
                    const start = 8 + std.mem.readInt(u64, d[0..8], .little);
                    d[start + 8] = 2; // q_proj's record gives out 2, which its stored shapes refuse
                }
            }.f,
            .err = error.BadExlr8Shape,
            .needle = "self_attn.q_proj",
        },
        .{ .file = "exlr8-dense-global-000.safetensors", .edit = struct {
            fn f(d: []u8) void {
                d[d.len - 1] = 1;
            }
        }.f, .err = error.Qwen3AsrExlr8Padding, .needle = "__pad.0" },
    };
    for (cases) |c| {
        var t = try Tmp.make();
        defer t.done();
        if (c.hashed) try corrupt(&t, c.file, c.edit) else {
            const al = t.arena.allocator();
            const data = try t.tmp.dir.readFileAlloc(io, c.file, al, .unlimited);
            c.edit(data);
            try t.tmp.dir.writeFile(io, .{ .sub_path = c.file, .data = data });
        }
        var why: R.Problem = .{};
        try std.testing.expectError(c.err, R.open(a, io, t.root, tiny, &why));
        if (std.mem.indexOf(u8, why.text(), c.needle) == null) {
            std.debug.print("expected {s} in: {s}\n", .{ c.needle, why.text() });
            return error.TestUnexpectedResult;
        }
    }
    var t = try Tmp.make();
    defer t.done();
    try t.tmp.dir.deleteFile(io, "hashes/exlr8-dense-audio-000.safetensors.sha256");
    var why: R.Problem = .{};
    try std.testing.expectError(error.FileNotFound, R.open(a, io, t.root, tiny, &why));
    try std.testing.expect(std.mem.indexOf(u8, why.text(), "dense-audio-000") != null);
    try t.tmp.dir.deleteFile(io, plan.vocab_file);
    try std.testing.expect(!exlr8.probe(io, t.root));
}
