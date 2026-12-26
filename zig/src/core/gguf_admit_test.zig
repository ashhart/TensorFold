//! Host tests for fail-closed GGUF v3 serving admission and canonical weight loading.
const std = @import("std");
const g = @import("gguf.zig");
const admit = g.admit;
const loader = g.loader;
const t = std.testing;

/// Dynamic GGUF v3 binary builder for testing full multi-layer synthetic checkpoints.
pub const Builder = struct {
    gpa: std.mem.Allocator,
    buf: std.ArrayList(u8) = .empty,

    pub fn init(gpa: std.mem.Allocator, n_tensors: u64, n_kv: u64) !Builder {
        var b = Builder{ .gpa = gpa };
        errdefer b.deinit();
        try b.put("GGUF");
        try b.int(u32, 3);
        try b.int(u64, n_tensors);
        try b.int(u64, n_kv);
        return b;
    }

    pub fn deinit(b: *Builder) void {
        b.buf.deinit(b.gpa);
    }

    pub fn put(b: *Builder, s: []const u8) !void {
        try b.buf.appendSlice(b.gpa, s);
    }

    pub fn int(b: *Builder, comptime T: type, v: T) !void {
        var tmp: [@sizeOf(T)]u8 = undefined;
        std.mem.writeInt(T, &tmp, v, .little);
        try b.put(&tmp);
    }

    pub fn string(b: *Builder, s: []const u8) !void {
        try b.int(u64, s.len);
        try b.put(s);
    }

    pub fn kvString(b: *Builder, key: []const u8, val: []const u8) !void {
        try b.string(key);
        try b.int(u32, @backingInt(g.MetadataKind.string));
        try b.string(val);
    }

    pub fn kvU32(b: *Builder, key: []const u8, val: u32) !void {
        try b.string(key);
        try b.int(u32, @backingInt(g.MetadataKind.uint32));
        try b.int(u32, val);
    }

    pub fn kvF32(b: *Builder, key: []const u8, val: f32) !void {
        try b.string(key);
        try b.int(u32, @backingInt(g.MetadataKind.float32));
        try b.int(u32, @bitCast(val));
    }

    pub fn kvBool(b: *Builder, key: []const u8, val: bool) !void {
        try b.string(key);
        try b.int(u32, @backingInt(g.MetadataKind.boolean));
        try b.int(u8, @intFromBool(val));
    }

    pub fn kvArrayHeader(b: *Builder, key: []const u8, elem: g.MetadataKind, len: u64) !void {
        try b.string(key);
        try b.int(u32, @backingInt(g.MetadataKind.array));
        try b.int(u32, @backingInt(elem));
        try b.int(u64, len);
    }

    pub fn tensorInfo(b: *Builder, name: []const u8, shape: []const u64, kind: g.TensorKind, offset: u64) !void {
        try b.string(name);
        try b.int(u32, @intCast(shape.len));
        for (shape) |d| try b.int(u64, d);
        try b.int(u32, @backingInt(kind));
        try b.int(u64, offset);
    }

    pub fn alignData(b: *Builder, alignment: usize) !void {
        const pad = (alignment - b.buf.items.len % alignment) % alignment;
        try b.buf.appendNTimes(b.gpa, 0, pad);
    }
};

pub const DenseSpec = struct {
    arch: []const u8 = "llama",
    layers: u32 = 1,
    hidden: u32 = 256,
    intermediate: u32 = 256,
    heads: u32 = 4,
    kv_heads: u32 = 2,
    head_dim: u32 = 64,
    vocab: u32 = 16,
    context: u32 = 512,
    weight_kind: g.TensorKind = .q8_0,
    norm_kind: g.TensorKind = .f32,
    tied: bool = false,
    qk_norm: bool = false,
    /// Full name of one tensor to leave out; its data range stays behind as a gap.
    omit: ?[]const u8 = null,
    rope_scaling: ?g.Value = null,
    rope_factor: ?g.Value = null,
    sliding_window: ?g.Value = null,
    sliding_pattern: ?g.Value = null,
    /// attention.sliding_window_pattern as an array of `pattern_kind` (boolean or uint32 items).
    pattern_items: ?[]const u32 = null,
    pattern_kind: g.MetadataKind = .boolean,
    split_count: ?u32 = null,
    tok_model: []const u8 = "gpt2",
    chat_template: ?[]const u8 = null,
};

fn fillValidQuant(kind: g.TensorKind, dst: []u8, seed: u32) void {
    @memset(dst, 0);
    const blk = kind.block();
    const count = dst.len / blk.bytes;
    const scale_bits: u16 = @bitCast(@as(f16, 0.125));
    const min_bits: u16 = @bitCast(@as(f16, 0.0625));
    for (0..count) |i| {
        const chunk = dst[i * blk.bytes ..][0..blk.bytes];
        switch (kind) {
            .f32 => {
                const v: f32 = @as(f32, @floatFromInt((i + seed) % 7)) * 0.05 + 0.5;
                std.mem.writeInt(u32, chunk[0..4], @bitCast(v), .little);
            },
            .f16 => {
                const v: f16 = @floatCast(@as(f32, @floatFromInt((i + seed) % 7)) * 0.05 + 0.5);
                std.mem.writeInt(u16, chunk[0..2], @bitCast(v), .little);
            },
            .bf16 => {
                const v: f32 = @as(f32, @floatFromInt((i + seed) % 7)) * 0.05 + 0.5;
                std.mem.writeInt(u16, chunk[0..2], g.dequant.f32ToBf16(v), .little);
            },
            .q8_0 => {
                std.mem.writeInt(u16, chunk[0..2], scale_bits, .little);
                for (chunk[2..], 0..) |*q, j| q.* = @bitCast(@as(i8, @intCast(@as(i32, @intCast((i + j + seed) % 11)) - 5)));
            },
            .q4_0, .q5_0 => {
                std.mem.writeInt(u16, chunk[0..2], scale_bits, .little);
                for (chunk[2..], 0..) |*q, j| q.* = @truncate((i * 13 + j * 7 + seed) % 251);
            },
            .q4_1, .q5_1, .q4_k, .q5_k => {
                std.mem.writeInt(u16, chunk[0..2], scale_bits, .little);
                std.mem.writeInt(u16, chunk[2..4], min_bits, .little);
                for (chunk[4..], 0..) |*q, j| q.* = @truncate((i * 11 + j * 5 + seed) % 251);
            },
            .q6_k => {
                for (chunk[0..208], 0..) |*q, j| q.* = @truncate((i * 7 + j * 3 + seed) % 251);
                std.mem.writeInt(u16, chunk[208..210], scale_bits, .little);
            },
            .q3_k => {
                for (chunk[0..108], 0..) |*q, j| q.* = @truncate((i * 5 + j * 9 + seed) % 251);
                std.mem.writeInt(u16, chunk[108..110], scale_bits, .little);
            },
            .q2_k => {
                for (chunk[0..80], 0..) |*q, j| q.* = @truncate((i * 3 + j * 11 + seed) % 251);
                std.mem.writeInt(u16, chunk[80..82], scale_bits, .little);
                std.mem.writeInt(u16, chunk[82..84], min_bits, .little);
            },
            else => {},
        }
    }
}

fn tensorByteLen(kind: g.TensorKind, dims: []const u64) usize {
    var n: u64 = 1;
    for (dims) |d| n *= d;
    const blk = kind.block();
    return @intCast((n / blk.values) * blk.bytes);
}

/// Builds a complete valid synthetic dense GGUF v3 checkpoint buffer in `gpa`.
pub fn buildDenseGguf(gpa: std.mem.Allocator, spec: DenseSpec) ![]u8 {
    const TDesc = struct { name: []const u8, rank: u8, shape: [2]u64, kind: g.TensorKind, off: usize, len: usize };
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();

    var descs: std.ArrayList(TDesc) = .empty;
    var cursor: usize = 0;
    const addT = struct {
        fn push(al: std.mem.Allocator, list: *std.ArrayList(TDesc), cur: *usize, name: []const u8, shape: []const u64, kind: g.TensorKind) !void {
            cur.* = std.mem.alignForward(usize, cur.*, 32);
            const len = tensorByteLen(kind, shape);
            var sh: [2]u64 = .{ 1, 1 };
            @memcpy(sh[0..shape.len], shape);
            try list.append(al, .{ .name = name, .rank = @intCast(shape.len), .shape = sh, .kind = kind, .off = cur.*, .len = len });
            cur.* += len;
        }
    }.push;

    try addT(a, &descs, &cursor, "token_embd.weight", &.{ spec.hidden, spec.vocab }, spec.weight_kind);
    try addT(a, &descs, &cursor, "output_norm.weight", &.{spec.hidden}, spec.norm_kind);
    if (!spec.tied) try addT(a, &descs, &cursor, "output.weight", &.{ spec.hidden, spec.vocab }, spec.weight_kind);

    const q_dim: u64 = @as(u64, spec.heads) * spec.head_dim;
    const kv_dim: u64 = @as(u64, spec.kv_heads) * spec.head_dim;
    for (0..spec.layers) |l| {
        try addT(a, &descs, &cursor, try std.fmt.allocPrint(a, "blk.{d}.attn_norm.weight", .{l}), &.{spec.hidden}, spec.norm_kind);
        try addT(a, &descs, &cursor, try std.fmt.allocPrint(a, "blk.{d}.ffn_norm.weight", .{l}), &.{spec.hidden}, spec.norm_kind);
        try addT(a, &descs, &cursor, try std.fmt.allocPrint(a, "blk.{d}.attn_q.weight", .{l}), &.{ spec.hidden, q_dim }, spec.weight_kind);
        try addT(a, &descs, &cursor, try std.fmt.allocPrint(a, "blk.{d}.attn_k.weight", .{l}), &.{ spec.hidden, kv_dim }, spec.weight_kind);
        try addT(a, &descs, &cursor, try std.fmt.allocPrint(a, "blk.{d}.attn_v.weight", .{l}), &.{ spec.hidden, kv_dim }, spec.weight_kind);
        try addT(a, &descs, &cursor, try std.fmt.allocPrint(a, "blk.{d}.attn_output.weight", .{l}), &.{ q_dim, spec.hidden }, spec.weight_kind);
        if (spec.qk_norm) {
            try addT(a, &descs, &cursor, try std.fmt.allocPrint(a, "blk.{d}.attn_q_norm.weight", .{l}), &.{spec.head_dim}, spec.norm_kind);
            try addT(a, &descs, &cursor, try std.fmt.allocPrint(a, "blk.{d}.attn_k_norm.weight", .{l}), &.{spec.head_dim}, spec.norm_kind);
        }
        try addT(a, &descs, &cursor, try std.fmt.allocPrint(a, "blk.{d}.ffn_gate.weight", .{l}), &.{ spec.hidden, spec.intermediate }, spec.weight_kind);
        try addT(a, &descs, &cursor, try std.fmt.allocPrint(a, "blk.{d}.ffn_up.weight", .{l}), &.{ spec.hidden, spec.intermediate }, spec.weight_kind);
        try addT(a, &descs, &cursor, try std.fmt.allocPrint(a, "blk.{d}.ffn_down.weight", .{l}), &.{ spec.intermediate, spec.hidden }, spec.weight_kind);
    }
    if (spec.omit) |name| {
        const at = for (descs.items, 0..) |d, i| {
            if (std.mem.eql(u8, d.name, name)) break i;
        } else return error.NoTensorToOmit;
        _ = descs.orderedRemove(at);
    }

    var n_kv: u64 = 14;
    if (spec.rope_scaling != null) n_kv += 1;
    if (spec.rope_factor != null) n_kv += 1;
    if (spec.sliding_window != null) n_kv += 1;
    if (spec.sliding_pattern != null or spec.pattern_items != null) n_kv += 1;
    if (spec.split_count != null) n_kv += 1;
    if (spec.chat_template != null) n_kv += 1;
    var b = try Builder.init(gpa, descs.items.len, n_kv);
    errdefer b.deinit();

    try b.kvString("general.architecture", spec.arch);
    try b.kvU32(try std.fmt.allocPrint(a, "{s}.block_count", .{spec.arch}), spec.layers);
    try b.kvU32(try std.fmt.allocPrint(a, "{s}.embedding_length", .{spec.arch}), spec.hidden);
    try b.kvU32(try std.fmt.allocPrint(a, "{s}.feed_forward_length", .{spec.arch}), spec.intermediate);
    try b.kvU32(try std.fmt.allocPrint(a, "{s}.attention.head_count", .{spec.arch}), spec.heads);
    try b.kvU32(try std.fmt.allocPrint(a, "{s}.attention.head_count_kv", .{spec.arch}), spec.kv_heads);
    try b.kvU32(try std.fmt.allocPrint(a, "{s}.attention.key_length", .{spec.arch}), spec.head_dim);
    try b.kvU32(try std.fmt.allocPrint(a, "{s}.context_length", .{spec.arch}), spec.context);
    try b.kvF32(try std.fmt.allocPrint(a, "{s}.rope.freq_base", .{spec.arch}), 10000.0);
    try b.kvF32(try std.fmt.allocPrint(a, "{s}.attention.layer_norm_rms_epsilon", .{spec.arch}), 1e-5);
    try b.kvString("tokenizer.ggml.model", spec.tok_model);
    try b.kvU32("tokenizer.ggml.bos_token_id", 0);
    try b.kvU32("tokenizer.ggml.eos_token_id", 1);
    try b.kvArrayHeader("tokenizer.ggml.tokens", .string, spec.vocab);
    for (0..spec.vocab) |i| {
        const piece = if (i == 0) "<|bos|>" else if (i == 1) "<|eos|>" else try std.fmt.allocPrint(a, "t{d}", .{i});
        try b.string(piece);
    }
    for ([_]?g.Value{ spec.rope_scaling, spec.rope_factor, spec.sliding_window, spec.sliding_pattern }, [_][]const u8{ "rope.scaling.type", "rope.scaling.factor", "attention.sliding_window", "attention.sliding_window_pattern" }) |maybe, key| {
        if (maybe) |value| {
            const name = try std.fmt.allocPrint(a, "{s}.{s}", .{ spec.arch, key });
            switch (value) {
                .string => |v| try b.kvString(name, v),
                .float32 => |v| try b.kvF32(name, v),
                .uint32 => |v| try b.kvU32(name, v),
                else => unreachable,
            }
        }
    }
    if (spec.pattern_items) |items| {
        try b.kvArrayHeader(try std.fmt.allocPrint(a, "{s}.attention.sliding_window_pattern", .{spec.arch}), spec.pattern_kind, items.len);
        for (items) |v| if (spec.pattern_kind == .boolean) try b.int(u8, @intCast(v)) else try b.int(u32, v);
    }
    if (spec.split_count) |sc| try b.kvU32("split.count", sc);
    if (spec.chat_template) |ct| try b.kvString("tokenizer.chat_template", ct);

    for (descs.items) |d| try b.tensorInfo(d.name, d.shape[0..d.rank], d.kind, d.off);
    try b.alignData(32);
    const data_start = b.buf.items.len;
    try b.buf.appendNTimes(gpa, 0, cursor);
    for (descs.items, 0..) |d, i| {
        fillValidQuant(d.kind, b.buf.items[data_start + d.off ..][0..d.len], @intCast(i + 1));
    }
    return b.buf.toOwnedSlice(gpa);
}

test "GGUF admit: admits llama, mistral, qwen2 and qwen3 across dense and quantized dtypes" {
    const gpa = t.allocator;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();

    const cases = [_]struct { arch: []const u8, model_type: []const u8, kind: g.TensorKind, tied: bool, qk: bool }{
        .{ .arch = "llama", .model_type = "llama", .kind = .q8_0, .tied = false, .qk = false },
        .{ .arch = "mistral", .model_type = "mistral", .kind = .q4_k, .tied = false, .qk = false },
        .{ .arch = "qwen2", .model_type = "qwen2", .kind = .q6_k, .tied = true, .qk = false },
        .{ .arch = "qwen3", .model_type = "qwen3", .kind = .bf16, .tied = false, .qk = true },
        .{ .arch = "llama", .model_type = "llama", .kind = .f16, .tied = true, .qk = false },
        .{ .arch = "qwen3", .model_type = "qwen3", .kind = .q5_k, .tied = false, .qk = true },
    };
    for (cases) |c| {
        const bytes = try buildDenseGguf(gpa, .{ .arch = c.arch, .weight_kind = c.kind, .tied = c.tied, .qk_norm = c.qk, .chat_template = "{{ messages[0].content }}" });
        defer gpa.free(bytes);
        var problem: []const u8 = "";
        const info = try admit.inspectBytes(a, gpa, bytes, &problem);
        try t.expectEqualStrings(c.model_type, info.model_type);
        try t.expectEqual(c.tied, info.tied_embeddings);
        try t.expect(info.has_chat_template);
        try t.expectEqual(@as(u32, 256), info.hidden);
        try t.expectEqual(@as(u32, 16), info.vocab_size);
    }
}

test "GGUF admit: refuses unsupported architecture, quant type, split files and missing tensors by name" {
    const gpa = t.allocator;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var problem: []const u8 = "";

    // Unsupported architecture
    const bad_arch = try buildDenseGguf(gpa, .{ .arch = "rwkv6", .weight_kind = .q8_0 });
    defer gpa.free(bad_arch);
    try t.expectError(error.Refused, admit.inspectBytes(a, gpa, bad_arch, &problem));
    try t.expect(std.mem.indexOf(u8, problem, "rwkv6") != null);
    try t.expect(std.mem.indexOf(u8, problem, "supported:") != null);

    // Split GGUF
    const split = try buildDenseGguf(gpa, .{ .arch = "llama", .split_count = 2 });
    defer gpa.free(split);
    try t.expectError(error.Refused, admit.inspectBytes(a, gpa, split, &problem));
    try t.expect(std.mem.indexOf(u8, problem, "split.count=2") != null);

    // Unsupported known quant kind (q8_k)
    const bad_q = try buildDenseGguf(gpa, .{ .arch = "llama", .weight_kind = .q8_k });
    defer gpa.free(bad_q);
    try t.expectError(error.Refused, admit.inspectBytes(a, gpa, bad_q, &problem));
    try t.expect(std.mem.indexOf(u8, problem, "q8_k") != null);
    try t.expect(std.mem.indexOf(u8, problem, "token_embd.weight") != null);

    // Quantized 1D norm tensor
    const bad_norm = try buildDenseGguf(gpa, .{ .arch = "llama", .norm_kind = .q8_0 });
    defer gpa.free(bad_norm);
    try t.expectError(error.Refused, admit.inspectBytes(a, gpa, bad_norm, &problem));
    try t.expect(std.mem.indexOf(u8, problem, "norm") != null);

    // Unsupported tokenizer model
    const bad_tok = try buildDenseGguf(gpa, .{ .arch = "llama", .tok_model = "wordpiece" });
    defer gpa.free(bad_tok);
    try t.expectError(error.Refused, admit.inspectBytes(a, gpa, bad_tok, &problem));
    try t.expect(std.mem.indexOf(u8, problem, "wordpiece") != null);

    // Unknown raw GGML type 23 (IQ4_XS) on disk via inspectFile (verifies FileUnsupported safety)
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var raw_iq = @import("gguf_test_fixture.zig").Fixture.init(1, 0);
    raw_iq.tensor("blk.0.ffn_gate.weight", &.{ 256, 256 }, .q4_k, 0);
    raw_iq.set(u32, raw_iq.len - 12, 23);
    raw_iq.finish(32, 0);
    try tmp.dir.writeFile(t.io, .{ .sub_path = "iq4xs.gguf", .data = raw_iq.slice() });
    const iq_path = try tmp.dir.realPathFileAlloc(t.io, "iq4xs.gguf", a);
    try t.expectError(error.Refused, admit.inspectFile(a, gpa, t.io, iq_path, &problem));
    try t.expect(std.mem.indexOf(u8, problem, "blk.0.ffn_gate.weight") != null);
    try t.expect(std.mem.indexOf(u8, problem, "iq4_xs") != null);

    // Missing file on disk
    try t.expectError(error.Refused, admit.inspectFile(a, gpa, t.io, "/no/such/model.gguf", &problem));
    try t.expect(std.mem.indexOf(u8, problem, "not found") != null);
}

test "GGUF admit: qwen3 missing either q/k norm in any layer refuses by name and other dense families may omit both" {
    const gpa = t.allocator;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var problem: []const u8 = "";

    const complete = try buildDenseGguf(gpa, .{ .arch = "qwen3", .layers = 2, .qk_norm = true });
    defer gpa.free(complete);
    const info = try admit.inspectBytes(a, gpa, complete, &problem);
    try t.expectEqual(admit.Architecture.qwen3, info.architecture);

    for ([_][]const u8{ "blk.0.attn_q_norm.weight", "blk.0.attn_k_norm.weight", "blk.1.attn_q_norm.weight", "blk.1.attn_k_norm.weight" }) |name| {
        const bytes = try buildDenseGguf(gpa, .{ .arch = "qwen3", .layers = 2, .qk_norm = true, .omit = name });
        defer gpa.free(bytes);
        try t.expectError(error.Refused, admit.inspectBytes(a, gpa, bytes, &problem));
        try t.expectEqualStrings(try std.fmt.allocPrint(a, "GGUF: missing required tensor '{s}'", .{name}), problem);
    }

    const bare = try buildDenseGguf(gpa, .{ .arch = "qwen3" });
    defer gpa.free(bare);
    try t.expectError(error.Refused, admit.inspectBytes(a, gpa, bare, &problem));
    try t.expectEqualStrings("GGUF: missing required tensor 'blk.0.attn_q_norm.weight'", problem);

    for ([_][]const u8{ "llama", "mistral", "qwen2" }) |arch| {
        for ([_]bool{ false, true }) |qk_norm| {
            const bytes = try buildDenseGguf(gpa, .{ .arch = arch, .qk_norm = qk_norm });
            defer gpa.free(bytes);
            const other = try admit.inspectBytes(a, gpa, bytes, &problem);
            try t.expectEqualStrings(arch, other.gguf_architecture);
        }
    }
}

test "GGUF admit: refuses every malformed gguf fixture cleanly with zero panics" {
    const gpa = t.allocator;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const fixtures = [_][]const u8{
        "zig/tests/fixtures/malformed/gguf-array-count.gguf",
        "zig/tests/fixtures/malformed/gguf-key-length.gguf",
        "zig/tests/fixtures/malformed/gguf-metadata-count.gguf",
        "zig/tests/fixtures/malformed/gguf-offset-past-eof.gguf",
        "zig/tests/fixtures/malformed/gguf-rank.gguf",
        "zig/tests/fixtures/malformed/gguf-shape-overflow.gguf",
        "zig/tests/fixtures/malformed/gguf-string-length.gguf",
        "zig/tests/fixtures/malformed/gguf-tensor-count.gguf",
        "zig/tests/fixtures/malformed/gguf-truncated-header.gguf",
    };
    for (fixtures) |path| {
        const bytes = std.Io.Dir.cwd().readFileAlloc(t.io, path, a, .limited(1 << 20)) catch continue;
        var problem: []const u8 = "";
        try t.expectError(error.Refused, admit.inspectBytes(a, gpa, bytes, &problem));
        try t.expect(std.mem.startsWith(u8, problem, "GGUF"));
    }
}

fn loadTrial(a: std.mem.Allocator, bytes: []const u8) !void {
    var doc = try g.Document.parse(a, bytes, .{});
    defer doc.deinit();
    var problem: []const u8 = "";
    var loaded = try loader.Loaded.loadFromDocument(a, &doc, a, &problem);
    defer loaded.deinit();
    try t.expect(loaded.get("model.embed_tokens.weight") != null);
    try t.expect(loaded.get("model.layers.0.self_attn.q_proj.weight") != null);
    try t.expect(loaded.lmHead() != null);
}

test "GGUF loader: canonical mapping and OOM cleanup release every allocation" {
    const gpa = t.allocator;
    const bytes = try buildDenseGguf(gpa, .{ .arch = "qwen3", .weight_kind = .q4_k, .qk_norm = true, .tied = true });
    defer gpa.free(bytes);
    var fixed = t.FailingAllocator.init(gpa, .{ .resize_fail_index = 0 });
    try t.checkAllAllocationFailures(fixed.allocator(), loadTrial, .{bytes});
    try t.expectEqual(fixed.allocated_bytes, fixed.freed_bytes);
}

test "GGUF admit V2: unscaled architectures preserve admission and unsupported RoPE modes refuse" {
    const a = t.allocator;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    for ([_][]const u8{ "llama", "mistral", "qwen2", "qwen3" }) |arch| {
        const qk_norm = std.mem.eql(u8, arch, "qwen3");
        var expected: ?admit.Admitted = null;
        for ([_]?g.Value{ null, .{ .string = "none" } }) |mode| {
            const bytes = try buildDenseGguf(a, .{ .arch = arch, .qk_norm = qk_norm, .rope_scaling = mode, .rope_factor = .{ .float32 = 1 } });
            defer a.free(bytes);
            var doc = try g.Document.parse(a, bytes, .{});
            defer doc.deinit();
            var problem: []const u8 = "";
            const info = try admit.inspectDocument(arena.allocator(), &doc, &problem);
            if (expected) |prior| try t.expectEqualDeep(prior, info) else expected = info;
        }
        for ([_][]const u8{ "linear", "yarn", "longrope", "", "unknown" }) |mode| {
            const bytes = try buildDenseGguf(a, .{ .arch = arch, .qk_norm = qk_norm, .rope_scaling = .{ .string = mode }, .rope_factor = .{ .float32 = 8 } });
            defer a.free(bytes);
            var doc = try g.Document.parse(a, bytes, .{});
            defer doc.deinit();
            var problem: []const u8 = "";
            try t.expectError(error.Refused, admit.inspectDocument(arena.allocator(), &doc, &problem));
            try t.expect(std.mem.indexOf(u8, problem, "rope.scaling.type") != null);
            try t.expect(std.mem.indexOf(u8, problem, mode) != null);
        }
    }
}

test "GGUF admit V2: attention.sliding_window is kept when it can hide a key, and malformed or per-layer windows refuse" {
    const a = t.allocator;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const Case = struct { window: ?g.Value, pattern: ?g.Value = null, keys: ?u32 = null, refused: ?[]const u8 = null };
    const cases = [_]Case{
        .{ .window = null },
        .{ .window = .{ .uint32 = 0 } },
        .{ .window = .{ .uint32 = 4 }, .keys = 4 },
        .{ .window = .{ .uint32 = 511 }, .keys = 511 },
        .{ .window = .{ .uint32 = 512 }, .pattern = .{ .uint32 = 6 } },
        .{ .window = .{ .uint32 = 4 }, .pattern = .{ .uint32 = 6 }, .refused = "attention.sliding_window_pattern" },
        .{ .window = .{ .string = "4" }, .refused = "attention.sliding_window'" },
        .{ .window = .{ .float32 = 4 }, .refused = "attention.sliding_window'" },
    };
    for ([_][]const u8{ "llama", "mistral", "qwen2", "qwen3" }) |arch| {
        for (cases) |c| {
            const bytes = try buildDenseGguf(a, .{ .arch = arch, .context = 512, .qk_norm = std.mem.eql(u8, arch, "qwen3"), .sliding_window = c.window, .sliding_pattern = c.pattern });
            defer a.free(bytes);
            var problem: []const u8 = "";
            const info = admit.inspectBytes(arena.allocator(), a, bytes, &problem);
            if (c.refused) |key| {
                try t.expectError(error.Refused, info);
                try t.expect(std.mem.indexOf(u8, problem, key) != null);
            } else {
                try t.expectEqual(c.keys, (try info).sliding_window);
            }
        }
    }
}

test "GGUF admit V2: malformed RoPE scaling type and factor refuse with metadata diagnostics" {
    const a = t.allocator;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const cases = [_]DenseSpec{
        .{ .rope_scaling = .{ .uint32 = 1 } },
        .{ .rope_scaling = .{ .string = "none" }, .rope_factor = .{ .string = "8" } },
        .{ .rope_factor = .{ .float32 = 0 } },
        .{ .rope_factor = .{ .float32 = -1 } },
        .{ .rope_factor = .{ .float32 = std.math.inf(f32) } },
        .{ .rope_factor = .{ .float32 = std.math.nan(f32) } },
    };
    for (cases, 0..) |spec, i| {
        const bytes = try buildDenseGguf(a, spec);
        defer a.free(bytes);
        var doc = try g.Document.parse(a, bytes, .{});
        defer doc.deinit();
        var problem: []const u8 = "";
        try t.expectError(error.Refused, admit.inspectDocument(arena.allocator(), &doc, &problem));
        try t.expect(std.mem.indexOf(u8, problem, if (i == 0) "rope.scaling.type" else "rope.scaling.factor") != null);
    }
}
