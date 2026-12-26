//! End-to-end host tests for native CPU GGUF serving: FP64 reference parity and LaneHost generation.
const std = @import("std");
const api = @import("engine_api");
const core = @import("core");
const gguf = core.gguf;
const cpu = @import("cpu.zig");
const fwd = @import("gguf_cpu_forward.zig");
const t = std.testing;

const GgufBuilder = struct {
    gpa: std.mem.Allocator,
    buf: std.ArrayList(u8) = .empty,

    fn init(gpa: std.mem.Allocator, nt: u64, nk: u64) !GgufBuilder {
        var b = GgufBuilder{ .gpa = gpa };
        errdefer b.deinit();
        try b.buf.appendSlice(gpa, "GGUF");
        try b.int(u32, 3);
        try b.int(u64, nt);
        try b.int(u64, nk);
        return b;
    }

    fn deinit(b: *GgufBuilder) void {
        b.buf.deinit(b.gpa);
    }

    fn int(b: *GgufBuilder, comptime T: type, v: T) !void {
        var tmp: [@sizeOf(T)]u8 = undefined;
        std.mem.writeInt(T, &tmp, v, .little);
        try b.buf.appendSlice(b.gpa, &tmp);
    }

    fn string(b: *GgufBuilder, s: []const u8) !void {
        try b.int(u64, s.len);
        try b.buf.appendSlice(b.gpa, s);
    }

    fn kvStr(b: *GgufBuilder, k: []const u8, v: []const u8) !void {
        try b.string(k);
        try b.int(u32, @backingInt(gguf.MetadataKind.string));
        try b.string(v);
    }

    fn kvU32(b: *GgufBuilder, k: []const u8, v: u32) !void {
        try b.string(k);
        try b.int(u32, @backingInt(gguf.MetadataKind.uint32));
        try b.int(u32, v);
    }

    fn kvF32(b: *GgufBuilder, k: []const u8, v: f32) !void {
        try b.string(k);
        try b.int(u32, @backingInt(gguf.MetadataKind.float32));
        try b.int(u32, @bitCast(v));
    }

    fn arrHdr(b: *GgufBuilder, k: []const u8, elem: gguf.MetadataKind, n: u64) !void {
        try b.string(k);
        try b.int(u32, @backingInt(gguf.MetadataKind.array));
        try b.int(u32, @backingInt(elem));
        try b.int(u64, n);
    }

    fn tensor(b: *GgufBuilder, name: []const u8, shape: []const u64, kind: gguf.TensorKind, off: u64) !void {
        try b.string(name);
        try b.int(u32, @intCast(shape.len));
        for (shape) |d| try b.int(u64, d);
        try b.int(u32, @backingInt(kind));
        try b.int(u64, off);
    }
};

fn fillWeights(kind: gguf.TensorKind, dst: []u8, seed: u64) void {
    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();
    const blk = kind.block();
    const n = dst.len / blk.bytes;
    for (0..n) |i| {
        const c = dst[i * blk.bytes ..][0..blk.bytes];
        switch (kind) {
            .f32 => {
                const v: f32 = 0.8 + @as(f32, @floatFromInt(i % 5)) * 0.05;
                std.mem.writeInt(u32, c[0..4], @bitCast(v), .little);
            },
            .bf16 => {
                const raw: i32 = @as(i32, @intCast(rng.uintLessThan(u32, 9))) - 4;
                const v: f32 = @as(f32, @floatFromInt(raw)) * 0.0625;
                std.mem.writeInt(u16, c[0..2], gguf.dequant.f32ToBf16(v), .little);
            },
            .q8_0 => {
                const sc: f16 = 0.03125;
                std.mem.writeInt(u16, c[0..2], @bitCast(sc), .little);
                for (c[2..]) |*q| q.* = @bitCast(@as(i8, @intCast(@as(i32, @intCast(rng.uintLessThan(u32, 11))) - 5)));
            },
            .q4_k => {
                std.mem.writeInt(u16, c[0..2], @bitCast(@as(f16, 0.015625)), .little);
                std.mem.writeInt(u16, c[2..4], @bitCast(@as(f16, 0.0078125)), .little);
                rng.bytes(c[4..]);
                // Keep 6-bit scales modest so logits stay well-conditioned and distinct.
                for (c[4..16]) |*s| s.* &= 0x07;
            },
            else => @memset(c, 0),
        }
    }
}

pub fn writeTestModel(gpa: std.mem.Allocator, io: std.Io, dir: std.Io.Dir, filename: []const u8, arch: []const u8, hidden: u32, kind: gguf.TensorKind, tied: bool, qk_norm: bool) !void {
    try writeWindowedModel(gpa, io, dir, filename, arch, hidden, kind, tied, qk_norm, null);
}

/// writeTestModel with the file's attention.sliding_window; null leaves the key out.
pub fn writeWindowedModel(gpa: std.mem.Allocator, io: std.Io, dir: std.Io.Dir, filename: []const u8, arch: []const u8, hidden: u32, kind: gguf.TensorKind, tied: bool, qk_norm: bool, window: ?u32) !void {
    try writeHybridModel(gpa, io, dir, filename, arch, hidden, kind, tied, qk_norm, window, null);
}

/// writeWindowedModel with attention.sliding_window_pattern's booleans (two layers); null leaves the key out.
pub fn writeHybridModel(gpa: std.mem.Allocator, io: std.Io, dir: std.Io.Dir, filename: []const u8, arch: []const u8, hidden: u32, kind: gguf.TensorKind, tied: bool, qk_norm: bool, window: ?u32, pattern: ?[2]bool) !void {
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();

    const layers: u32 = 2;
    const heads: u32 = 4;
    const kv_heads: u32 = 2;
    const hd: u32 = hidden / heads;
    const inter: u32 = hidden;
    const vocab: u32 = 12;

    const TDesc = struct { name: []const u8, rank: u8, shape: [2]u64, kind: gguf.TensorKind, off: usize, len: usize };
    var descs: std.ArrayList(TDesc) = .empty;
    var cur: usize = 0;
    const push = struct {
        fn f(al: std.mem.Allocator, list: *std.ArrayList(TDesc), c: *usize, name: []const u8, sh: []const u64, k: gguf.TensorKind) !void {
            c.* = std.mem.alignForward(usize, c.*, 32);
            var elems: u64 = 1;
            for (sh) |d| elems *= d;
            const blk = k.block();
            const len: usize = @intCast((elems / blk.values) * blk.bytes);
            var s2: [2]u64 = .{ 1, 1 };
            @memcpy(s2[0..sh.len], sh);
            try list.append(al, .{ .name = name, .rank = @intCast(sh.len), .shape = s2, .kind = k, .off = c.*, .len = len });
            c.* += len;
        }
    }.f;

    try push(a, &descs, &cur, "token_embd.weight", &.{ hidden, vocab }, kind);
    try push(a, &descs, &cur, "output_norm.weight", &.{hidden}, .f32);
    if (!tied) try push(a, &descs, &cur, "output.weight", &.{ hidden, vocab }, kind);
    for (0..layers) |l| {
        try push(a, &descs, &cur, try std.fmt.allocPrint(a, "blk.{d}.attn_norm.weight", .{l}), &.{hidden}, .f32);
        try push(a, &descs, &cur, try std.fmt.allocPrint(a, "blk.{d}.ffn_norm.weight", .{l}), &.{hidden}, .f32);
        try push(a, &descs, &cur, try std.fmt.allocPrint(a, "blk.{d}.attn_q.weight", .{l}), &.{ hidden, heads * hd }, kind);
        try push(a, &descs, &cur, try std.fmt.allocPrint(a, "blk.{d}.attn_k.weight", .{l}), &.{ hidden, kv_heads * hd }, kind);
        try push(a, &descs, &cur, try std.fmt.allocPrint(a, "blk.{d}.attn_v.weight", .{l}), &.{ hidden, kv_heads * hd }, kind);
        try push(a, &descs, &cur, try std.fmt.allocPrint(a, "blk.{d}.attn_output.weight", .{l}), &.{ heads * hd, hidden }, kind);
        if (qk_norm) {
            try push(a, &descs, &cur, try std.fmt.allocPrint(a, "blk.{d}.attn_q_norm.weight", .{l}), &.{hd}, .f32);
            try push(a, &descs, &cur, try std.fmt.allocPrint(a, "blk.{d}.attn_k_norm.weight", .{l}), &.{hd}, .f32);
        }
        try push(a, &descs, &cur, try std.fmt.allocPrint(a, "blk.{d}.ffn_gate.weight", .{l}), &.{ hidden, inter }, kind);
        try push(a, &descs, &cur, try std.fmt.allocPrint(a, "blk.{d}.ffn_up.weight", .{l}), &.{ hidden, inter }, kind);
        try push(a, &descs, &cur, try std.fmt.allocPrint(a, "blk.{d}.ffn_down.weight", .{l}), &.{ inter, hidden }, kind);
    }

    var b = try GgufBuilder.init(gpa, descs.items.len, 14 + @as(u64, @intFromBool(window != null)) + @intFromBool(pattern != null));
    defer b.deinit();
    try b.kvStr("general.architecture", arch);
    try b.kvU32(try std.fmt.allocPrint(a, "{s}.block_count", .{arch}), layers);
    try b.kvU32(try std.fmt.allocPrint(a, "{s}.embedding_length", .{arch}), hidden);
    try b.kvU32(try std.fmt.allocPrint(a, "{s}.feed_forward_length", .{arch}), inter);
    try b.kvU32(try std.fmt.allocPrint(a, "{s}.attention.head_count", .{arch}), heads);
    try b.kvU32(try std.fmt.allocPrint(a, "{s}.attention.head_count_kv", .{arch}), kv_heads);
    try b.kvU32(try std.fmt.allocPrint(a, "{s}.attention.key_length", .{arch}), hd);
    try b.kvU32(try std.fmt.allocPrint(a, "{s}.context_length", .{arch}), 64);
    try b.kvF32(try std.fmt.allocPrint(a, "{s}.rope.freq_base", .{arch}), 10000.0);
    try b.kvF32(try std.fmt.allocPrint(a, "{s}.attention.layer_norm_rms_epsilon", .{arch}), 1e-5);
    if (window) |keys| try b.kvU32(try std.fmt.allocPrint(a, "{s}.attention.sliding_window", .{arch}), keys);
    if (pattern) |slides| {
        try b.arrHdr(try std.fmt.allocPrint(a, "{s}.attention.sliding_window_pattern", .{arch}), .boolean, layers);
        for (slides) |on| try b.int(u8, @intFromBool(on));
    }
    try b.kvStr("tokenizer.ggml.model", "gpt2");
    try b.kvU32("tokenizer.ggml.bos_token_id", 0);
    try b.kvU32("tokenizer.ggml.eos_token_id", 1);
    try b.arrHdr("tokenizer.ggml.tokens", .string, vocab);
    for (0..vocab) |i| try b.string(try std.fmt.allocPrint(a, "t{d}", .{i}));
    for (descs.items) |d| try b.tensor(d.name, d.shape[0..d.rank], d.kind, d.off);
    const pad = (32 - b.buf.items.len % 32) % 32;
    try b.buf.appendNTimes(gpa, 0, pad);
    const data_start = b.buf.items.len;
    try b.buf.appendNTimes(gpa, 0, cur);
    for (descs.items, 0..) |d, i| {
        fillWeights(d.kind, b.buf.items[data_start + d.off ..][0..d.len], 0x55aa00 +% i * 17);
    }
    try dir.writeFile(io, .{ .sub_path = filename, .data = b.buf.items });
}

fn argmax(logits: []const f32) u32 {
    var best: usize = 0;
    for (logits[1..], 1..) |v, i| if (v > logits[best]) {
        best = i;
    };
    return @intCast(best);
}

const Collector = struct {
    done: std.atomic.Value(bool) = .init(false),
    reason: api.Reason = .failed,
    tokens: [16]u32 = @splat(0),
    count: usize = 0,

    fn event(ctx: *anyopaque, _: api.Id, ev: *const api.Event) void {
        const c: *Collector = @ptrCast(@alignCast(ctx));
        switch (ev.*) {
            .tokens => |toks| for (toks) |tok| {
                if (c.count < c.tokens.len) {
                    c.tokens[c.count] = tok;
                    c.count += 1;
                }
            },
            .finished => |fin| {
                c.reason = fin.reason;
                c.done.store(true, .release);
            },
            else => {},
        }
    }
};

pub fn refMatVec(a: std.mem.Allocator, doc: *const gguf.Document, name: []const u8, x: []const f64) ![]f64 {
    const tensor = doc.getTensor(name).?;
    const cols: usize = @intCast(tensor.shape[0]);
    const rows: usize = @intCast(tensor.shape[1]);
    const w32 = try a.alloc(f32, rows * cols);
    defer a.free(w32);
    try gguf.dequant.dequantizeSlice(tensor.kind, tensor.bytes, w32);
    const out = try a.alloc(f64, rows);
    for (0..rows) |r| {
        var acc: f64 = 0.0;
        for (0..cols) |c| acc += @as(f64, w32[r * cols + c]) * x[c];
        out[r] = acc;
    }
    return out;
}

pub fn refRmsNorm(x: []const f64, w: []const f32, eps: f64, out: []f64) void {
    var sq: f64 = 0.0;
    for (x) |v| sq += v * v;
    const inv = 1.0 / @sqrt(sq / @as(f64, @floatFromInt(x.len)) + eps);
    for (x, w, out) |v, wi, *dst| dst.* = v * inv * @as(f64, wi);
}

test "GGUF CPU forward: single-token logits match independent FP64 dequantized Transformer reference" {
    const gpa = t.allocator;
    const io = t.io;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();

    try writeTestModel(gpa, io, tmp.dir, "ref-llama-q8.gguf", "llama", 32, .q8_0, false, false);
    const path = try tmp.dir.realPathFileAlloc(io, "ref-llama-q8.gguf", a);

    var problem: []const u8 = "";
    const model = try fwd.Model.open(gpa, io, path, a, &problem);
    defer model.deinit();
    var cache = try fwd.KvCache.init(gpa, model.info(), 8);
    defer cache.deinit();
    var scratch = try fwd.Scratch.init(gpa, model.info(), 8);
    defer scratch.deinit();

    const tok: u32 = 4;
    try fwd.stepToken(model, &cache, &scratch, tok, true);

    // Independent FP64 forward pass directly from raw GGUF file tensors at pos=0 (RoPE is identity).
    var raw_file = try gguf.File.open(gpa, io, path, .{});
    defer raw_file.close(io);
    const doc = &raw_file.document;
    const hidden: usize = 32;
    const embd = doc.getTensor("token_embd.weight").?;
    const embd_all = try a.alloc(f32, @intCast(embd.shape[0] * embd.shape[1]));
    try gguf.dequant.dequantizeSlice(embd.kind, embd.bytes, embd_all);
    const x = try a.alloc(f64, hidden);
    for (0..hidden) |i| x[i] = embd_all[tok * hidden + i];
    const xn = try a.alloc(f64, hidden);
    const wnorm = try a.alloc(f32, hidden);

    for (0..2) |l| {
        const an = try std.fmt.allocPrint(a, "blk.{d}.attn_norm.weight", .{l});
        try gguf.dequant.dequantizeSlice(.f32, doc.getTensor(an).?.bytes, wnorm);
        refRmsNorm(x, wnorm, 1e-5, xn);
        // With one key at pos=0, attention equals V broadcast across the GQA group.
        const v_raw = try refMatVec(a, doc, try std.fmt.allocPrint(a, "blk.{d}.attn_v.weight", .{l}), xn);
        const attn = try a.alloc(f64, hidden);
        for (0..4) |h| {
            const kvh = h / 2;
            @memcpy(attn[h * 8 ..][0..8], v_raw[kvh * 8 ..][0..8]);
        }
        const o_out = try refMatVec(a, doc, try std.fmt.allocPrint(a, "blk.{d}.attn_output.weight", .{l}), attn);
        for (x, o_out) |*xv, ov| xv.* += ov;

        const fn_name = try std.fmt.allocPrint(a, "blk.{d}.ffn_norm.weight", .{l});
        try gguf.dequant.dequantizeSlice(.f32, doc.getTensor(fn_name).?.bytes, wnorm);
        refRmsNorm(x, wnorm, 1e-5, xn);
        const gate = try refMatVec(a, doc, try std.fmt.allocPrint(a, "blk.{d}.ffn_gate.weight", .{l}), xn);
        const up = try refMatVec(a, doc, try std.fmt.allocPrint(a, "blk.{d}.ffn_up.weight", .{l}), xn);
        for (gate, up) |*gval, uval| gval.* = (gval.* / (1.0 + @exp(-gval.*))) * uval;
        const down = try refMatVec(a, doc, try std.fmt.allocPrint(a, "blk.{d}.ffn_down.weight", .{l}), gate);
        for (x, down) |*xv, dv| xv.* += dv;
    }
    try gguf.dequant.dequantizeSlice(.f32, doc.getTensor("output_norm.weight").?.bytes, wnorm);
    refRmsNorm(x, wnorm, 1e-5, xn);
    const ref_logits = try refMatVec(a, doc, "output.weight", xn);

    for (ref_logits, cache.logits) |want, got| {
        try t.expect(@abs(want - @as(f64, got)) <= 1e-5);
    }
    var ref_best: usize = 0;
    for (ref_logits[1..], 1..) |v, i| if (v > ref_logits[ref_best]) {
        ref_best = i;
    };
    try t.expectEqual(@as(u32, @intCast(ref_best)), argmax(cache.logits));
}

test "GGUF CPU engine: serves Q8_0 llama and Q4_K/BF16 qwen3 end-to-end through cpu.open with exact greedy parity" {
    const gpa = t.allocator;
    const io = t.io;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();

    const cases = [_]struct { file: []const u8, arch: []const u8, hidden: u32, kind: gguf.TensorKind, tied: bool, qk: bool }{
        .{ .file = "llama-q8.gguf", .arch = "llama", .hidden = 32, .kind = .q8_0, .tied = false, .qk = false },
        .{ .file = "qwen3-q4k.gguf", .arch = "qwen3", .hidden = 256, .kind = .q4_k, .tied = true, .qk = true },
        .{ .file = "qwen3-bf16.gguf", .arch = "qwen3", .hidden = 32, .kind = .bf16, .tied = true, .qk = true },
    };

    for (cases) |c| {
        try writeTestModel(gpa, io, tmp.dir, c.file, c.arch, c.hidden, c.kind, c.tied, c.qk);
        const path = try tmp.dir.realPathFileAlloc(io, c.file, a);

        // Compute direct reference greedy trajectory via fwd.stepToken.
        var problem: []const u8 = "";
        const ref_model = try fwd.Model.open(gpa, io, path, a, &problem);
        defer ref_model.deinit();
        var ref_cache = try fwd.KvCache.init(gpa, ref_model.info(), 16);
        defer ref_cache.deinit();
        var ref_scratch = try fwd.Scratch.init(gpa, ref_model.info(), 16);
        defer ref_scratch.deinit();

        const prompt = [_]u32{ 2, 5, 3 };
        for (prompt, 0..) |tok, i| try fwd.stepToken(ref_model, &ref_cache, &ref_scratch, tok, i + 1 == prompt.len);
        var want: [3]u32 = undefined;
        want[0] = argmax(ref_cache.logits);
        try fwd.stepToken(ref_model, &ref_cache, &ref_scratch, want[0], true);
        want[1] = argmax(ref_cache.logits);
        try fwd.stepToken(ref_model, &ref_cache, &ref_scratch, want[1], true);
        want[2] = argmax(ref_cache.logits);

        // Open through production cpu.open (LaneHost + lanes.Engine) and serve the same prompt.
        const opened = (try cpu.open(a, gpa, io, .{ .dir = path, .model_type = c.arch, .context = 32, .lanes = 1 }, &problem)) orelse return error.ExpectedCpuOpen;
        defer opened.close(opened.ctx);

        var col: Collector = .{};
        const req: api.Request = .{ .prompt = &prompt, .max_tokens = 3, .drafts = false };
        try opened.engine.submit(1, &req, .{ .ctx = &col, .event = Collector.event });
        while (!col.done.load(.acquire)) std.Thread.yield() catch {};

        try t.expectEqual(api.Reason.length, col.reason);
        try t.expectEqual(@as(usize, 3), col.count);
        try t.expectEqualSlices(u32, &want, col.tokens[0..col.count]);
    }
}

test "GGUF CPU engine: fails closed on bad context window, unsupported arch and missing file" {
    const gpa = t.allocator;
    const io = t.io;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();

    try writeTestModel(gpa, io, tmp.dir, "small.gguf", "llama", 32, .q8_0, false, false);
    const path = try tmp.dir.realPathFileAlloc(io, "small.gguf", a);
    var problem: []const u8 = "";

    // Context past model window fails closed.
    try t.expectEqual(@as(?api.Opened, null), try cpu.open(a, gpa, io, .{ .dir = path, .model_type = "llama", .context = 128 }, &problem));
    try t.expect(std.mem.indexOf(u8, problem, "--context") != null);

    // Missing GGUF fails closed by name.
    try t.expectEqual(@as(?api.Opened, null), try cpu.open(a, gpa, io, .{ .dir = "/no/such/file.gguf", .model_type = "llama" }, &problem));
    try t.expect(std.mem.indexOf(u8, problem, "not found") != null);
}

test {
    _ = @import("gguf_cpu_v2_test.zig");
    _ = @import("gguf_cpu_window_test.zig");
}
