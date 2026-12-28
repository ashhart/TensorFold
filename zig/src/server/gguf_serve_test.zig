//! End-to-end server admission, HfText GGUF loading, Jinja rendering and witness checks.
const std = @import("std");
const core = @import("core");
const gguf = core.gguf;
const json = @import("json");
const hub = @import("hub.zig");
const gguf_refusal = @import("gguf_refusal.zig");
const HfText = @import("hf_text.zig").HfText;
const witness_parts = @import("witness_parts.zig");
const switch_text = @import("model_switch_text.zig");
const t = std.testing;

const Builder = struct {
    gpa: std.mem.Allocator,
    buf: std.ArrayList(u8) = .empty,

    fn init(gpa: std.mem.Allocator, nt: u64, nk: u64) !Builder {
        var b = Builder{ .gpa = gpa };
        errdefer b.deinit();
        try b.buf.appendSlice(gpa, "GGUF");
        try b.int(u32, 3);
        try b.int(u64, nt);
        try b.int(u64, nk);
        return b;
    }

    fn deinit(b: *Builder) void {
        b.buf.deinit(b.gpa);
    }

    fn int(b: *Builder, comptime T: type, v: T) !void {
        var tmp: [@sizeOf(T)]u8 = undefined;
        std.mem.writeInt(T, &tmp, v, .little);
        try b.buf.appendSlice(b.gpa, &tmp);
    }

    fn string(b: *Builder, s: []const u8) !void {
        try b.int(u64, s.len);
        try b.buf.appendSlice(b.gpa, s);
    }

    fn kvStr(b: *Builder, k: []const u8, v: []const u8) !void {
        try b.string(k);
        try b.int(u32, @backingInt(gguf.MetadataKind.string));
        try b.string(v);
    }

    fn kvU32(b: *Builder, k: []const u8, v: u32) !void {
        try b.string(k);
        try b.int(u32, @backingInt(gguf.MetadataKind.uint32));
        try b.int(u32, v);
    }

    fn kvF32(b: *Builder, k: []const u8, v: f32) !void {
        try b.string(k);
        try b.int(u32, @backingInt(gguf.MetadataKind.float32));
        try b.int(u32, @bitCast(v));
    }

    fn kvBool(b: *Builder, k: []const u8, v: bool) !void {
        try b.string(k);
        try b.int(u32, @backingInt(gguf.MetadataKind.boolean));
        try b.int(u8, @intFromBool(v));
    }

    fn arrHdr(b: *Builder, k: []const u8, elem: gguf.MetadataKind, n: u64) !void {
        try b.string(k);
        try b.int(u32, @backingInt(gguf.MetadataKind.array));
        try b.int(u32, @backingInt(elem));
        try b.int(u64, n);
    }

    fn tensor(b: *Builder, name: []const u8, shape: []const u64, kind: gguf.TensorKind, off: u64) !void {
        try b.string(name);
        try b.int(u32, @intCast(shape.len));
        for (shape) |d| try b.int(u64, d);
        try b.int(u32, @backingInt(kind));
        try b.int(u64, off);
    }
};

fn buildServerGguf(gpa: std.mem.Allocator, arch: []const u8, spm_scores: bool, chat_template: ?[]const u8) ![]u8 {
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();

    const hidden: u64 = 32;
    const inter: u64 = 32;
    const heads: u64 = 2;
    const kv_heads: u64 = 2;
    const hd: u64 = 16;

    // Build vocabulary: 263 tokens for GPT-2 BPE or 266 tokens for SPM score-ranked BPE.
    var pieces: std.ArrayList([]const u8) = .empty;
    var types: std.ArrayList(i32) = .empty;
    var scores: std.ArrayList(f32) = .empty;
    var merges: std.ArrayList([]const u8) = .empty;

    if (!spm_scores) {
        for (0..256) |byte| {
            var tmp: [4]u8 = undefined;
            const n = std.unicode.utf8Encode(gguf.tokenizer_codec.byte_to_cp[byte], &tmp) catch unreachable;
            try pieces.append(a, try a.dupe(u8, tmp[0..n]));
            try types.append(a, 1);
            try scores.append(a, 0.0);
        }
        for ([_][]const u8{ "he", "ll", "llo", "hello", "<|bos|>", "<|im_start|>", "<|im_end|>" }) |p| {
            try pieces.append(a, p);
            try types.append(a, if (p[0] == '<') 3 else 1);
            try scores.append(a, 0.0);
        }
        for ([_][]const u8{ "h e", "l l", "ll o", "he llo" }) |m| try merges.append(a, m);
    } else {
        try pieces.append(a, "<unk>");
        try types.append(a, 2);
        try scores.append(a, 0.0);
        try pieces.append(a, "<s>");
        try types.append(a, 3);
        try scores.append(a, 0.0);
        try pieces.append(a, "</s>");
        try types.append(a, 3);
        try scores.append(a, 0.0);
        for (0..256) |byte| {
            try pieces.append(a, try std.fmt.allocPrint(a, "<0x{X:0>2}>", .{byte}));
            try types.append(a, 6);
            try scores.append(a, 0.0);
        }
        const spm = [_]struct { []const u8, f32 }{
            .{ "\xE2\x96\x81", -10.0 },
            .{ "h", -10.0 },
            .{ "i", -10.0 },
            .{ "\xE2\x96\x81h", -2.0 },
            .{ "\xE2\x96\x81hi", -1.0 },
        };
        for (spm) |s| {
            try pieces.append(a, s[0]);
            try types.append(a, 1);
            try scores.append(a, s[1]);
        }
    }

    const vocab: u64 = pieces.items.len;
    const TDesc = struct { name: []const u8, rank: u8, shape: [2]u64, kind: gguf.TensorKind, off: usize, len: usize };
    var descs: std.ArrayList(TDesc) = .empty;
    var cur: usize = 0;
    const addT = struct {
        fn push(al: std.mem.Allocator, list: *std.ArrayList(TDesc), c: *usize, name: []const u8, shape: []const u64, kind: gguf.TensorKind) !void {
            c.* = std.mem.alignForward(usize, c.*, 32);
            var n: u64 = 1;
            for (shape) |d| n *= d;
            const blk = kind.block();
            const len: usize = @intCast((n / blk.values) * blk.bytes);
            var sh: [2]u64 = .{ 1, 1 };
            @memcpy(sh[0..shape.len], shape);
            try list.append(al, .{ .name = name, .rank = @intCast(shape.len), .shape = sh, .kind = kind, .off = c.*, .len = len });
            c.* += len;
        }
    }.push;

    try addT(a, &descs, &cur, "token_embd.weight", &.{ hidden, vocab }, .q8_0);
    try addT(a, &descs, &cur, "output_norm.weight", &.{hidden}, .f32);
    try addT(a, &descs, &cur, "blk.0.attn_norm.weight", &.{hidden}, .f32);
    try addT(a, &descs, &cur, "blk.0.ffn_norm.weight", &.{hidden}, .f32);
    try addT(a, &descs, &cur, "blk.0.attn_q.weight", &.{ hidden, heads * hd }, .q8_0);
    try addT(a, &descs, &cur, "blk.0.attn_k.weight", &.{ hidden, kv_heads * hd }, .q8_0);
    try addT(a, &descs, &cur, "blk.0.attn_v.weight", &.{ hidden, kv_heads * hd }, .q8_0);
    try addT(a, &descs, &cur, "blk.0.attn_output.weight", &.{ heads * hd, hidden }, .q8_0);
    if (std.mem.eql(u8, arch, "qwen3")) {
        try addT(a, &descs, &cur, "blk.0.attn_q_norm.weight", &.{hd}, .f32);
        try addT(a, &descs, &cur, "blk.0.attn_k_norm.weight", &.{hd}, .f32);
    }
    try addT(a, &descs, &cur, "blk.0.ffn_gate.weight", &.{ hidden, inter }, .q8_0);
    try addT(a, &descs, &cur, "blk.0.ffn_up.weight", &.{ hidden, inter }, .q8_0);
    try addT(a, &descs, &cur, "blk.0.ffn_down.weight", &.{ inter, hidden }, .q8_0);

    var n_kv: u64 = 17;
    if (!spm_scores) n_kv += 2 else n_kv += 3;
    if (chat_template != null) n_kv += 1;

    var b = try Builder.init(gpa, descs.items.len, n_kv);
    errdefer b.deinit();
    try b.kvStr("general.architecture", arch);
    try b.kvU32(try std.fmt.allocPrint(a, "{s}.block_count", .{arch}), 1);
    try b.kvU32(try std.fmt.allocPrint(a, "{s}.embedding_length", .{arch}), @intCast(hidden));
    try b.kvU32(try std.fmt.allocPrint(a, "{s}.feed_forward_length", .{arch}), @intCast(inter));
    try b.kvU32(try std.fmt.allocPrint(a, "{s}.attention.head_count", .{arch}), @intCast(heads));
    try b.kvU32(try std.fmt.allocPrint(a, "{s}.attention.head_count_kv", .{arch}), @intCast(kv_heads));
    try b.kvU32(try std.fmt.allocPrint(a, "{s}.attention.key_length", .{arch}), @intCast(hd));
    try b.kvU32(try std.fmt.allocPrint(a, "{s}.context_length", .{arch}), 256);
    try b.kvF32(try std.fmt.allocPrint(a, "{s}.rope.freq_base", .{arch}), 10000.0);
    try b.kvF32(try std.fmt.allocPrint(a, "{s}.attention.layer_norm_rms_epsilon", .{arch}), 1e-5);
    try b.kvStr("tokenizer.ggml.model", if (spm_scores) "llama" else "gpt2");
    try b.kvU32("tokenizer.ggml.bos_token_id", if (spm_scores) 1 else 260);
    try b.kvU32("tokenizer.ggml.eos_token_id", if (spm_scores) 2 else 262);
    try b.kvBool("tokenizer.ggml.add_bos_token", spm_scores);
    try b.kvBool("tokenizer.ggml.add_eos_token", false);
    try b.arrHdr("tokenizer.ggml.tokens", .string, pieces.items.len);
    for (pieces.items) |p| try b.string(p);
    try b.arrHdr("tokenizer.ggml.token_type", .int32, types.items.len);
    for (types.items) |ty| try b.int(i32, ty);
    if (!spm_scores) {
        try b.kvStr("tokenizer.ggml.pre", "qwen2");
        try b.arrHdr("tokenizer.ggml.merges", .string, merges.items.len);
        for (merges.items) |m| try b.string(m);
    } else {
        try b.kvU32("tokenizer.ggml.unk_token_id", 0);
        try b.kvBool("tokenizer.ggml.add_space_prefix", true);
        try b.arrHdr("tokenizer.ggml.scores", .float32, scores.items.len);
        for (scores.items) |sc| try b.int(u32, @bitCast(sc));
    }
    if (chat_template) |ct| try b.kvStr("tokenizer.chat_template", ct);

    for (descs.items) |d| try b.tensor(d.name, d.shape[0..d.rank], d.kind, d.off);
    const pad = (32 - b.buf.items.len % 32) % 32;
    try b.buf.appendNTimes(gpa, 0, pad);
    const data_start = b.buf.items.len;
    try b.buf.appendNTimes(gpa, 0, cur);
    for (descs.items) |d| {
        const dst = b.buf.items[data_start + d.off ..][0..d.len];
        if (d.kind == .f32) {
            for (0..d.len / 4) |i| std.mem.writeInt(u32, dst[i * 4 ..][0..4], @bitCast(@as(f32, 1.0)), .little);
        } else {
            const blocks = d.len / 34;
            for (0..blocks) |bi| std.mem.writeInt(u16, dst[bi * 34 ..][0..2], @bitCast(@as(f16, 0.25)), .little);
        }
    }
    return b.buf.toOwnedSlice(gpa);
}

/// Writes `data` as `name` under `dir` and returns its real path, as `hub.resolve` hands it to the server.
fn placed(a: std.mem.Allocator, dir: std.Io.Dir, name: []const u8, data: []const u8) ![]const u8 {
    try dir.writeFile(t.io, .{ .sub_path = name, .data = data });
    return dir.realPathFileAlloc(t.io, name, a);
}

/// The identity `--allow-switch` pins at startup for a server whose checkpoint is the GGUF at `path`.
fn liveIdentity(a: std.mem.Allocator, path: []const u8) !switch_text.Identity {
    var problem: []const u8 = "";
    const hf = try HfText.load(t.allocator, t.io, path, null, a, &problem);
    defer hf.deinit();
    return switch_text.capture(a, t.io, .{ .text = hf.text(), .tokenizer = try hf.identity(a), .dir = path });
}

test "GGUF serve: hub admits valid GGUF checkpoints, detects model_type and refuses invalid ones" {
    const gpa = t.allocator;
    const io = t.io;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();

    const qwen_bytes = try buildServerGguf(gpa, "qwen3", false, null);
    defer gpa.free(qwen_bytes);
    try tmp.dir.writeFile(io, .{ .sub_path = "qwen3.gguf", .data = qwen_bytes });
    const qwen_path = try tmp.dir.realPathFileAlloc(io, "qwen3.gguf", a);

    var problem: []const u8 = "";
    const resolved = (try hub.resolve(a, io, null, qwen_path, &problem)) orelse return error.ExpectedAdmitted;
    try t.expectEqualStrings(qwen_path, resolved);
    try t.expectEqualStrings("qwen3", (try gguf_refusal.modelType(a, io, qwen_path, &problem)).?);

    // Unsupported architecture fails closed naming the architecture.
    const bad_arch = try buildServerGguf(gpa, "mamba2", false, null);
    defer gpa.free(bad_arch);
    try tmp.dir.writeFile(io, .{ .sub_path = "mamba.gguf", .data = bad_arch });
    const bad_path = try tmp.dir.realPathFileAlloc(io, "mamba.gguf", a);
    try t.expectEqual(@as(?[]const u8, null), try hub.resolve(a, io, null, bad_path, &problem));
    try t.expect(std.mem.indexOf(u8, problem, "mamba2") != null);

    // Truncated file fails closed cleanly.
    try tmp.dir.writeFile(io, .{ .sub_path = "broken.gguf", .data = "GGUF\x03\x00\x00\x00" });
    const broken_path = try tmp.dir.realPathFileAlloc(io, "broken.gguf", a);
    try t.expectEqual(@as(?[]const u8, null), try hub.resolve(a, io, null, broken_path, &problem));
    try t.expect(std.mem.indexOf(u8, problem, "truncated") != null);
}

test "GGUF serve: HfText loads BPE and SPM GGUF tokenizers, Jinja templates, overrides and witness stamps" {
    const gpa = t.allocator;
    const io = t.io;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();

    const tmpl = "{{ bos_token }}{%- for m in messages -%}<|im_start|>{{ m.content }}<|im_end|>{%- endfor -%}";
    const bpe_bytes = try buildServerGguf(gpa, "qwen2", false, tmpl);
    defer gpa.free(bpe_bytes);
    try tmp.dir.writeFile(io, .{ .sub_path = "bpe.gguf", .data = bpe_bytes });
    const bpe_path = try tmp.dir.realPathFileAlloc(io, "bpe.gguf", a);

    var problem: []const u8 = "";
    const hf = try HfText.load(gpa, io, bpe_path, null, a, &problem);
    defer hf.deinit();
    try t.expectEqualStrings("the GGUF checkpoint's", hf.renderer());
    try t.expectEqualSlices(u32, &.{262}, hf.text().eosIds());

    const msgs = (try json.parse(a, "[{\"role\":\"user\",\"content\":\"hello\"}]")).ok;
    const rendered = try hf.text().render(a, msgs, .{}, &problem);
    try t.expectEqualStrings("<|bos|><|im_start|>hello<|im_end|>", rendered.text);
    const ids = try rendered.encode(hf.text(), a, &problem);
    try t.expectEqualSlices(u32, &.{ 260, 261, 259, 262 }, ids);

    // Witness stamps single-file GGUF cleanly.
    const w = try witness_parts.Text.stamp(gpa, io, bpe_path, null);
    defer w.deinit();
    try t.expectEqual(@as(usize, 1), w.labels.len);
    try t.expectEqualStrings("checkpoint.gguf", w.labels[0]);
    const digest = try w.digest(io, null);
    try t.expect(!std.mem.allEqual(u8, &digest, 0));

    // Switch text identity resolves GGUF cleanly.
    const sw_id = (try switch_text.resolve(a, gpa, io, bpe_path, "qwen2", false)).?;
    try t.expectEqualSlices(u32, &.{262}, sw_id.eos);
    try t.expectEqualStrings(tmpl, sw_id.template);

    // Score-ranked SPM BPE GGUF loads cleanly with --chat-template override and provenance masking.
    const spm_bytes = try buildServerGguf(gpa, "llama", true, null);
    defer gpa.free(spm_bytes);
    try tmp.dir.writeFile(io, .{ .sub_path = "spm.gguf", .data = spm_bytes });
    try tmp.dir.writeFile(io, .{ .sub_path = "override.jinja", .data = "{{ bos_token }}{{ messages[0].content }}{{ eos_token }}" });
    const spm_path = try tmp.dir.realPathFileAlloc(io, "spm.gguf", a);
    const ov_path = try tmp.dir.realPathFileAlloc(io, "override.jinja", a);

    const spm_hf = try HfText.load(gpa, io, spm_path, ov_path, a, &problem);
    defer spm_hf.deinit();
    try t.expectEqualStrings("the --chat-template file", spm_hf.renderer());
    try t.expectEqualSlices(u32, &.{2}, spm_hf.text().eosIds());
    const spm_msgs = (try json.parse(a, "[{\"role\":\"user\",\"content\":\"hi\"}]")).ok;
    const spm_rendered = try spm_hf.text().render(a, spm_msgs, .{}, &problem);
    try t.expectEqualStrings("<s>hi</s>", spm_rendered.text);
    const spm_ids = try spm_rendered.encode(spm_hf.text(), a, &problem);
    try t.expectEqualSlices(u32, &.{ 1, 263, 2 }, spm_ids);
}

test "GGUF serve: a switch to the same GGUF, or to a copy of it, keeps the live text" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const tmpl = "{{ bos_token }}{{ messages[0].content }}";
    for ([_]bool{ false, true }) |spm| {
        const bytes = try buildServerGguf(a, if (spm) "llama" else "qwen2", spm, tmpl);
        const path = try placed(a, tmp.dir, if (spm) "spm.gguf" else "bpe.gguf", bytes);
        const copy = try placed(a, tmp.dir, if (spm) "spm-copy.gguf" else "bpe-copy.gguf", bytes);
        const live = try liveIdentity(a, path);
        for ([_][]const u8{ path, copy }) |target| {
            const candidate = (try switch_text.resolve(a, t.allocator, t.io, target, "qwen2", false)).?;
            try t.expectEqualSlices(u8, &live.tokenizer, &candidate.tokenizer);
            try t.expectEqualSlices(u8, &live.structure, &candidate.structure);
            try t.expectEqualStrings(live.extra, candidate.extra);
            try t.expect(try switch_text.same(a, live, candidate, false));
        }
    }
}

test "GGUF serve: a switch refuses a GGUF that shares the vocabulary but not the pre-tokenizer or the BOS" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const bytes = try buildServerGguf(a, "qwen2", false, "{{ bos_token }}{{ messages[0].content }}");
    const live = try liveIdentity(a, try placed(a, tmp.dir, "live.gguf", bytes));
    // one metadata value each, overwritten in place `skip` bytes past its key: its type, and a string's length
    const edits = [_]struct { key: []const u8, skip: usize, value: []const u8, same: bool }{
        .{ .key = "tokenizer.ggml.pre", .skip = 12, .value = "qwen2", .same = true }, // its own value: the control
        .{ .key = "tokenizer.ggml.pre", .skip = 12, .value = "gpt-2", .same = false }, // another split regex
        .{ .key = "tokenizer.ggml.add_bos_token", .skip = 4, .value = &.{1}, .same = false }, // a BOS added
        .{ .key = "tokenizer.ggml.bos_token_id", .skip = 4, .value = &.{5}, .same = false }, // 261 as `bos_token`
    };
    for (edits) |e| {
        const twin = try a.dupe(u8, bytes);
        const at = std.mem.indexOf(u8, twin, e.key).? + e.key.len + e.skip;
        @memcpy(twin[at..][0..e.value.len], e.value);
        const path = try placed(a, tmp.dir, "twin.gguf", twin);
        const candidate = (try switch_text.resolve(a, t.allocator, t.io, path, "qwen2", false)).?;
        try t.expectEqualSlices(u8, &live.tokenizer, &candidate.tokenizer); // the parsed digest sees no edit
        try t.expectEqual(e.same, try switch_text.same(a, live, candidate, false));
    }
}

test "GGUF serve: V2 SPM provenance carries prefix across adjacent ordinary bytes and masks specials" {
    const a = t.allocator;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const pa = arena.allocator();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const bytes = try buildServerGguf(a, "llama", true, null);
    defer a.free(bytes);
    try tmp.dir.writeFile(t.io, .{ .sub_path = "spm.gguf", .data = bytes });
    const path = try tmp.dir.realPathFileAlloc(t.io, "spm.gguf", pa);
    var problem: []const u8 = "";
    const hf = try HfText.load(a, t.io, path, null, pa, &problem);
    defer hf.deinit();
    const text = hf.text();
    const Span = @import("model_text.zig").Span;
    const cases = [_]struct { input: []const u8, spans: []const Span, decoded: []const u8 }{
        .{ .input = "hi", .spans = &.{.{ 1, 2 }}, .decoded = "hi" },
        .{ .input = "hi", .spans = &.{.{ 0, 1 }}, .decoded = "hi" },
        .{ .input = "hi", .spans = &.{ .{ 0, 0 }, .{ 1, 1 }, .{ 1, 2 } }, .decoded = "hi" },
        .{ .input = "hi hi", .spans = &.{.{ 1, 4 }}, .decoded = "hi hi" },
        .{ .input = "<s>hi</s>", .spans = &.{ .{ 3, 4 }, .{ 4, 5 } }, .decoded = "<s>hi</s>" },
        .{ .input = "h<s>i", .spans = &.{.{ 1, 4 }}, .decoded = "h<s>i" },
    };
    for (cases) |c| {
        const ids = try text.encodeMasked(a, c.input, c.spans, &problem);
        defer a.free(ids);
        const decoded = try text.decode(a, ids);
        defer a.free(decoded);
        try t.expectEqualStrings(c.decoded, decoded);
        if (std.mem.eql(u8, c.input, "h<s>i")) try t.expect(std.mem.indexOfScalar(u32, ids, 1) == null);
    }
}

test "GGUF serve: masked request refuses a control id formed through plain tokenization" {
    const a = t.allocator;
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const bytes = try buildServerGguf(a, "llama", true, null);
    defer a.free(bytes);
    try tmp.dir.writeFile(t.io, .{ .sub_path = "spm.gguf", .data = bytes });
    const path = try tmp.dir.realPathFileAlloc(t.io, "spm.gguf", a);
    defer a.free(path);
    var problem: []const u8 = "";
    const hf = try HfText.load(a, t.io, path, null, arena.allocator(), &problem);
    defer hf.deinit();
    const direct = &hf.native_gguf.?.direct_tok.?;
    const id = direct.tokenId("h").?;
    direct.meta.add_space_prefix = false;
    direct.token_types[id] = 3;
    try t.expectError(error.Template, hf.text().encodeMasked(a, "h", &.{.{ 0, 1 }}, &problem));
    try t.expectEqualStrings("request text formed a GGUF control token", problem);
}
