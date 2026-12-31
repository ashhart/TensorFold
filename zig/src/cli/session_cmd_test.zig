//! End-to-end host tests for `tensorfold session freeze/thaw --chain` on a synthetic tiny GGUF.
const std = @import("std");
const builtin = @import("builtin");
const t = std.testing;
const core = @import("core");
const gguf = core.gguf;
const session_cmd = @import("session_cmd.zig");

const CliResult = struct { rc: u8, out: []const u8, err: []const u8 };

pub fn call(a: std.mem.Allocator, io: std.Io, args: []const []const u8) !CliResult {
    var out: std.Io.Writer.Allocating = .init(a);
    var err_w: std.Io.Writer.Allocating = .init(a);
    const rc = try session_cmd.run(a, io, &out.writer, &err_w.writer, args);
    return .{ .rc = rc, .out = out.written(), .err = err_w.written() };
}

fn readJson(a: std.mem.Allocator, bytes: []const u8) !std.json.Value {
    const parsed = try std.json.parseFromSlice(std.json.Value, a, bytes, .{});
    return parsed.value;
}

fn replaceAll(a: std.mem.Allocator, bytes: []const u8, needle: []const u8, replacement: []const u8) ![]u8 {
    const idx = std.mem.indexOf(u8, bytes, needle) orelse return error.NotFound;
    var out: std.ArrayList(u8) = .empty;
    try out.appendSlice(a, bytes[0..idx]);
    try out.appendSlice(a, replacement);
    try out.appendSlice(a, bytes[idx + needle.len ..]);
    return out.toOwnedSlice(a);
}

test "session_cmd: chain freeze/thaw emit, append, verify, sign, and fail closed on tamper" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();

    const raw = try buildTinyGguf(a);
    try tmp.dir.writeFile(io, .{ .sub_path = "tiny.gguf", .data = raw });
    const model = try tmp.dir.realPathFileAlloc(io, "tiny.gguf", a);
    const snap1 = try tmp.dir.realPathFileAlloc(io, ".", a);
    const snap_path = try std.fmt.allocPrint(a, "{s}/snap1.tfsnap", .{snap1});
    const snap2_path = try std.fmt.allocPrint(a, "{s}/snap2.tfsnap", .{snap1});
    const snap3_path = try std.fmt.allocPrint(a, "{s}/snap3.tfsnap", .{snap1});
    const snap4_path = try std.fmt.allocPrint(a, "{s}/snap4.tfsnap", .{snap1});
    const chain_path = try std.fmt.allocPrint(a, "{s}/chain.json", .{snap1});
    const chain2_path = try std.fmt.allocPrint(a, "{s}/chain-signed.json", .{snap1});
    const key_path = try std.fmt.allocPrint(a, "{s}/key.hex", .{snap1});

    const freeze = try call(a, io, &.{
        "freeze", "--model", model,     "--tokens", "1,2,3",        "--steps",       "3",
        "--out",  snap_path, "--chain", chain_path, "--session-id", "sess-cli-0001",
    });
    try t.expectEqual(@as(u8, 0), freeze.rc);
    try t.expectEqualStrings("", freeze.err);
    const freeze_json = try readJson(a, freeze.out);
    const fh = freeze_json.object.get("chain_head").?.string;
    try t.expectEqual(@as(usize, 64), fh.len);
    try t.expectEqualStrings(chain_path, freeze_json.object.get("chain_path").?.string);
    try t.expect(freeze_json.object.get("chain_signed").?.bool == false);
    try t.expectEqual(@as(i64, 0), freeze_json.object.get("chain_turn").?.integer);

    const chain_bytes = try std.Io.Dir.cwd().readFileAlloc(io, chain_path, a, .limited(1 << 20));
    try t.expect(std.mem.indexOf(u8, chain_bytes, "\"kv_fork_id\":null") != null);
    try t.expect(std.mem.indexOf(u8, chain_bytes, "\"signature\":null") != null);
    try t.expect(std.mem.indexOf(u8, chain_bytes, "\"chain_version\":\"0\"") != null);
    try t.expect(std.mem.indexOf(u8, chain_bytes, "\"version\":\"0\"") != null);
    try t.expect(std.mem.indexOf(u8, chain_bytes, "\"finish_reason\":\"length\"") != null);

    const verify0 = try call(a, io, &.{ "verify", "--chain", chain_path });
    try t.expectEqual(@as(u8, 0), verify0.rc);
    try t.expect(std.mem.indexOf(u8, verify0.out, "RESULT: PASS") != null);
    try t.expect(std.mem.indexOf(u8, verify0.out, fh) != null);

    const thaw = try call(a, io, &.{
        "thaw",  "--model",  model,     "--in",     snap_path, "--steps", "2",
        "--out", snap2_path, "--chain", chain_path,
    });
    try t.expectEqual(@as(u8, 0), thaw.rc);
    try t.expectEqualStrings("", thaw.err);
    const thaw_json = try readJson(a, thaw.out);
    try t.expectEqual(@as(i64, 1), thaw_json.object.get("chain_turn").?.integer);
    try t.expect(thaw_json.object.get("chain_signed").?.bool == false);
    const th = thaw_json.object.get("chain_head").?.string;
    try t.expect(!std.mem.eql(u8, fh, th));

    const verify1 = try call(a, io, &.{ "verify", "--chain", chain_path });
    try t.expectEqual(@as(u8, 0), verify1.rc);
    try t.expect(std.mem.indexOf(u8, verify1.out, "turns: 2") != null);
    try t.expect(std.mem.indexOf(u8, verify1.out, th) != null);

    const after_append = try std.Io.Dir.cwd().readFileAlloc(io, chain_path, a, .limited(1 << 20));
    const no_out = try call(a, io, &.{
        "thaw", "--model", model, "--in", snap2_path, "--steps", "1", "--chain", chain_path,
    });
    try t.expectEqual(@as(u8, 2), no_out.rc);
    try t.expect(std.mem.indexOf(u8, no_out.err, "--chain requires --out") != null);
    const unchanged = try std.Io.Dir.cwd().readFileAlloc(io, chain_path, a, .limited(1 << 20));
    try t.expectEqualStrings(after_append, unchanged);

    const wrong_sid = try call(a, io, &.{
        "thaw",    "--model",  model,          "--in",          snap2_path, "--steps", "1", "--out", snap3_path,
        "--chain", chain_path, "--session-id", "sess-other-01",
    });
    try t.expectEqual(@as(u8, 1), wrong_sid.rc);
    try t.expect(std.mem.indexOf(u8, wrong_sid.err, "SessionIdMismatch") != null);
    const unchanged2 = try std.Io.Dir.cwd().readFileAlloc(io, chain_path, a, .limited(1 << 20));
    try t.expectEqualStrings(after_append, unchanged2);

    const exists = try call(a, io, &.{
        "freeze", "--model",  model,     "--tokens", "1,2,3",        "--steps",       "1",
        "--out",  snap3_path, "--chain", chain_path, "--session-id", "sess-cli-0001",
    });
    try t.expectEqual(@as(u8, 1), exists.rc);
    try t.expect(std.mem.indexOf(u8, exists.err, "chain file already exists") != null);

    const signed_freeze = try call(a, io, &.{
        "freeze", "--model",  model,     "--tokens",  "1,2,3",        "--steps",       "3",
        "--out",  snap3_path, "--chain", chain2_path, "--session-id", "sess-cli-0002", "--key",
        key_path,
    });
    try t.expectEqual(@as(u8, 0), signed_freeze.rc);
    const signed_json = try readJson(a, signed_freeze.out);
    try t.expect(signed_json.object.get("chain_signed").?.bool);
    const signed_bytes = try std.Io.Dir.cwd().readFileAlloc(io, chain2_path, a, .limited(1 << 20));
    const signed_chain = try readJson(a, signed_bytes);
    const pk = signed_chain.object.get("turns").?.array.items[0].object.get("signature").?.object.get("public_key").?.string;
    try t.expectEqual(@as(usize, 64), pk.len);

    const signed_verify = try call(a, io, &.{ "verify", "--chain", chain2_path, "--pubkey", pk });
    try t.expectEqual(@as(u8, 0), signed_verify.rc);
    try t.expect(std.mem.indexOf(u8, signed_verify.out, "Ed25519 verified") != null);

    const unsigned_with_pk = try call(a, io, &.{ "verify", "--chain", chain_path, "--pubkey", pk });
    try t.expectEqual(@as(u8, 1), unsigned_with_pk.rc);
    try t.expect(std.mem.indexOf(u8, unsigned_with_pk.out, "RESULT: FAIL") != null);

    const signed_thaw = try call(a, io, &.{
        "thaw",  "--model",  model,     "--in",      snap3_path, "--steps", "2",
        "--out", snap4_path, "--chain", chain2_path, "--key",    key_path,
    });
    try t.expectEqual(@as(u8, 0), signed_thaw.rc);
    const signed_thaw_json = try readJson(a, signed_thaw.out);
    try t.expect(signed_thaw_json.object.get("chain_signed").?.bool);
    try t.expectEqual(@as(i64, 1), signed_thaw_json.object.get("chain_turn").?.integer);
    const signed_twice = try call(a, io, &.{ "verify", "--chain", chain2_path, "--pubkey", pk });
    try t.expectEqual(@as(u8, 0), signed_twice.rc);
    try t.expect(std.mem.indexOf(u8, signed_twice.out, "turns: 2") != null);
    try t.expect(std.mem.indexOf(u8, signed_twice.out, "signatures_present: 2") != null);

    const tampered = try replaceAll(a, after_append, "\"finish_reason\":\"length\"", "\"finish_reason\":\"stop\"");
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = chain_path, .data = tampered });
    const verify_tampered = try call(a, io, &.{ "verify", "--chain", chain_path });
    try t.expectEqual(@as(u8, 1), verify_tampered.rc);
    try t.expect(std.mem.indexOf(u8, verify_tampered.out, "RESULT: FAIL") != null);
    const refuse_append = try call(a, io, &.{
        "thaw", "--model", model, "--in", snap2_path, "--steps", "1", "--out", snap4_path, "--chain", chain_path,
    });
    try t.expectEqual(@as(u8, 1), refuse_append.rc);
    try t.expect(std.mem.indexOf(u8, refuse_append.err, "InvalidChain") != null);
    const tampered_after = try std.Io.Dir.cwd().readFileAlloc(io, chain_path, a, .limited(1 << 20));
    try t.expectEqualStrings(tampered, tampered_after);
}

pub fn buildTinyGguf(gpa: std.mem.Allocator) ![]u8 {
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const hidden: u64 = 32;
    const inter: u64 = 32;
    const vocab: u64 = 16;

    const TDesc = struct { name: []const u8, rank: u8, shape: [2]u64, off: usize, len: usize };
    var descs: std.ArrayList(TDesc) = .empty;
    var off: usize = 0;
    const addT = struct {
        fn push(al: std.mem.Allocator, list: *std.ArrayList(TDesc), cur: *usize, name: []const u8, d0: u64, d1: u64) !void {
            cur.* = std.mem.alignForward(usize, cur.*, 32);
            const rank: u8 = if (d1 == 0) 1 else 2;
            const elems: usize = @intCast(if (d1 == 0) d0 else d0 * d1);
            const len = elems * 4;
            try list.append(al, .{ .name = name, .rank = rank, .shape = .{ d0, d1 }, .off = cur.*, .len = len });
            cur.* += len;
        }
    }.push;

    try addT(a, &descs, &off, "token_embd.weight", hidden, vocab);
    try addT(a, &descs, &off, "output_norm.weight", hidden, 0);
    try addT(a, &descs, &off, "output.weight", hidden, vocab);
    for (0..2) |l| {
        try addT(a, &descs, &off, try std.fmt.allocPrint(a, "blk.{d}.attn_norm.weight", .{l}), hidden, 0);
        try addT(a, &descs, &off, try std.fmt.allocPrint(a, "blk.{d}.ffn_norm.weight", .{l}), hidden, 0);
        try addT(a, &descs, &off, try std.fmt.allocPrint(a, "blk.{d}.attn_q.weight", .{l}), hidden, hidden);
        try addT(a, &descs, &off, try std.fmt.allocPrint(a, "blk.{d}.attn_k.weight", .{l}), hidden, hidden / 2);
        try addT(a, &descs, &off, try std.fmt.allocPrint(a, "blk.{d}.attn_v.weight", .{l}), hidden, hidden / 2);
        try addT(a, &descs, &off, try std.fmt.allocPrint(a, "blk.{d}.attn_output.weight", .{l}), hidden, hidden);
        try addT(a, &descs, &off, try std.fmt.allocPrint(a, "blk.{d}.ffn_gate.weight", .{l}), hidden, inter);
        try addT(a, &descs, &off, try std.fmt.allocPrint(a, "blk.{d}.ffn_up.weight", .{l}), hidden, inter);
        try addT(a, &descs, &off, try std.fmt.allocPrint(a, "blk.{d}.ffn_down.weight", .{l}), inter, hidden);
    }

    var buf: std.ArrayList(u8) = .empty;
    errdefer buf.deinit(gpa);
    const W = struct {
        fn int(al: std.mem.Allocator, b: *std.ArrayList(u8), comptime T: type, v: T) !void {
            var tmp: [@sizeOf(T)]u8 = undefined;
            std.mem.writeInt(T, &tmp, v, .little);
            try b.appendSlice(al, &tmp);
        }
        fn str(al: std.mem.Allocator, b: *std.ArrayList(u8), s: []const u8) !void {
            try int(al, b, u64, s.len);
            try b.appendSlice(al, s);
        }
        fn kvStr(al: std.mem.Allocator, b: *std.ArrayList(u8), k: []const u8, v: []const u8) !void {
            try str(al, b, k);
            try int(al, b, u32, @backingInt(gguf.MetadataKind.string));
            try str(al, b, v);
        }
        fn kvU32(al: std.mem.Allocator, b: *std.ArrayList(u8), k: []const u8, v: u32) !void {
            try str(al, b, k);
            try int(al, b, u32, @backingInt(gguf.MetadataKind.uint32));
            try int(al, b, u32, v);
        }
        fn kvF32(al: std.mem.Allocator, b: *std.ArrayList(u8), k: []const u8, v: f32) !void {
            try str(al, b, k);
            try int(al, b, u32, @backingInt(gguf.MetadataKind.float32));
            try int(al, b, u32, @bitCast(v));
        }
    };

    try buf.appendSlice(gpa, "GGUF");
    try W.int(gpa, &buf, u32, 3);
    try W.int(gpa, &buf, u64, descs.items.len);
    try W.int(gpa, &buf, u64, 14);
    try W.kvStr(gpa, &buf, "general.architecture", "llama");
    try W.kvU32(gpa, &buf, "llama.block_count", 2);
    try W.kvU32(gpa, &buf, "llama.embedding_length", hidden);
    try W.kvU32(gpa, &buf, "llama.feed_forward_length", inter);
    try W.kvU32(gpa, &buf, "llama.attention.head_count", 4);
    try W.kvU32(gpa, &buf, "llama.attention.head_count_kv", 2);
    try W.kvU32(gpa, &buf, "llama.context_length", 64);
    try W.kvU32(gpa, &buf, "llama.rope.dimension_count", 8);
    try W.kvF32(gpa, &buf, "llama.rope.freq_base", 10000.0);
    try W.kvF32(gpa, &buf, "llama.attention.layer_norm_rms_epsilon", 1e-5);
    try W.kvStr(gpa, &buf, "tokenizer.ggml.model", "gpt2");
    try W.str(gpa, &buf, "tokenizer.ggml.tokens");
    try W.int(gpa, &buf, u32, @backingInt(gguf.MetadataKind.array));
    try W.int(gpa, &buf, u32, @backingInt(gguf.MetadataKind.string));
    try W.int(gpa, &buf, u64, vocab);
    for (0..vocab) |i| {
        const piece = try std.fmt.allocPrint(a, "t{d}", .{i});
        try W.str(gpa, &buf, piece);
    }
    try W.kvU32(gpa, &buf, "tokenizer.ggml.bos_token_id", 0);
    try W.kvU32(gpa, &buf, "tokenizer.ggml.eos_token_id", 15);

    for (descs.items) |d| {
        try W.str(gpa, &buf, d.name);
        try W.int(gpa, &buf, u32, d.rank);
        for (0..d.rank) |r| try W.int(gpa, &buf, u64, d.shape[r]);
        try W.int(gpa, &buf, u32, @backingInt(gguf.TensorKind.f32));
        try W.int(gpa, &buf, u64, d.off);
    }
    const pad = std.mem.alignForward(usize, buf.items.len, 32) - buf.items.len;
    try buf.appendNTimes(gpa, 0, pad);

    const data_start = buf.items.len;
    try buf.appendNTimes(gpa, 0, off);
    var prng = std.Random.DefaultPrng.init(0x20261225);
    const rng = prng.random();
    for (descs.items) |d| {
        const dst = buf.items[data_start + d.off ..][0..d.len];
        const n = d.len / 4;
        const is_norm = std.mem.indexOf(u8, d.name, "norm") != null;
        for (0..n) |i| {
            const val: f32 = if (is_norm) 1.0 else (@as(f32, @floatFromInt(@as(i32, @intCast(rng.uintLessThan(u32, 11))) - 5)) * 0.0625);
            std.mem.writeInt(u32, dst[i * 4 ..][0..4], @bitCast(val), .little);
        }
    }
    return buf.toOwnedSlice(gpa);
}

// ---- session receipt chain review-fix tests ----

pub const REVIEW_TOKS = "1,2,3";

test "session_cmd: failing thaw (control-hash mismatch) skips the chain append" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();

    const raw = try buildTinyGguf(a);
    try tmp.dir.writeFile(io, .{ .sub_path = "tiny.gguf", .data = raw });
    const model = try tmp.dir.realPathFileAlloc(io, "tiny.gguf", a);
    const base = try tmp.dir.realPathFileAlloc(io, ".", a);
    const snap1 = try std.fmt.allocPrint(a, "{s}/snap1.tfsnap", .{base});
    const snap2 = try std.fmt.allocPrint(a, "{s}/snap2.tfsnap", .{base});
    const chain_path = try std.fmt.allocPrint(a, "{s}/chain.json", .{base});
    const receipt_path = try std.fmt.allocPrint(a, "{s}/receipt.json", .{base});

    const freeze = try call(a, io, &.{
        "freeze", "--model", model,     "--tokens", REVIEW_TOKS,    "--steps",       "3",
        "--out",  snap1,     "--chain", chain_path, "--session-id", "sess-cli-cntl",
    });
    try t.expectEqual(@as(u8, 0), freeze.rc);
    const freeze_json = try readJson(a, freeze.out);
    const fh = freeze_json.object.get("chain_head").?.string;
    const before = try std.Io.Dir.cwd().readFileAlloc(io, chain_path, a, .limited(1 << 20));

    const bad = try call(a, io, &.{
        "thaw",       "--model", model,     "--in",     snap1,            "--steps",          "3",
        "--out",      snap2,     "--chain", chain_path, "--control-hash", "0000000000000000", "--receipt",
        receipt_path,
    });
    try t.expectEqual(@as(u8, 1), bad.rc);
    const bad_json = try readJson(a, bad.out);
    const cont = bad_json.object.get("continuation_hash").?.string;
    try t.expect(bad_json.object.get("chain_skipped") != null);
    try t.expect(bad_json.object.get("chain_skipped").?.bool == true);
    try t.expect(bad_json.object.get("chain_head") == null);
    const after_bad = try std.Io.Dir.cwd().readFileAlloc(io, chain_path, a, .limited(1 << 20));
    try t.expectEqualStrings(before, after_bad);
    const receipt = try readJson(a, try std.Io.Dir.cwd().readFileAlloc(io, receipt_path, a, .limited(1 << 20)));
    try t.expect(receipt.object.get("exact_match").?.bool == false);
    const verify_bad = try call(a, io, &.{ "verify", "--chain", chain_path });
    try t.expectEqual(@as(u8, 0), verify_bad.rc);
    try t.expect(std.mem.indexOf(u8, verify_bad.out, "turns: 1") != null);
    try t.expect(std.mem.indexOf(u8, verify_bad.out, fh) != null);

    const good = try call(a, io, &.{
        "thaw",  "--model", model,     "--in",     snap1,            "--steps", "3",
        "--out", snap2,     "--chain", chain_path, "--control-hash", cont,
    });
    try t.expectEqual(@as(u8, 0), good.rc);
    const good_json = try readJson(a, good.out);
    try t.expectEqual(@as(i64, 1), good_json.object.get("chain_turn").?.integer);
    const verify_good = try call(a, io, &.{ "verify", "--chain", chain_path });
    try t.expectEqual(@as(u8, 0), verify_good.rc);
    try t.expect(std.mem.indexOf(u8, verify_good.out, "turns: 2") != null);
}

test "session_cmd: chain file is created and rewritten 0600 with no stray temp files" {
    if (comptime builtin.os.tag == .windows) return error.SkipZigTest;
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = t.io;
    // review item 1 (Linux BADF): the fixture dir must be opened with .iterate = true before iterate().
    var tmp = t.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();

    const raw = try buildTinyGguf(a);
    try tmp.dir.writeFile(io, .{ .sub_path = "tiny.gguf", .data = raw });
    const model = try tmp.dir.realPathFileAlloc(io, "tiny.gguf", a);
    const base = try tmp.dir.realPathFileAlloc(io, ".", a);
    const snap1 = try std.fmt.allocPrint(a, "{s}/snap1.tfsnap", .{base});
    const snap2 = try std.fmt.allocPrint(a, "{s}/snap2.tfsnap", .{base});
    const snap3 = try std.fmt.allocPrint(a, "{s}/snap3.tfsnap", .{base});
    const chain_path = try std.fmt.allocPrint(a, "{s}/chain.json", .{base});
    const chain644 = try std.fmt.allocPrint(a, "{s}/chain644.json", .{base});

    const freeze = try call(a, io, &.{
        "freeze", "--model", model,     "--tokens", REVIEW_TOKS,    "--steps",       "3",
        "--out",  snap1,     "--chain", chain_path, "--session-id", "sess-cli-mode",
    });
    try t.expectEqual(@as(u8, 0), freeze.rc);
    const st1 = try std.Io.Dir.cwd().statFile(io, chain_path, .{});
    try t.expectEqual(@as(std.posix.mode_t, 0o600), @as(std.posix.mode_t, st1.permissions.toMode()) & 0o777);

    const thaw1 = try call(a, io, &.{
        "thaw",  "--model", model,     "--in",     snap1, "--steps", "3",
        "--out", snap2,     "--chain", chain_path,
    });
    try t.expectEqual(@as(u8, 0), thaw1.rc);
    const st2 = try std.Io.Dir.cwd().statFile(io, chain_path, .{});
    try t.expectEqual(@as(std.posix.mode_t, 0o600), @as(std.posix.mode_t, st2.permissions.toMode()) & 0o777);

    const bytes = try std.Io.Dir.cwd().readFileAlloc(io, chain_path, a, .limited(1 << 20));
    {
        const f644 = try std.Io.Dir.cwd().createFile(io, chain644, .{
            .truncate = true,
            .permissions = if (@hasDecl(std.Io.File.Permissions, "fromMode")) std.Io.File.Permissions.fromMode(0o644) else .default_file,
        });
        defer f644.close(io);
        try f644.writeStreamingAll(io, bytes);
    }
    const st644 = try std.Io.Dir.cwd().statFile(io, chain644, .{});
    try t.expectEqual(@as(std.posix.mode_t, 0o644), @as(std.posix.mode_t, st644.permissions.toMode()) & 0o777);
    const thaw2 = try call(a, io, &.{
        "thaw",  "--model", model,     "--in",   snap2, "--steps", "3",
        "--out", snap3,     "--chain", chain644,
    });
    try t.expectEqual(@as(u8, 0), thaw2.rc);
    const st3 = try std.Io.Dir.cwd().statFile(io, chain644, .{});
    try t.expectEqual(@as(std.posix.mode_t, 0o600), @as(std.posix.mode_t, st3.permissions.toMode()) & 0o777);

    var it = tmp.dir.iterate();
    var n: usize = 0;
    while (try it.next(io)) |e| {
        try t.expect(!std.mem.endsWith(u8, e.name, ".tmp"));
        n += 1;
    }
    try t.expectEqual(@as(usize, 6), n);
}

test "session_cmd: mixed signed and unsigned chain appends refuse with MixedSigning" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();

    const raw = try buildTinyGguf(a);
    try tmp.dir.writeFile(io, .{ .sub_path = "tiny.gguf", .data = raw });
    const model = try tmp.dir.realPathFileAlloc(io, "tiny.gguf", a);
    const base = try tmp.dir.realPathFileAlloc(io, ".", a);
    const snap1 = try std.fmt.allocPrint(a, "{s}/snap1.tfsnap", .{base});
    const snap2 = try std.fmt.allocPrint(a, "{s}/snap2.tfsnap", .{base});
    const chain_s = try std.fmt.allocPrint(a, "{s}/chain-signed.json", .{base});
    const chain_u = try std.fmt.allocPrint(a, "{s}/chain-unsigned.json", .{base});
    const key_path = try std.fmt.allocPrint(a, "{s}/key.hex", .{base});

    const signed_freeze = try call(a, io, &.{
        "freeze", "--model", model,     "--tokens", REVIEW_TOKS,    "--steps",       "3",
        "--out",  snap1,     "--chain", chain_s,    "--session-id", "sess-cli-mix1", "--key",
        key_path,
    });
    try t.expectEqual(@as(u8, 0), signed_freeze.rc);
    const signed_bytes = try std.Io.Dir.cwd().readFileAlloc(io, chain_s, a, .limited(1 << 20));
    const signed_json = try readJson(a, signed_bytes);
    const pk = signed_json.object.get("turns").?.array.items[0].object.get("signature").?.object.get("public_key").?.string;

    const unsigned_append = try call(a, io, &.{
        "thaw", "--model", model, "--in", snap1, "--steps", "3", "--out", snap2, "--chain", chain_s,
    });
    try t.expectEqual(@as(u8, 1), unsigned_append.rc);
    try t.expect(std.mem.indexOf(u8, unsigned_append.err, "MixedSigning") != null);
    const signed_after = try std.Io.Dir.cwd().readFileAlloc(io, chain_s, a, .limited(1 << 20));
    try t.expectEqualStrings(signed_bytes, signed_after);
    const verify_signed = try call(a, io, &.{ "verify", "--chain", chain_s, "--pubkey", pk });
    try t.expectEqual(@as(u8, 0), verify_signed.rc);

    const unsigned_freeze = try call(a, io, &.{
        "freeze", "--model", model,     "--tokens", REVIEW_TOKS,    "--steps",       "3",
        "--out",  snap2,     "--chain", chain_u,    "--session-id", "sess-cli-mix2",
    });
    try t.expectEqual(@as(u8, 0), unsigned_freeze.rc);
    const unsigned_bytes = try std.Io.Dir.cwd().readFileAlloc(io, chain_u, a, .limited(1 << 20));
    const signed_append = try call(a, io, &.{
        "thaw",    "--model", model,   "--in",   snap1, "--steps", "3", "--out", snap2,
        "--chain", chain_u,   "--key", key_path,
    });
    try t.expectEqual(@as(u8, 1), signed_append.rc);
    try t.expect(std.mem.indexOf(u8, signed_append.err, "MixedSigning") != null);
    const unsigned_after = try std.Io.Dir.cwd().readFileAlloc(io, chain_u, a, .limited(1 << 20));
    try t.expectEqualStrings(unsigned_bytes, unsigned_after);
}

// ---- leg30 seeded review-fix tests (TF PR #11852 second review round, 2026-12-28) ----

pub fn l30Setup(a: std.mem.Allocator, io: std.Io, tmp: *t.TmpDir) !struct { model: []const u8, base: []const u8 } {
    const raw = try buildTinyGguf(a);
    try tmp.dir.writeFile(io, .{ .sub_path = "tiny.gguf", .data = raw });
    return .{
        .model = try tmp.dir.realPathFileAlloc(io, "tiny.gguf", a),
        .base = try tmp.dir.realPathFileAlloc(io, ".", a),
    };
}

test "session_cmd: freeze refuses aliased destination paths and publishes nothing" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const s = try l30Setup(a, io, &tmp);
    const both = try std.fmt.allocPrint(a, "{s}/both.json", .{s.base});
    const snap = try std.fmt.allocPrint(a, "{s}/snap1.tfsnap", .{s.base});
    const chain = try std.fmt.allocPrint(a, "{s}/chain.json", .{s.base});

    // --out == --chain: refuse up front; nothing may be published at the aliased path.
    const out_eq_chain = try call(a, io, &.{
        "freeze", "--model", s.model,   "--tokens", REVIEW_TOKS,    "--steps",        "3",
        "--out",  both,      "--chain", both,       "--session-id", "sess-cli-alias",
    });
    try t.expect(out_eq_chain.rc != 0);
    try t.expect(std.mem.indexOf(u8, out_eq_chain.err, "distinct") != null);
    try t.expectError(error.FileNotFound, std.Io.Dir.cwd().statFile(io, both, .{}));

    // --receipt == --out: same rule, and no chain file may be created either.
    const rec_eq_out = try call(a, io, &.{
        "freeze",    "--model", s.model,   "--tokens", REVIEW_TOKS,    "--steps",        "3", "--out", snap,
        "--receipt", snap,      "--chain", chain,      "--session-id", "sess-cli-alias",
    });
    try t.expect(rec_eq_out.rc != 0);
    try t.expect(std.mem.indexOf(u8, rec_eq_out.err, "distinct") != null);
    try t.expectError(error.FileNotFound, std.Io.Dir.cwd().statFile(io, snap, .{}));
    try t.expectError(error.FileNotFound, std.Io.Dir.cwd().statFile(io, chain, .{}));
}

test "session_cmd: a refused chain append leaves no new snapshot or receipt behind" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const s = try l30Setup(a, io, &tmp);
    const snap1 = try std.fmt.allocPrint(a, "{s}/snap1.tfsnap", .{s.base});
    const snap2 = try std.fmt.allocPrint(a, "{s}/snap2.tfsnap", .{s.base});
    const receipt2 = try std.fmt.allocPrint(a, "{s}/receipt2.json", .{s.base});
    const chain_s = try std.fmt.allocPrint(a, "{s}/chain-signed.json", .{s.base});
    const key_path = try std.fmt.allocPrint(a, "{s}/key.hex", .{s.base});

    const signed_freeze = try call(a, io, &.{
        "freeze",  "--model", s.model,        "--tokens",       REVIEW_TOKS, "--steps", "3", "--out", snap1,
        "--chain", chain_s,   "--session-id", "sess-cli-stage", "--key",     key_path,
    });
    try t.expectEqual(@as(u8, 0), signed_freeze.rc);
    const chain_before = try std.Io.Dir.cwd().readFileAlloc(io, chain_s, a, .limited(1 << 20));

    // Unsigned thaw against the signed chain refuses with MixedSigning; no snapshot or receipt is written.
    const refused = try call(a, io, &.{
        "thaw",    "--model", s.model,     "--in",   snap1, "--steps", "3", "--out", snap2,
        "--chain", chain_s,   "--receipt", receipt2,
    });
    try t.expectEqual(@as(u8, 1), refused.rc);
    try t.expect(std.mem.indexOf(u8, refused.err, "MixedSigning") != null);
    try t.expectError(error.FileNotFound, std.Io.Dir.cwd().statFile(io, snap2, .{}));
    try t.expectError(error.FileNotFound, std.Io.Dir.cwd().statFile(io, receipt2, .{}));
    const chain_after = try std.Io.Dir.cwd().readFileAlloc(io, chain_s, a, .limited(1 << 20));
    try t.expectEqualStrings(chain_before, chain_after);
}

test "session_cmd: a symlinked chain path is refused and left untouched" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const s = try l30Setup(a, io, &tmp);
    const snap1 = try std.fmt.allocPrint(a, "{s}/snap1.tfsnap", .{s.base});
    const snap2 = try std.fmt.allocPrint(a, "{s}/snap2.tfsnap", .{s.base});
    const chain = try std.fmt.allocPrint(a, "{s}/chain.json", .{s.base});
    const link = try std.fmt.allocPrint(a, "{s}/chain-link.json", .{s.base});

    const freeze = try call(a, io, &.{
        "freeze", "--model", s.model,   "--tokens", REVIEW_TOKS,    "--steps",       "3",
        "--out",  snap1,     "--chain", chain,      "--session-id", "sess-cli-link",
    });
    try t.expectEqual(@as(u8, 0), freeze.rc);
    try tmp.dir.symLink(io, "chain.json", "chain-link.json", .{});
    const before = try std.Io.Dir.cwd().readFileAlloc(io, chain, a, .limited(1 << 20));

    const thaw = try call(a, io, &.{
        "thaw", "--model", s.model, "--in", snap1, "--steps", "3", "--out", snap2, "--chain", link,
    });
    try t.expect(thaw.rc != 0);
    try t.expect(std.mem.indexOf(u8, thaw.err, "symlink") != null);
    const after = try std.Io.Dir.cwd().readFileAlloc(io, chain, a, .limited(1 << 20));
    try t.expectEqualStrings(before, after);
    try t.expectError(error.FileNotFound, std.Io.Dir.cwd().statFile(io, snap2, .{}));
    var lbuf: [256]u8 = undefined;
    const n = try std.Io.Dir.cwd().readLink(io, link, &lbuf);
    try t.expectEqualStrings("chain.json", lbuf[0..n]);
}

test "session_cmd: a new chain signing key file is created owner-only (0600)" {
    if (comptime builtin.os.tag == .windows) return error.SkipZigTest;
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const s = try l30Setup(a, io, &tmp);
    const snap1 = try std.fmt.allocPrint(a, "{s}/snap1.tfsnap", .{s.base});
    const chain_s = try std.fmt.allocPrint(a, "{s}/chain-signed.json", .{s.base});
    const key_path = try std.fmt.allocPrint(a, "{s}/key.hex", .{s.base});

    const signed_freeze = try call(a, io, &.{
        "freeze",  "--model", s.model,        "--tokens",     REVIEW_TOKS, "--steps", "3", "--out", snap1,
        "--chain", chain_s,   "--session-id", "sess-cli-key", "--key",     key_path,
    });
    try t.expectEqual(@as(u8, 0), signed_freeze.rc);
    const st = try std.Io.Dir.cwd().statFile(io, key_path, .{});
    try t.expectEqual(@as(std.posix.mode_t, 0o600), @as(std.posix.mode_t, st.permissions.toMode()) & 0o777);
}

test {
    _ = @import("session_cmd_r5_test.zig");
}
