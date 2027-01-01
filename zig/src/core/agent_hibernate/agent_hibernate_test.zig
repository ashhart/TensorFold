//! Host tests for `.tfsnap` lossless codec, tamper rejection, COW fork, Ed25519 receipts and GGUF parity.
const std = @import("std");
const format = @import("format.zig");
const cow = @import("cow_fork.zig");
const receipt = @import("receipt.zig");
const sampler = @import("sampler.zig");
const runner = @import("gguf_runner.zig");
const gguf = @import("../gguf.zig");
const t = std.testing;

fn makeDeterministicKvF32(gpa: std.mem.Allocator, layers: usize, seq: usize, kv_dim: usize) ![]u8 {
    const n = layers * 2 * seq * kv_dim;
    const raw = try gpa.alloc(u8, n * 4);
    for (0..n) |i| {
        const val: f32 = @as(f32, @floatFromInt(@as(i32, @intCast(i % 19)) - 9)) * 0.125;
        std.mem.writeInt(u32, raw[i * 4 ..][0..4], @bitCast(val), .little);
    }
    return raw;
}

fn makeDeterministicKvBf16(gpa: std.mem.Allocator, layers: usize, seq: usize, kv_dim: usize) ![]u8 {
    const n = layers * 2 * seq * kv_dim;
    const raw = try gpa.alloc(u8, n * 2);
    for (0..n) |i| {
        const exp: u16 = @intCast(124 + (i % 6));
        const mant: u16 = @intCast((i * 13) & 0x7f);
        const word: u16 = ((@as(u16, @intCast(i & 1))) << 15) | (exp << 7) | mant;
        std.mem.writeInt(u16, raw[i * 2 ..][0..2], word, .little);
    }
    return raw;
}

test "agent_hibernate: bit-exact lossless freeze/thaw round-trip for f32_split16 and bf16 with tool + recurrent state" {
    const gpa = t.allocator;
    const kv_f32 = try makeDeterministicKvF32(gpa, 2, 16, 32);
    defer gpa.free(kv_f32);
    const logits = try gpa.alloc(u8, 64 * 4);
    defer gpa.free(logits);
    for (0..64) |i| {
        const v: f32 = @as(f32, @floatFromInt(i)) * 0.25 - 4.0;
        std.mem.writeInt(u32, logits[i * 4 ..][0..4], @bitCast(v), .little);
    }
    const recurrent = try gpa.alloc(u8, 128);
    defer gpa.free(recurrent);
    for (recurrent, 0..) |*b, i| b.* = @truncate(i * 7 + 3);

    const model_digest: [32]u8 = @splat(0xab);
    const contract_digest: [32]u8 = @splat(0xcd);
    const tokens = [_]u32{ 1, 42, 7, 99, 100 };
    const tool_json = "{\"pending_tool\":\"search\",\"args\":{\"q\":\"exact hibernation\"}}";

    var frozen = try format.freeze(gpa, .{
        .backend = .cpu_gguf_f32,
        .kv_layout = .f32_split16,
        .model_digest = model_digest,
        .contract_digest = contract_digest,
        .layers = 2,
        .kv_heads = 2,
        .head_dim = 16,
        .seq_len = 16,
        .prompt_len = 3,
        .vocab_size = 64,
        .sampling = .{ .enabled = true, .seed = 1337, .temperature = 0.8, .top_k = 40, .top_p = 0.95, .rng_step = 16 },
        .tokens = &tokens,
        .tool_state_json = tool_json,
        .recurrent_bytes = recurrent,
        .kv_bytes = kv_f32,
        .logits_bytes = logits,
    });
    defer frozen.deinit();

    try t.expect(frozen.compressed_bytes < frozen.uncompressed_bytes);
    try t.expect(frozen.mode_counts.exp_plane_pack > 0 or frozen.mode_counts.byte_plane_rle > 0);

    var thawed = try format.thaw(gpa, frozen.bytes, model_digest, contract_digest);
    defer thawed.deinit();

    try t.expectEqualSlices(u8, kv_f32, thawed.kv_bytes);
    try t.expectEqualSlices(u8, logits, thawed.logits_bytes);
    try t.expectEqualSlices(u8, recurrent, thawed.recurrent_bytes);
    try t.expectEqualStrings(tool_json, thawed.tool_state_json);
    try t.expectEqualSlices(u32, &tokens, thawed.tokens);
    try t.expectEqual(@as(u64, 1337), thawed.header.sampling.seed);
    try t.expectEqual(@as(u64, 16), thawed.header.sampling.rng_step);

    const kv_bf16 = try makeDeterministicKvBf16(gpa, 2, 32, 64);
    defer gpa.free(kv_bf16);
    var frozen_bf16 = try format.freeze(gpa, .{
        .backend = .metal_bf16,
        .kv_layout = .bf16,
        .model_digest = model_digest,
        .contract_digest = contract_digest,
        .layers = 2,
        .kv_heads = 4,
        .head_dim = 16,
        .seq_len = 32,
        .prompt_len = 16,
        .vocab_size = 0,
        .tokens = &tokens,
        .kv_bytes = kv_bf16,
    });
    defer frozen_bf16.deinit();
    try t.expect(frozen_bf16.compressed_bytes < frozen_bf16.uncompressed_bytes);

    var thawed_bf16 = try format.thaw(gpa, frozen_bf16.bytes, model_digest, contract_digest);
    defer thawed_bf16.deinit();
    try t.expectEqualSlices(u8, kv_bf16, thawed_bf16.kv_bytes);
}

test "agent_hibernate: tamper rejection refuses single-bit corruption and model/contract mismatch" {
    const gpa = t.allocator;
    const kv_bf16 = try makeDeterministicKvBf16(gpa, 1, 8, 16);
    defer gpa.free(kv_bf16);
    const md: [32]u8 = @splat(0x11);
    const cd: [32]u8 = @splat(0x22);
    const tokens = [_]u32{ 5, 6, 7 };

    var frozen = try format.freeze(gpa, .{
        .backend = .cuda_bf16,
        .kv_layout = .bf16,
        .model_digest = md,
        .contract_digest = cd,
        .layers = 1,
        .kv_heads = 1,
        .head_dim = 16,
        .seq_len = 8,
        .prompt_len = 3,
        .vocab_size = 0,
        .tokens = &tokens,
        .kv_bytes = kv_bf16,
    });
    defer frozen.deinit();

    var bad_md = md;
    bad_md[0] ^= 0xff;
    try t.expectError(error.ModelDigestMismatch, format.thaw(gpa, frozen.bytes, bad_md, cd));
    var bad_cd = cd;
    bad_cd[31] ^= 0x01;
    try t.expectError(error.ContractDigestMismatch, format.thaw(gpa, frozen.bytes, md, bad_cd));

    const tampered = try gpa.dupe(u8, frozen.bytes);
    defer gpa.free(tampered);
    tampered[format.header_bytes + 4] ^= 0x80;
    try t.expectError(error.SnapshotChecksumMismatch, format.thaw(gpa, tampered, md, cd));

    try t.expectError(error.SnapshotChecksumMismatch, format.thaw(gpa, frozen.bytes[0 .. frozen.bytes.len - 1], md, cd));
    try t.expectError(error.TruncatedSnapshot, format.thaw(gpa, frozen.bytes[0..32], md, cd));
}

test "agent_hibernate: O(1) COW 4-way fork shares prefix pages with zero cross-branch mutation" {
    const gpa = t.allocator;
    const kv_bf16 = try makeDeterministicKvBf16(gpa, 2, 64, 32);
    defer gpa.free(kv_bf16);
    const md: [32]u8 = @splat(0x33);
    const cd: [32]u8 = @splat(0x44);
    const tokens = [_]u32{ 10, 20, 30 };

    var frozen = try format.freeze(gpa, .{
        .backend = .cpu_qwen35_bf16_ssm,
        .kv_layout = .bf16,
        .model_digest = md,
        .contract_digest = cd,
        .layers = 2,
        .kv_heads = 2,
        .head_dim = 16,
        .seq_len = 64,
        .prompt_len = 3,
        .vocab_size = 0,
        .tokens = &tokens,
        .kv_bytes = kv_bf16,
    });
    defer frozen.deinit();
    var thawed = try format.thaw(gpa, frozen.bytes, md, cd);
    defer thawed.deinit();

    var pool = cow.CowPagePool.init(gpa, 4096);
    defer pool.deinit();
    var root = try cow.CowSession.initFromThawed(gpa, &pool, &thawed);
    defer root.deinit();
    const allocs_before = pool.total_allocations;
    const root_pages = root.kv_pages.items.len;
    try t.expect(root_pages >= 4);

    var branches: [4]cow.CowSession = undefined;
    for (0..4) |i| branches[i] = try root.fork(@intCast(i + 1));
    defer for (&branches) |*b| b.deinit();

    try t.expectEqual(allocs_before, pool.total_allocations);
    try t.expectEqual(@as(u32, 5), pool.refcount(root.kv_pages.items[0]));

    for (&branches, 0..) |*b, i| {
        var extra: [64]u8 = @splat(@intCast(0xa0 + i));
        try b.appendKvBytes(&extra, &.{@intCast(100 + i)});
        try t.expectEqual(root_pages, root.sharedPagesWith(b));
    }

    const root_mat = try root.materializeKv(gpa);
    defer gpa.free(root_mat);
    try t.expectEqualSlices(u8, kv_bf16, root_mat);

    for (&branches, 0..) |*b, i| {
        const mat = try b.materializeKv(gpa);
        defer gpa.free(mat);
        try t.expectEqualSlices(u8, kv_bf16, mat[0..kv_bf16.len]);
        try t.expectEqual(@as(u8, @intCast(0xa0 + i)), mat[kv_bf16.len]);
    }
}

test "agent_hibernate: Ed25519 receipt signs all fields and fails closed on any tamper" {
    const gpa = t.allocator;
    const seed: [receipt.Ed25519.KeyPair.seed_length]u8 = @splat(0x55);
    const kp = try receipt.Ed25519.KeyPair.generateDeterministic(seed);
    const other_seed: [receipt.Ed25519.KeyPair.seed_length]u8 = @splat(0x66);
    const other_kp = try receipt.Ed25519.KeyPair.generateDeterministic(other_seed);

    const fields: receipt.ReceiptFields = .{
        .model_digest = @splat(0x11),
        .contract_digest = @splat(0x22),
        .prompt_hash = @splat(0x33),
        .state_hash = @splat(0x44),
        .tfsnap_sha256 = @splat(0x55),
        .continuation_hash = @splat(0x66),
        .prompt_tokens = 12,
        .prefix_generated_tokens = 8,
        .continuation_tokens = 16,
        .sampling_mode = "seeded",
        .seed = 42,
        .temperature_e6 = 800_000,
        .uncompressed_bytes = 262_144,
        .compressed_tfsnap_bytes = 198_400,
        .compression_ratio_e6 = receipt.ratioE6(262_144, 198_400),
        .freeze_us = 1420,
        .thaw_us = 890,
        .code_rev = "e4fde62e6c",
        .exact_match = true,
    };

    const json_doc = try receipt.signToJson(gpa, fields, kp);
    defer gpa.free(json_doc);

    var verified = try receipt.verifyJson(gpa, json_doc, kp.public_key.toBytes());
    defer verified.deinit();
    try t.expect(verified.fields.exact_match);
    try t.expectEqual(@as(u64, 42), verified.fields.seed);
    try t.expectEqual(@as(u64, 1420), verified.fields.freeze_us);

    try t.expectError(error.UntrustedPublicKey, receipt.verifyJson(gpa, json_doc, other_kp.public_key.toBytes()));

    const tampered = try std.mem.replaceOwned(u8, gpa, json_doc, "\"exact_match\": true", "\"exact_match\": false");
    defer gpa.free(tampered);
    try t.expectError(error.InvalidSignature, receipt.verifyJson(gpa, tampered, kp.public_key.toBytes()));
}

test "agent_hibernate: synthetic GGUF end-to-end greedy, seeded, and 4-way fork match control bit-for-bit" {
    const gpa = t.allocator;
    const io = t.io;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();

    const raw = try buildTinyGguf(gpa);
    defer gpa.free(raw);
    try tmp.dir.writeFile(io, .{ .sub_path = "tiny.gguf", .data = raw });
    const path = try tmp.dir.realPathFileAlloc(io, "tiny.gguf", a);

    var problem: []const u8 = "";
    var rt = try runner.LoadedRuntime.open(gpa, io, path, a, &problem);
    defer rt.deinit();

    const prompt = [_]u32{ 1, 2, 3 };
    const modes = [_]format.SamplingState{
        .{ .enabled = false },
        .{ .enabled = true, .seed = 20261225, .temperature = 0.85, .top_k = 8, .top_p = 0.95 },
    };

    for (modes) |mode| {
        var frozen = try runner.runFreeze(gpa, io, &rt, .{
            .prompt_tokens = &prompt,
            .prefix_steps = 4,
            .sampling = mode,
            .tool_state_json = "{\"step\":4}",
        });
        defer frozen.deinit();

        var fresh_rt = try runner.LoadedRuntime.open(gpa, io, path, a, &problem);
        defer fresh_rt.deinit();
        var thawed = try runner.runThaw(gpa, io, &fresh_rt, frozen.freeze_res.bytes, .{ .steps = 6 });
        defer thawed.deinit();

        var ctrl = try runner.runControl(gpa, &fresh_rt, &prompt, 4, &.{}, 6, mode);
        defer ctrl.deinit();

        try t.expectEqualSlices(u32, ctrl.prefix_tokens, frozen.prefix_tokens);
        try t.expectEqualSlices(u32, ctrl.continuation_tokens, thawed.continuation_tokens);
        try t.expectEqualSlices(u8, &ctrl.continuation_hash, &thawed.continuation_hash);
    }

    var root_frozen = try runner.runFreeze(gpa, io, &rt, .{ .prompt_tokens = &prompt, .prefix_steps = 3 });
    defer root_frozen.deinit();
    const b0 = [_]u32{ 4, 5 };
    const b1 = [_]u32{ 6, 7 };
    const b2 = [_]u32{ 8, 9 };
    const b3 = [_]u32{ 10, 11 };
    const branch_extras = [_][]const u32{ &b0, &b1, &b2, &b3 };

    var forks = try runner.runForkBatch(gpa, io, &rt, root_frozen.freeze_res.bytes, &branch_extras, 5);
    defer forks.deinit();

    for (branch_extras, forks.branches) |extra, br| {
        var ctrl = try runner.runControl(gpa, &rt, &prompt, 3, extra, 5, .{});
        defer ctrl.deinit();
        try t.expectEqualSlices(u32, ctrl.continuation_tokens, br.continuation_tokens);
        try t.expectEqualSlices(u8, &ctrl.continuation_hash, &br.continuation_hash);
    }
}

test "agent_hibernate: thaw input_hash commits the full input token sequence (prompt + extra tokens)" {
    const gpa = t.allocator;
    const io = t.io;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();

    const raw = try buildTinyGguf(gpa);
    defer gpa.free(raw);
    try tmp.dir.writeFile(io, .{ .sub_path = "tiny.gguf", .data = raw });
    const path = try tmp.dir.realPathFileAlloc(io, "tiny.gguf", a);

    var problem: []const u8 = "";
    var rt = try runner.LoadedRuntime.open(gpa, io, path, a, &problem);
    defer rt.deinit();

    const prompt = [_]u32{ 1, 2, 3 };
    var frozen = try runner.runFreeze(gpa, io, &rt, .{ .prompt_tokens = &prompt, .prefix_steps = 3 });
    defer frozen.deinit();

    const extra = [_]u32{ 5, 7 };
    const full = prompt ++ extra;
    var fresh_rt = try runner.LoadedRuntime.open(gpa, io, path, a, &problem);
    defer fresh_rt.deinit();

    var with_extra = try runner.runThaw(gpa, io, &fresh_rt, frozen.freeze_res.bytes, .{ .steps = 2, .extra_tokens = &extra });
    defer with_extra.deinit();
    try t.expectEqualSlices(u8, &runner.hashTokenIds(&prompt), &with_extra.prompt_hash);
    try t.expectEqualSlices(u8, &runner.hashTokenIds(&full), &with_extra.input_hash);
    try t.expect(!std.mem.eql(u8, &with_extra.prompt_hash, &with_extra.input_hash));

    var plain = try runner.runThaw(gpa, io, &fresh_rt, frozen.freeze_res.bytes, .{ .steps = 2 });
    defer plain.deinit();
    try t.expectEqualSlices(u8, &runner.hashTokenIds(&prompt), &plain.input_hash);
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

test "agent_hibernate: full 64KiB f32_split16 boundary chunk round-trips losslessly" {
    const gpa = t.allocator;
    const kv_f32 = try makeDeterministicKvF32(gpa, 16, 16, 80);
    defer gpa.free(kv_f32);
    const md: [32]u8 = @splat(0x77);
    const cd: [32]u8 = @splat(0x88);
    const tokens = [_]u32{ 1, 2, 3, 4 };
    var frozen = try format.freeze(gpa, .{
        .backend = .cpu_gguf_f32,
        .kv_layout = .f32_split16,
        .model_digest = md,
        .contract_digest = cd,
        .layers = 16,
        .kv_heads = 2,
        .head_dim = 40,
        .seq_len = 16,
        .prompt_len = 4,
        .vocab_size = 0,
        .tokens = &tokens,
        .kv_bytes = kv_f32,
    });
    defer frozen.deinit();
    try t.expect(frozen.kv_pages >= 4);
    var thawed = try format.thaw(gpa, frozen.bytes, md, cd);
    defer thawed.deinit();
    try t.expectEqualSlices(u8, kv_f32, thawed.kv_bytes);
}

test "agent_hibernate: crafted state_sha256 mismatch with valid outer SHA-256 fails closed without double-free" {
    const gpa = t.allocator;
    const kv_bf16 = try makeDeterministicKvBf16(gpa, 1, 8, 16);
    defer gpa.free(kv_bf16);
    const rec = try gpa.alloc(u8, 16);
    defer gpa.free(rec);
    @memset(rec, 0x5a);
    const md: [32]u8 = @splat(0x11);
    const cd: [32]u8 = @splat(0x22);
    const tokens = [_]u32{ 5, 6, 7 };

    var frozen = try format.freeze(gpa, .{
        .backend = .cuda_bf16,
        .kv_layout = .bf16,
        .model_digest = md,
        .contract_digest = cd,
        .layers = 1,
        .kv_heads = 1,
        .head_dim = 16,
        .seq_len = 8,
        .prompt_len = 3,
        .vocab_size = 0,
        .tokens = &tokens,
        .tool_state_json = "{\"k\":1}",
        .recurrent_bytes = rec,
        .kv_bytes = kv_bf16,
    });
    defer frozen.deinit();

    const crafted = try gpa.dupe(u8, frozen.bytes);
    defer gpa.free(crafted);
    crafted[224] ^= 0x01;
    var outer: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(crafted[0 .. crafted.len - 32], &outer, .{});
    @memcpy(crafted[crafted.len - 32 ..], &outer);

    try t.expectError(error.StateDigestMismatch, format.thaw(gpa, crafted, md, cd));
}

test "agent_hibernate: non-admin model_path override on control route is refused fail-closed" {
    try t.expectError(error.ModelPathOverrideDenied, runner.resolveServedModelPath("served.gguf", "other.gguf", false));
    try t.expectEqualStrings("served.gguf", try runner.resolveServedModelPath("served.gguf", null, false));
    try t.expectEqualStrings("other.gguf", try runner.resolveServedModelPath("served.gguf", "other.gguf", true));
    try t.expectError(error.UnsupportedModel, runner.resolveServedModelPath("served.gguf", "not-gguf.bin", true));
}

test "agent_hibernate: CowSession initFromThawed and fork clean up cleanly on partial OOM" {
    const gpa = t.allocator;
    const kv_bf16 = try makeDeterministicKvBf16(gpa, 1, 8, 16);
    defer gpa.free(kv_bf16);
    const rec = try gpa.alloc(u8, 16);
    defer gpa.free(rec);
    @memset(rec, 0x3c);
    var frozen = try format.freeze(gpa, .{
        .backend = .cpu_qwen35_bf16_ssm,
        .kv_layout = .bf16,
        .model_digest = @splat(0xaa),
        .contract_digest = @splat(0xbb),
        .layers = 1,
        .kv_heads = 1,
        .head_dim = 16,
        .seq_len = 8,
        .prompt_len = 3,
        .vocab_size = 0,
        .tokens = &.{ 1, 2, 3 },
        .tool_state_json = "{\"tool\":\"ok\"}",
        .recurrent_bytes = rec,
        .kv_bytes = kv_bf16,
    });
    defer frozen.deinit();
    var thawed = try format.thaw(gpa, frozen.bytes, @splat(0xaa), @splat(0xbb));
    defer thawed.deinit();

    const Ctx = struct {
        fn run(al: std.mem.Allocator, th: *const format.ThawedSession) !void {
            var pool = cow.CowPagePool.init(al, 128);
            defer pool.deinit();
            var root = try cow.CowSession.initFromThawed(al, &pool, th);
            defer root.deinit();
            var child = try root.fork(1);
            defer child.deinit();
        }
    };
    try t.checkAllAllocationFailures(gpa, Ctx.run, .{&thawed});
}
