//! Admission gate and resume tests: prefix reads, snapshot vs recompute routes, and exact continuation equality.
const std = @import("std");
const format = @import("format.zig");
const gate = @import("gate.zig");
const admission = @import("admission.zig");
const runner = @import("gguf_runner.zig");
const tiny = @import("agent_hibernate_test.zig");
const t = std.testing;

test "agent_hibernate: readPrefix returns stored tokens and tool state without decoding KV pages" {
    const gpa = t.allocator;
    const kv = try gpa.alloc(u8, 2 * 2 * 4 * 2 * 16 * 4);
    defer gpa.free(kv);
    @memset(kv, 0);
    var frozen = try format.freeze(gpa, .{
        .backend = .cpu_gguf_f32,
        .kv_layout = .f32_split16,
        .model_digest = @splat(1),
        .contract_digest = @splat(2),
        .layers = 2,
        .kv_heads = 2,
        .head_dim = 16,
        .seq_len = 4,
        .prompt_len = 3,
        .vocab_size = 16,
        .sampling = .{ .enabled = true, .seed = 7, .temperature = 0.8, .top_k = 0, .top_p = 1.0 },
        .tokens = &.{ 1, 2, 3, 4 },
        .tool_state_json = "{\"tool\":\"read\"}",
        .kv_bytes = kv,
    });
    defer frozen.deinit();
    var prefix = try format.readPrefix(gpa, frozen.bytes);
    defer prefix.deinit();
    try t.expectEqualSlices(u32, &.{ 1, 2, 3, 4 }, prefix.tokens);
    try t.expectEqualStrings("{\"tool\":\"read\"}", prefix.tool_state_json);
    try t.expectEqual(@as(u32, 4), prefix.header.seq_len);
    try t.expectEqual(@as(u32, 3), prefix.header.prompt_len);
    try t.expect(prefix.header.sampling.enabled);
    try t.expectEqual(@as(u64, 7), prefix.header.sampling.seed);
    // A damaged trailer is refused before any token is trusted.
    frozen.bytes[frozen.bytes.len - 1] ^= 1;
    try t.expectError(error.SnapshotChecksumMismatch, format.readPrefix(gpa, frozen.bytes));
}

fn testSnapshot(gpa: std.mem.Allocator, io: std.Io, rt: *const runner.LoadedRuntime, prompt: []const u32, tool: bool, force_recompute: bool) !runner.FreezeOutput {
    const prefix_steps: u32 = 4;
    var frozen = try runner.runFreeze(gpa, io, rt, .{
        .prompt_tokens = prompt,
        .prefix_steps = prefix_steps,
        .tool_state_json = if (tool) "{\"step\":4}" else "",
    });
    if (force_recompute) {
        frozen.freeze_res.bytes[128] ^= 1;
        recomputeTrailer(frozen.freeze_res.bytes);
    }
    return frozen;
}

fn recomputeTrailer(bytes: []u8) void {
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(bytes[0 .. bytes.len - 32], &digest, .{});
    @memcpy(bytes[bytes.len - 32 ..], &digest);
}

test "agent_hibernate: resume chooses snapshot or recompute and both continue bit-for-bit" {
    const gpa = t.allocator;
    const io = t.io;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const raw = try tiny.buildTinyGguf(gpa);
    defer gpa.free(raw);
    try tmp.dir.writeFile(io, .{ .sub_path = "tiny.gguf", .data = raw });
    const path = try tmp.dir.realPathFileAlloc(io, "tiny.gguf", a);
    var problem: []const u8 = "";
    var rt = try runner.LoadedRuntime.open(gpa, io, path, a, &problem);
    defer rt.deinit();
    const prompt = [_]u32{ 1, 2, 3 };
    const steps: u32 = 6;

    var frozen = try testSnapshot(gpa, io, &rt, &prompt, true, false);
    defer frozen.deinit();
    var ctrl = try runner.runControl(gpa, &rt, &prompt, 4, &.{}, steps, .{});
    defer ctrl.deinit();

    // No rates: a matching manifest takes the exact snapshot route.
    var snap = try admission.run(gpa, io, &rt, frozen.freeze_res.bytes, &.{}, steps, .{});
    defer snap.deinit();
    try t.expectEqual(gate.Route.snapshot, snap.decision.route);
    try t.expectEqual(gate.Reason.exact_snapshot, snap.decision.reason);
    try t.expectEqual(@as(?u64, null), snap.decision.restore_ms);
    try t.expectEqualSlices(u32, ctrl.continuation_tokens, snap.continuation_tokens);
    try t.expectEqualSlices(u8, &ctrl.continuation_hash, &snap.continuation_hash);
    try t.expectEqualStrings("{\"step\":4}", snap.tool_state_json);

    // Measured rates that make recompute cheaper select the recompute route and still reproduce the same tokens.
    var fast = try admission.run(gpa, io, &rt, frozen.freeze_res.bytes, &.{}, steps, .{ .prefill_tokens_per_s = 1_000_000, .snapshot_read_bytes_per_s = 1, .snapshot_decode_bytes_per_s = 1 });
    defer fast.deinit();
    try t.expectEqual(gate.Route.recompute, fast.decision.route);
    try t.expectEqual(gate.Reason.slower_than_recompute, fast.decision.reason);
    try t.expect(fast.decision.restore_ms != null and fast.decision.recompute_ms != null);
    try t.expectEqualSlices(u32, ctrl.continuation_tokens, fast.continuation_tokens);
    try t.expectEqualSlices(u8, &ctrl.continuation_hash, &fast.continuation_hash);
    try t.expectEqualStrings("{\"step\":4}", fast.tool_state_json);

    // A snapshot for another model manifest is refused and rebuilt from its stored tokens.
    var other = try testSnapshot(gpa, io, &rt, &prompt, false, true);
    defer other.deinit();
    var rebuilt = try admission.run(gpa, io, &rt, other.freeze_res.bytes, &.{}, steps, .{});
    defer rebuilt.deinit();
    try t.expectEqual(gate.Route.recompute, rebuilt.decision.route);
    try t.expectEqual(gate.Reason.model_mismatch, rebuilt.decision.reason);
    try t.expectEqualSlices(u32, ctrl.continuation_tokens, rebuilt.continuation_tokens);
    try t.expectEqualSlices(u8, &ctrl.continuation_hash, &rebuilt.continuation_hash);
    try t.expect(rebuilt.tool_state_json.len == 0);
}

test "agent_hibernate: resume preserves seeded sampling and extra_tokens bit-for-bit on both routes" {
    const gpa = t.allocator;
    const io = t.io;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const raw = try tiny.buildTinyGguf(gpa);
    defer gpa.free(raw);
    try tmp.dir.writeFile(io, .{ .sub_path = "tiny.gguf", .data = raw });
    const path = try tmp.dir.realPathFileAlloc(io, "tiny.gguf", a);
    var problem: []const u8 = "";
    var rt = try runner.LoadedRuntime.open(gpa, io, path, a, &problem);
    defer rt.deinit();
    const prompt = [_]u32{ 1, 2, 3 };
    const extra = [_]u32{ 4, 5 };
    const steps: u32 = 6;
    const sampling: format.SamplingState = .{ .enabled = true, .seed = 42, .temperature = 0.8, .top_k = 8, .top_p = 0.95 };

    var frozen = try runner.runFreeze(gpa, io, &rt, .{
        .prompt_tokens = &prompt,
        .prefix_steps = 4,
        .sampling = sampling,
        .tool_state_json = "{\"k\":\"v\"}",
    });
    defer frozen.deinit();
    var ctrl = try runner.runControl(gpa, &rt, &prompt, 4, &extra, steps, sampling);
    defer ctrl.deinit();

    var snap = try admission.run(gpa, io, &rt, frozen.freeze_res.bytes, &extra, steps, .{});
    defer snap.deinit();
    try t.expectEqual(gate.Route.snapshot, snap.decision.route);
    try t.expectEqualSlices(u32, ctrl.continuation_tokens, snap.continuation_tokens);
    try t.expectEqualSlices(u8, &ctrl.continuation_hash, &snap.continuation_hash);
    try t.expectEqualStrings("{\"k\":\"v\"}", snap.tool_state_json);

    var fast = try admission.run(gpa, io, &rt, frozen.freeze_res.bytes, &extra, steps, .{
        .prefill_tokens_per_s = 1_000_000,
        .snapshot_read_bytes_per_s = 1,
        .snapshot_decode_bytes_per_s = 1,
    });
    defer fast.deinit();
    try t.expectEqual(gate.Route.recompute, fast.decision.route);
    try t.expectEqualSlices(u32, ctrl.continuation_tokens, fast.continuation_tokens);
    try t.expectEqualSlices(u8, &ctrl.continuation_hash, &fast.continuation_hash);
    try t.expectEqualStrings("{\"k\":\"v\"}", fast.tool_state_json);
}
