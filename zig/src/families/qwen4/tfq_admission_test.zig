//! The TFQ-4.60 pack on Metal at 32,768 tokens: which startup flag leaves the default MTP head its memory.
const std = @import("std");
const t = std.testing;
const a = t.allocator;
const cfg = @import("config.zig");
const admission = @import("native_admission.zig");
const draw = @import("metal_draw.zig");
const Layout = @import("state_layout.zig").Layout;

/// Stored bytes of the V2b headers' tensors that `keep` selects.
fn stored(comptime keep: fn ([]const u8) bool) !u64 {
    const parsed = try std.json.parseFromSlice(std.json.Value, a, @embedFile("fixtures/tfq-v2b-headers.json"), .{});
    defer parsed.deinit();
    var sum: u64 = 0;
    var files = parsed.value.object.iterator();
    while (files.next()) |file| {
        var tensors = file.value_ptr.object.iterator();
        while (tensors.next()) |tensor| {
            if (std.mem.eql(u8, tensor.key_ptr.*, "__metadata__") or !keep(tensor.key_ptr.*)) continue;
            const span = tensor.value_ptr.object.get("data_offsets").?.array.items;
            sum += @as(u64, @intCast(span[1].integer - span[0].integer));
        }
    }
    return sum;
}
fn isHead(name: []const u8) bool {
    return std.mem.startsWith(u8, name, "mtp.");
}
/// On the device: every dense tensor but the head, the vision tower and the lexical tables, which stay mapped.
fn isDense(name: []const u8) bool {
    return !isHead(name) and std.mem.indexOf(u8, name, "visual") == null and std.mem.indexOf(u8, name, ".ple") == null and std.mem.indexOf(u8, name, "embed_tokens") == null;
}
/// The 4.60 pack's TFP6 expert sidecars, from the recorded release rows.
fn expertBytes() !u64 {
    const parsed = try std.json.parseFromSlice(std.json.Value, a, @embedFile("fixtures/tfq-cuda-preflight.json"), .{});
    defer parsed.deinit();
    var sum: u64 = 0;
    for (parsed.value.object.get("rows").?.array.items) |row| {
        if (std.mem.eql(u8, row.array.items[0].string, "4.60")) sum += @intCast(row.array.items[5].integer);
    }
    return sum;
}

const Pack = struct {
    c: cfg.Config,
    weights: u64,
    lane: u64,
    head: u64,
    head_lane: u64,
    fn open() !Pack {
        var p: cfg.Problem = .{};
        var c = try cfg.parse(a, @embedFile("fixtures/tfq-v2b-config.json"), &p);
        errdefer c.deinit();
        var head_c = c;
        head_c.layers = 1;
        head_c.kinds[0] = .indexed_attention;
        head_c.ple[0] = false;
        head_c.ple_count = 0;
        const g = try admission.check(&c, .metal, &p);
        const shape: admission.ScratchShape = .{ .rows = 128, .call_rows = 128, .logit_rows = 1, .streams = 1, .capacity = 32768 };
        return .{
            .c = c,
            .weights = try stored(isDense) + try expertBytes(),
            .lane = try (try Layout.of(&c, 32768)).deviceBytes(admission.serving_window),
            .head = try stored(isHead) + try admission.scratchBytes(&c, g, .metal, shape),
            .head_lane = try (try Layout.of(&head_c, 32768)).deviceBytes(128) + c.wide() * 2,
        };
    }
};
const Admitted = struct { streams: usize, mtp: bool };

/// native_host's Metal open: cache, then the most lanes that fit, then the head from what the engine and drawer left.
fn admit(k: *Pack, room: u64, parallel_one: bool, cache_zero: bool) !?Admitted {
    var p: cfg.Problem = .{};
    const cache: u64 = if (cache_zero) 0 else @min(@as(u64, 8) << 30, room / 10);
    var streams: usize = if (parallel_one) 1 else 8;
    while (streams > 0) : (streams -= 1) {
        const lanes_draw = try draw.drawBytes(k.c.vocab, @min(@as(usize, 128), streams * 16), streams);
        if (cache + lanes_draw > room) continue;
        const o: admission.Options = .{ .capacity = 32768, .streams = streams, .budget = room - cache - lanes_draw };
        const weights: @import("mapped_admission.zig").Weights = .{ .fixed = k.weights, .tfp6 = true };
        const plan = admission.Plan.make(&k.c, .metal, try weights.atRows(try admission.maxBatchRows(o)), o, &p) catch |err| {
            if (err == error.Qwen4PathDoesNotFit) continue;
            return err;
        };
        const left = room -| plan.device -| try draw.drawBytes(k.c.vocab, try admission.verifyRows(o), streams) -| cache;
        return .{ .streams = streams, .mtp = k.head + streams * k.head_lane <= left };
    }
    return null;
}

test "Qwen4 TFQ admission: at 32,768 tokens one lane costs less than the default MTP head, wide prefill stays off" {
    var k = try Pack.open();
    defer k.c.deinit();
    try t.expect(k.head + k.head_lane > k.lane);
    try t.expect(k.lane > 1800 << 20 and k.head + k.head_lane < 2 << 30);
    // the pack's dense layers are MLX affine and its experts TFP6 sidecars: no EXL3, so prompts go 16 rows a pass
    try t.expect(k.c.quant.mode != .exl3);
    try t.expectEqual(@as(usize, 16), admission.serving_window);
}

test "Qwen4 TFQ admission: --parallel 1 alone frees the head; --prompt-cache-gib 0 alone only once eight lanes fit" {
    var k = try Pack.open();
    defer k.c.deinit();
    var only_parallel = false;
    var either = false;
    var room: u64 = 28 << 30;
    while (room <= 56 << 30) : (room += 1 << 28) {
        const base = (try admit(&k, room, false, false)).?;
        const one = (try admit(&k, room, true, false)).?;
        const free = (try admit(&k, room, false, true)).?;
        // below eight, auto lanes leave less than one lane over, and the head costs more than that
        if (base.streams < 8) try t.expect(!base.mtp);
        if (free.streams < 8) try t.expect(!free.mtp);
        try t.expect(one.streams == 1 and one.mtp);
        if (!base.mtp) {
            if (free.mtp) either = true else only_parallel = true;
        }
    }
    try t.expect(only_parallel and either);
    // --no-thinking is a server default for replies: the engine's open options carry nothing about thinking
    inline for (@typeInfo(@import("core").api.Open).@"struct".field_names) |name| try t.expect(std.mem.indexOf(u8, name, "think") == null);
}
