//! The in-place Qwen27 conv commit against its replaced commit/publish pair through the registered Metal gates.
const std = @import("std");
const mtl = @import("metal");
const tf = @import("tensorfold");
const contract = @import("contract");
const sources = @import("kernel_sources");
const rig_ = @import("rig.zig");
const bits = @import("metal_glm_bits.zig");
const c = contract.spec;
const g = contract.gates;
const Params = tf.qwen27.gdn_contract.Params;
const Keep = tf.qwen27.gdn_contract.Keep;
const nk = 1;
const nv = 2;
const dk = 128;
const dv = 128;
const channels = 2 * nk * dk + nv * dv;
const slots = 4;
const max_rows = 8;
const CaseRow = struct { taps: u32, parents: []const i32, paths: [2][]const u32 };
// Shape k selects a served tree; n is its tap count. The first has five rows for gate 1's clamped shape.
const cases = [_]CaseRow{
    .{ .taps = 4, .parents = &.{ -1, 0, 0, 2, 2 }, .paths = .{ &.{ 0, 2, 4 }, &.{} } },
    .{ .taps = 4, .parents = &.{-1}, .paths = .{ &.{0}, &.{} } },
    .{ .taps = 4, .parents = &.{ -1, 0 }, .paths = .{ &.{ 0, 1 }, &.{} } },
    .{ .taps = 4, .parents = &.{ -1, 0, 1 }, .paths = .{ &.{ 0, 1, 2 }, &.{} } },
    .{ .taps = 4, .parents = &.{ -1, 0, 1, 2, 3, 4, 5, 6 }, .paths = .{ &.{ 0, 1, 2, 3, 4, 5, 6, 7 }, &.{} } },
    .{ .taps = 4, .parents = &.{-1}, .paths = .{ &.{}, &.{} } },
    .{ .taps = 4, .parents = &.{ -1, 0 }, .paths = .{ &.{ 0, 1 }, &.{} } },
    .{ .taps = 2, .parents = &.{ -1, 0, 1 }, .paths = .{ &.{ 0, 1, 2 }, &.{0} } },
    .{ .taps = 8, .parents = &.{ -1, 0, 1 }, .paths = .{ &.{ 0, 1, 2 }, &.{0} } },
};
const served = blk: {
    var out: [cases.len]c.Shape = undefined;
    for (cases, 0..) |row, i| out[i] = .{ .rows = row.parents.len, .n = row.taps, .k = i };
    break :blk out;
};
fn none(_: c.Shape) usize {
    return 0;
}
fn rowFor(shape: c.Shape) ?CaseRow {
    for (cases, 0..) |row, i| if (shape.rows == row.parents.len and shape.n == row.taps and shape.k == i) return row;
    return null;
}

pub const Case = struct {
    control: bool,
    pipes: [3]?mtl.Pipeline = .{ null, null, null },

    pub fn init(a: std.mem.Allocator, device: mtl.Device, control: bool) !Case {
        var out: Case = .{ .control = control };
        errdefer out.deinit();
        const text = if (control) try std.mem.replaceOwned(u8, a, sources.core_deltanet, "conv[(base + s) * channels + at.x]", "conv[(base + t) * channels + at.x]") else try a.dupe(u8, sources.core_deltanet);
        defer a.free(text);
        for ([_][]const u8{ "tf_delta_gdn_conv_commit_in_place", "tf_delta_gdn_conv_commit", "tf_delta_gdn_publish_conv" }, 0..) |name, i| out.pipes[i] = try rig_.pipeline(device, text, name);
        return out;
    }
    pub fn deinit(p: *Case) void {
        for (&p.pipes) |*pipe| if (pipe.*) |v| {
            v.deinit();
            pipe.* = null;
        };
    }
    pub fn spec(p: *const Case) c.Spec {
        return .{
            .name = if (p.control) "control: qwen27 conv in-place stale taps" else "qwen27 conv in-place",
            .accum = .none,
            .out = .raw,
            .depth = none,
            .in_place = true,
            .served = &served,
            .replaces = "tf_delta_gdn_conv_commit then tf_delta_gdn_publish_conv",
            .nan = .{ .stated = "every history word, including NaN payloads and untouched slots, equals the replaced pair" },
            .sums = .{ .f16 = 0, .bf16 = 0, .why = "word movement has no arithmetic or rounding" },
        };
    }
    pub fn layout(_: *const Case, shape: c.Shape) ?bits.Layout {
        const row = rowFor(shape) orelse return null;
        const width = (row.taps - 1) * channels;
        var out: bits.Layout = .{};
        _ = out.add(.inout, slots * width * 2, .bf16);
        _ = out.add(.scratch, slots * width * 2, .int);
        _ = out.add(.input, max_rows * channels * 2, .int);
        _ = out.add(.input, max_rows * 4, .int);
        _ = out.add(.input, 2 * @sizeOf(Keep), .int);
        _ = out.add(.input, max_rows * 8 * 4, .int);
        return out;
    }
    pub fn fill(_: *const Case, shape: c.Shape, fill_kind: g.Fill, seed: u64, data: [][]u8) !void {
        const row = rowFor(shape).?;
        const kept = row.taps - 1;
        const width = kept * channels;
        var prng = std.Random.DefaultPrng.init(seed);
        const random = prng.random();
        const history = std.mem.bytesAsSlice(u16, data[0]);
        const projection = std.mem.bytesAsSlice(u16, data[2]);
        for (history) |*x| x.* = random.int(u16);
        for (projection) |*x| x.* = random.int(u16);
        if (fill_kind == .nonfinite) {
            history[0] = 0x7fc0;
            history[width] = 0x7f80;
            projection[0] = 0xff80;
        }
        const kept_rows = std.mem.bytesAsSlice(u32, data[3]);
        @memset(kept_rows, 0);
        var first: usize = 0;
        for (row.paths) |path| {
            @memcpy(kept_rows[first..][0..path.len], path);
            first += path.len;
        }
        const keeps = std.mem.bytesAsSlice(Keep, data[4]);
        keeps[0] = .{ .first = 0, .rows = @intCast(row.paths[0].len), .state_slot = 0, .next_slot = 0 };
        keeps[1] = .{ .first = @intCast(row.paths[0].len), .rows = @intCast(row.paths[1].len), .state_slot = 2, .next_slot = 2 };
        const windows = std.mem.bytesAsSlice(u32, data[5]);
        @memset(windows, 0);
        for (row.parents, 0..) |_, index| for (0..row.taps) |tap| {
            const behind = row.taps - 1 - tap;
            var ancestor: i32 = @intCast(index);
            var hops: usize = 0;
            while (hops < behind and ancestor >= 0) : (hops += 1) ancestor = row.parents[@intCast(ancestor)];
            windows[index * row.taps + tap] = @intCast(if (ancestor >= 0) kept + @as(usize, @intCast(ancestor)) else kept - (behind - hops + 1));
        };
    }
    pub fn encode(p: *const Case, e: mtl.ComputeEncoder, refs: []const rig_.Ref, shape: c.Shape, new: bool) void {
        const row = rowFor(shape).?;
        const params: Params = .{ .rows = @intCast(shape.rows), .nk = nk, .nv = nv, .dk = dk, .dv = dv, .taps = row.taps, .slots = slots, .weight_flags = 0, .eps = 1e-6 };
        if (new) {
            e.setPipeline(p.pipes[0].?);
            for ([_]usize{ 0, 2, 3, 4, 5 }, 0..) |index, binding| e.setBuffer(refs[index].buf, refs[index].off, binding);
            e.setValue(params, 5);
            e.dispatchThreads(.{ .width = channels, .height = 2 }, .{ .width = 32 });
            return;
        }
        e.setPipeline(p.pipes[1].?);
        for ([_]usize{ 0, 2, 3, 4, 5 }, 0..) |index, binding| e.setBuffer(refs[index].buf, refs[index].off, binding);
        e.setValue(params, 5);
        e.setBuffer(refs[1].buf, refs[1].off, 6);
        e.dispatchThreads(.{ .width = (row.taps - 1) * channels, .height = 2 }, .{ .width = 32 });
        // The rig's serial encoder orders this replaced commit before publication.
        e.setPipeline(p.pipes[2].?);
        e.setBuffer(refs[1].buf, refs[1].off, 0);
        e.setBuffer(refs[4].buf, refs[4].off, 1);
        e.setValue(params, 2);
        e.setBuffer(refs[0].buf, refs[0].off, 3);
        e.dispatchThreads(.{ .width = (row.taps - 1) * channels, .height = 2 }, .{ .width = 32 });
    }
};

pub const Probe = bits.Probe(Case);
