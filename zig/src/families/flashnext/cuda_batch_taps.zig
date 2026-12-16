//! An external drafter's taps: each tapped layer's output streams, reduced, into the stream's ring by position.
//! One engine serves a process, so the plan and the rings' table are the module's; a pass finds its ring by Seq.gen.
//! Adapted from drowzeys/keys-TF-Qwen4-35B-NVFP4-DFlash2-DGX-Spark (Apache-2.0).
const std = @import("std");
const cuda = @import("cuda");
const wt = @import("cuda_prompt_wt.zig");
const parts = @import("cuda_batch_state.zig");

/// Device-table descriptor for one lane in `tf_dspark16_tap_rows_lanes` (ABI-exact to `DsparkTapLaneJob` in thor_dspark16.cu).
pub const DevTapJob = extern struct {
    ring: u64 = 0,
    row0: c_int = 0,
    rows: c_int = 0,
};

comptime {
    if (@sizeOf(DevTapJob) != 16) @compileError("DevTapJob must be 16 bytes");
    if (parts.dev_roll_off % 16 != 0) @compileError("dev_roll_off must be 16-byte aligned");
    if (parts.dev_max_lanes * @sizeOf(DevTapJob) > parts.dev_roll_max * @sizeOf(parts.RollBatchJob)) {
        @compileError("DevTapJob table exceeds dev_roll region in lanes_dev");
    }
}

/// The streams' mean, their sum, one stream alone, or the next layer's mixed read-out row (TF_FLASHNEXT_TAP).
pub const Mode = enum(u8) { mean = 0, sum = 1, stream0 = 2, stream1 = 3, stream2 = 4, stream3 = 5, mixed = 6 };

pub const Plan = struct {
    layers: [8]u32 = @splat(0),
    n: usize = 0,
    /// Rows a ring holds: position p's taps sit at row p % ring_rows.
    ring_rows: usize = 0,
    mode: Mode = .mean,

    pub fn rowBytes(p: Plan) usize {
        return p.n * wt.dims * 2;
    }
};

pub var plan: Plan = .{};

const Ring = struct { gen: u64, ptr: u64 };
var rings: [128]Ring = undefined;
var held: usize = 0;

pub const v16_cold_tap_clamp_env = "TF_THOR_V16_COLD_TAP_CLAMP";
/// DSpark-16 SWA KV ring capacity (2,048 tokens); cold-prefill tokens strictly before `n - 2048` are never read.
pub const v16_cold_tap_tail_rows: usize = 2048;

pub fn v16ColdTapClampFrom(v: ?[]const u8) bool {
    const s = v orelse return false;
    return std.mem.eql(u8, s, "1") or std.ascii.eqlIgnoreCase(s, "true") or std.ascii.eqlIgnoreCase(s, "on");
}

pub fn v16ColdTapClampEnabled() bool {
    return v16ColdTapClampFrom(if (std.c.getenv(v16_cold_tap_clamp_env)) |v| std.mem.span(v) else null);
}

/// First `att_rows`-aligned row offset in `[0, n)` that preserves at least the final `keep_tail` rows.
/// Rounding down to a multiple of `att_rows` preserves exact `s.pos + (r0 / att_rows) * 16` addressing.
pub fn coldTapStartRow(n: usize, keep_tail: usize, att_rows: usize) usize {
    if (att_rows == 0 or keep_tail == 0 or n <= keep_tail) return 0;
    return ((n - keep_tail) / att_rows) * att_rows;
}

/// Optional device-table multi-lane tap kernel (`tf_dspark16_tap_rows_lanes`) registered by Q4-DSpark-16.
/// When staged into `s.lanes_dev + parts.dev_roll_off`, unlocks `dev_ok = true` pooled CUDA graphs even with taps active.
var dev_tap_fn: ?cuda.Function = null;
var dev_staged_lanes_dev: u64 = 0;
var dev_staged_widest: usize = 0;
/// When > 0 (V14 Phase 1A hybrid mode), multi-lane passes with `n_lanes >= skip_min_lanes` skip unused tap writes
/// because those wide rounds route to Batched MTP (which consumes post-L39 HC4 streams, not tap rings).
var skip_min_lanes: usize = 0;

pub fn on() bool {
    return plan.n > 0;
}

pub fn registerDevTap(f: ?cuda.Function) void {
    dev_tap_fn = f;
    dev_staged_lanes_dev = 0;
    dev_staged_widest = 0;
}

pub fn devReady() bool {
    return dev_tap_fn != null;
}

pub fn setSkipMinLanes(min_lanes: usize) void {
    skip_min_lanes = min_lanes;
}

pub fn skipMinLanes() usize {
    return skip_min_lanes;
}

/// True when taps actually execute on a pass of `n_lanes` streams (0 = solo pass).
pub fn activeForLanes(n_lanes: usize) bool {
    if (plan.n == 0) return false;
    if (skip_min_lanes > 0 and n_lanes >= skip_min_lanes) return false;
    return true;
}

pub fn clearDevStaged() void {
    dev_staged_lanes_dev = 0;
    dev_staged_widest = 0;
}

/// Stage per-lane tap ring pointers into `s.lanes_dev + parts.dev_roll_off` (unused during forward `windowsBest`)
/// so `capture()` launches a single shape-invariant `tf_dspark16_tap_rows_lanes` kernel with zero per-stream pointers baked into CUDA graphs.
pub fn stageDev(pass: anytype) !void {
    dev_staged_lanes_dev = 0;
    dev_staged_widest = 0;
    const P = switch (@typeInfo(@TypeOf(pass))) {
        .pointer => |ptr| ptr.child,
        else => @TypeOf(pass),
    };
    if (comptime !@hasField(P, "lanes") or !@hasField(P, "s") or !@hasDecl(P, "upload")) return;
    const S = switch (@typeInfo(@FieldType(P, "s"))) {
        .pointer => |ptr| ptr.child,
        else => @FieldType(P, "s"),
    };
    if (comptime !@hasField(S, "lanes_dev") or !@hasDecl(S, "hostLanesDev")) return;
    const n_lanes = pass.lanes.len;
    if (n_lanes < 2 or n_lanes > parts.dev_max_lanes) return;
    if (!activeForLanes(n_lanes)) return;
    if (dev_tap_fn == null) return;
    const s = pass.s;
    if (s.lanes_dev == 0) return;

    const dev = s.hostLanesDev();
    const bytes_len = n_lanes * @sizeOf(DevTapJob);
    const slice = dev[parts.dev_roll_off .. parts.dev_roll_off + bytes_len];
    const jobs: []DevTapJob = @alignCast(std.mem.bytesAsSlice(DevTapJob, slice));
    var row0: usize = 0;
    var widest: usize = 0;
    for (pass.lanes, 0..) |l, i| {
        jobs[i] = .{
            .ring = ringOf(l.seq.gen) orelse 0,
            .row0 = @intCast(row0),
            .rows = @intCast(l.rows),
        };
        row0 += l.rows;
        widest = @max(widest, l.rows);
    }
    if (widest == 0) return;
    try pass.upload(s.lanes_dev + parts.dev_roll_off, slice);
    dev_staged_lanes_dev = s.lanes_dev;
    dev_staged_widest = widest;
}

/// The ring of the sequence numbered `gen` (never 0: the draft head's own views carry it).
pub fn bind(gen: u64, ptr: u64) !void {
    if (gen == 0 or held == rings.len) return error.TooManyTapRings;
    rings[held] = .{ .gen = gen, .ptr = ptr };
    held += 1;
}

pub fn unbind(gen: u64) void {
    for (rings[0..held], 0..) |r, i| if (r.gen == gen) {
        held -= 1;
        rings[i] = rings[held];
        return;
    };
}

fn ringOf(gen: u64) ?u64 {
    for (rings[0..held]) |r| if (r.gen == gen) return r.ptr;
    return null;
}

/// After layer `layer`'s attention read-out: the output of layer `layer - 1`, when tapped, into each row's ring.
pub fn capture(pass: anytype, layer: usize, n: usize) !void {
    if (plan.n == 0 or layer == 0) return;
    if (pass.lanes.len > 0 and !activeForLanes(pass.lanes.len)) return;
    const slot = std.mem.indexOfScalar(u32, plan.layers[0..plan.n], @intCast(layer - 1)) orelse return;
    if (comptime !@hasDecl(@TypeOf(pass.tri), "tapRows")) return;
    const s = pass.s;
    const mixed = plan.mode == .mixed;
    const src = if (mixed) s.mixed else s.h;
    const ss: usize = if (mixed) 1 else wt.streams;
    const mode: usize = if (mixed) 2 else @intFromEnum(plan.mode);
    const row = ss * wt.dims * 2;
    const width = plan.n * wt.dims;
    if (pass.lanes.len > 0) {
        if (dev_tap_fn) |f| {
            if (dev_staged_lanes_dev != 0 and dev_staged_lanes_dev == s.lanes_dev and dev_staged_widest > 0 and pass.lanes.len <= parts.dev_max_lanes) {
                var a: cuda.Args = .{};
                a.add(src);
                a.add(s.pos);
                a.add(s.lanes_dev + parts.dev_roll_off);
                a.add(@as(c_int, @intCast(plan.ring_rows)));
                a.add(@as(c_int, @intCast(width)));
                a.add(@as(c_int, @intCast(slot * wt.dims)));
                a.add(@as(c_int, @intCast(wt.dims)));
                a.add(@as(c_int, @intCast(ss)));
                a.add(@as(c_int, @intCast(mode)));
                try cuda.launch.launch(f, .{
                    .grid = .{ .x = @intCast(dev_staged_widest), .y = 1, .z = @intCast(pass.lanes.len) },
                    .block = .{ .x = 256, .y = 1, .z = 1 },
                }, pass.stream, &a);
                return;
            }
        }
        var row0: usize = 0;
        for (pass.lanes, 0..) |l, i| {
            if (ringOf(l.seq.gen)) |ring| try pass.tri.tapRows(src + row0 * row, s.pos + i * 16, ring, plan.ring_rows, width, slot * wt.dims, l.rows, wt.dims, ss, mode);
            row0 += l.rows;
        }
        return;
    }
    const ring = ringOf(pass.seq.gen) orelse return;
    const is_cold_prompt = blk: {
        const P = switch (@typeInfo(@TypeOf(pass))) {
            .pointer => |ptr| ptr.child,
            else => @TypeOf(pass),
        };
        if (comptime !@hasField(P, "hooks")) break :blk false;
        break :blk pass.hooks.prompt and pass.hooks.keep == null;
    };
    var r0: usize = if (is_cold_prompt and v16ColdTapClampEnabled())
        coldTapStartRow(n, v16_cold_tap_tail_rows, parts.att_rows)
    else
        0;
    while (r0 < n) : (r0 += parts.att_rows) {
        try pass.tri.tapRows(src + r0 * row, s.pos + (r0 / parts.att_rows) * 16, ring, plan.ring_rows, width, slot * wt.dims, @min(parts.att_rows, n - r0), wt.dims, ss, mode);
    }
}

test "a ring is found by its sequence's number until it is unbound, and number 0 is refused" {
    held = 0;
    try bind(7, 0x1000);
    try bind(9, 0x2000);
    try std.testing.expectEqual(@as(?u64, 0x2000), ringOf(9));
    unbind(7);
    try std.testing.expectEqual(@as(?u64, null), ringOf(7));
    try std.testing.expectEqual(@as(?u64, 0x2000), ringOf(9));
    try std.testing.expectError(error.TooManyTapRings, bind(0, 0x3000));
    unbind(9);
}

test "V14-P1 device-table taps: DevTapJob layout, hybrid skip threshold, and devReady toggle" {
    const t = std.testing;
    try t.expectEqual(@as(usize, 16), @sizeOf(DevTapJob));
    const saved_plan = plan;
    const saved_skip = skip_min_lanes;
    const saved_fn = dev_tap_fn;
    defer {
        plan = saved_plan;
        skip_min_lanes = saved_skip;
        dev_tap_fn = saved_fn;
        clearDevStaged();
    }

    plan = .{ .layers = .{ 19, 23, 27, 31, 35, 0, 0, 0 }, .n = 5, .ring_rows = 2048, .mode = .mean };
    // Phase 1A: skip taps when B >= 4 (Batched MTP handles wide batches), keep active for solo and B=2..3
    setSkipMinLanes(4);
    try t.expect(activeForLanes(0)); // solo
    try t.expect(activeForLanes(1));
    try t.expect(activeForLanes(2));
    try t.expect(activeForLanes(3));
    try t.expect(!activeForLanes(4));
    try t.expect(!activeForLanes(8));
    try t.expect(!activeForLanes(64));

    // Phase 1B: batched DSpark16 keeps taps active for all batch widths
    setSkipMinLanes(0);
    try t.expect(activeForLanes(4));
    try t.expect(activeForLanes(64));

    // No external drafter plan => inactive everywhere
    plan.n = 0;
    try t.expect(!activeForLanes(0));
    try t.expect(!activeForLanes(64));

    // devReady tracks registered device-table tap kernel
    registerDevTap(null);
    try t.expect(!devReady());
}

test "V16 cold-prefill tap clamp preserves exact final 2048 SWA rows and att_rows pos alignment" {
    const t = std.testing;
    try t.expect(!v16ColdTapClampFrom(null));
    try t.expect(!v16ColdTapClampFrom("0"));
    try t.expect(!v16ColdTapClampFrom("off"));
    try t.expect(v16ColdTapClampFrom("1"));
    try t.expect(v16ColdTapClampFrom("true"));
    try t.expect(v16ColdTapClampFrom("ON"));

    // Short prompts <= 2048 keep full range [0, n).
    try t.expectEqual(@as(usize, 0), coldTapStartRow(512, v16_cold_tap_tail_rows, parts.att_rows));
    try t.expectEqual(@as(usize, 0), coldTapStartRow(2048, v16_cold_tap_tail_rows, parts.att_rows));

    // 32,576-row cold prefill: start at 30,208 (59 * 512) -> 5 launches covering [30208, 32576) >= [30528, 32576).
    const s32576 = coldTapStartRow(32576, v16_cold_tap_tail_rows, parts.att_rows);
    try t.expectEqual(@as(usize, 30208), s32576);
    try t.expectEqual(@as(usize, 0), s32576 % parts.att_rows);
    try t.expect(s32576 <= 32576 - v16_cold_tap_tail_rows);
    try t.expect(s32576 + parts.att_rows > 32576 - v16_cold_tap_tail_rows);

    // Exact 32,768-row cold prefill: start at 30,720 (60 * 512) -> 4 launches covering exact final 2,048 rows.
    try t.expectEqual(@as(usize, 30720), coldTapStartRow(32768, v16_cold_tap_tail_rows, parts.att_rows));
}
