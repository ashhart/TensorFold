//! Startup reserves every target slot and the shared prompt slabs before selecting a frame width.
const std = @import("std");
const Config = @import("config.zig").Config;
const frame = @import("gpu_frame.zig");
const planning = @import("attention_plan.zig");
const Budget = @import("gdn_pool.zig").Budget;

/// What a working set keeps free beside the model: an eighth, 1 GiB on the smallest Macs and 8 GiB from 64 GiB.
pub fn margin(set: usize) usize {
    return std.math.clamp(set / 8, 1 << 30, 8 << 30);
}

/// The narrowest prompt frame startup steps down to before it refuses.
pub const least_rows: u32 = 128;
/// RAM a suggested wired limit leaves outside the GPU for macOS and other processes.
const floor: usize = 4 << 30;

pub fn buffers(sizes: anytype) usize {
    var bytes: usize = 0;
    for (sizes) |size| bytes += std.mem.alignForward(usize, @max(size, 16), 16384);
    return bytes;
}

pub fn frameBytes(c: Config, rows: u32) usize {
    return buffers(frame.allocationSizes(c, rows)) + (if (rows > frame.small_rows) buffers(frame.decodeSizes(c, rows)) else 0);
}

/// A prompt row's tap bytes: `planes` raw planes, plus a fusing drafter's row-major copy, fc rows and fused row.
pub fn tapRowBytes(hidden: usize, planes: usize, fused: bool) usize {
    return (planes + if (fused) planes + 2 else 0) * hidden * 2;
}
test "qwen27 memory: an eight-tap fusing drafter's prompt taps cost what its planes and fusion buffers hold" {
    try std.testing.expectEqual(@as(usize, 5 * 5120 * 2), tapRowBytes(5120, 5, false));
    try std.testing.expectEqual(@as(usize, 18 * 4096 * 2), tapRowBytes(4096, 8, true));
}

/// Decoded rows a mixed stack's lane member stages at once.
pub const decoded_rows: u32 = 128;

/// A prompt chunk's lazy staging buffers owned by quant_gpu.Kernels: mixed-stack placement and 5-bit byte group sums.
pub fn quantStageBytes(c: Config, rows: u32) usize {
    return quantStageBytesFor(c, rows, true, true, 0);
}

/// Enabled prompt representations reserve their scratch; decoded rows of `staged` columns share the stack's stage.
pub fn quantStageBytesFor(c: Config, rows: u32, stack_rows: bool, five_bytes: bool, staged: usize) usize {
    const stack_n = @max(c.intermediate, @max(c.qDim(), @max(c.gdnQkvDim(), c.zbaDim())));
    const sums_k = @max(c.hidden, @max(c.intermediate, c.qDim()));
    const stage = @max(if (stack_rows) @as(usize, rows) * stack_n * 2 else 0, decoded_rows * staged * 2);
    return (if (stage > 0) buffers([_]usize{stage}) else 0) +
        (if (five_bytes) buffers([_]usize{@as(usize, rows) * (sums_k / 64) * 4}) else 0);
}

/// Frame bytes already belong to the model; these are the runner's future bytes at its peak (`planes`: its tap planes).
pub fn runnerBytes(c: Config, context: u32, slots: u32, rows: u32, shared: bool, ring: usize, planes: usize) !usize {
    return runnerBytesTaps(c, context, slots, rows, shared, ring, tapRowBytes(c.hidden, planes, false));
}
/// runnerBytes with the drafter's own tap row bytes (tapRowBytes).
pub fn runnerBytesTaps(c: Config, context: u32, slots: u32, rows: u32, shared: bool, ring: usize, tap_row: usize) !usize {
    var attention: usize = 0;
    for (0..c.layers) |i| attention += @intFromBool(c.kind(i) == .attention);
    const linear = c.layers - attention;
    const g = try planning.Geometry.fromConfig(c, shared);
    const limits = .{ .rows = rows, .streams = slots, .keys = context, .shared_prefix = shared, .geometry = g };
    const scratch = @import("attention_memory.zig").Layout.init(limits);
    const budget = try Budget.init(try @import("gdn_contract.zig").Shape.init(c), linear, slots, rows);
    const kv = attention * @as(usize, slots) * buffers([_]usize{ @as(usize, context) * c.kvDim() * 2, @as(usize, context) * c.kvDim() * 2 });
    const bindings = attention * buffers([_]usize{ (planning.global_words + planning.max_streams * planning.stream_words) * 4, planning.max_streams * 16, rows * 16 });
    const before = if (slots > 1) buffers([_]usize{budget.state}) else 0;
    const taps = buffers([_]usize{@as(usize, rows) * tap_row});
    return kv + bindings + before + taps + buffers(scratch.sizes) + buffers(budget.allocationSizes()) + slots * (ring + (256 << 20));
}

pub const Fit = struct {
    config: Config,
    context: u32,
    slots: u32,
    shared: bool,
    ring: usize = 0,
    /// The runner's tap planes: the 27B's five, or the drafter's own count.
    planes: usize = 5,
    tap_row: usize = 0, // tapRowBytes for the drafter's taps; 0: five raw planes
    stack_rows: bool = false,
    five_bytes: bool = false,
    staged: usize = 0, // widths.Widths.staged of the checkpoint on this chip
    current_rows: u32,
    left: usize,

    pub fn cost(f: Fit, rows: u32, slots: u32) !usize {
        return (try runnerBytesTaps(f.config, f.context, slots, rows, f.shared, f.ring, if (f.tap_row > 0) f.tap_row else tapRowBytes(f.config.hidden, f.planes, false))) + f.stageBytes(rows) + (frameBytes(f.config, rows) -| frameBytes(f.config, f.current_rows));
    }

    /// The quantized products' staging buffers at `rows` prompt rows.
    pub fn stageBytes(f: Fit, rows: u32) usize {
        return quantStageBytesFor(f.config, rows, f.stack_rows, f.five_bytes, f.staged);
    }

    pub fn choose(f: Fit, requested: u32, explicit: bool) !u32 {
        if (explicit) return requested;
        var rows = if (requested <= 512 or try f.cost(requested, f.slots) <= f.left) requested else 512;
        while (rows > least_rows and try f.cost(rows, f.slots) > f.left) rows /= 2;
        return @max(rows, @min(requested, least_rows));
    }

    pub fn streams(f: Fit, rows: u32, fixed: bool) !u32 {
        var n = f.slots;
        while (n > 0) : (n -= 1) {
            if (try f.cost(rows, n) <= f.left) return n;
            if (fixed) break;
        }
        return error.TooManyStreams;
    }

    /// Advisory live-memory warning and smaller settings, priced with the startup's actual rows and drafter.
    pub fn warning(f: Fit, rows: u32, slots: u32, window: u32, available: ?usize, pressure: ?u32) !?Warning {
        const reserve = try f.cost(rows, slots);
        if ((if (available) |bytes| reserve <= bytes else true) and (pressure orelse 1) < 2) return null;
        var out: Warning = .{ .reserve = reserve, .available = available, .pressure = pressure };
        if (available) |bytes| {
            var fit = f;
            fit.slots = slots;
            fit.left = @min(f.left, bytes);
            const fitting_streams = fit.streams(rows, false) catch 0;
            if (fitting_streams < slots) out.streams = fitting_streams;
            var lo: u32 = 0;
            var hi = f.context -| window;
            while (lo < hi) {
                const mid = lo + (hi - lo) / 2 + 1;
                fit.context = mid + window;
                if (try fit.cost(rows, slots) <= fit.left) lo = mid else hi = mid - 1;
            }
            if (lo < f.context -| window) out.context = lo;
        }
        return out;
    }
};

/// A snapshot of live memory is advice only; the fixed working-set budget still determines admission.
pub const Warning = struct {
    reserve: usize,
    available: ?usize,
    pressure: ?u32,
    streams: ?u32 = null,
    context: ?u32 = null,

    pub fn format(warning: Warning, w: *std.Io.Writer) !void {
        try w.print("stream and scratch reservation is {d:.1} GiB. macOS reports ", .{gibs(warning.reserve)});
        if (warning.available) |bytes| try w.print("{d:.1} GiB available", .{gibs(bytes)}) else try w.writeAll("available memory is unknown");
        if (warning.pressure) |p| {
            try w.print(" and {s} memory pressure", .{if (p >= 4) "critical" else if (p >= 2) "warning" else "normal"});
        } else try w.writeAll(" and memory pressure unavailable");
        try w.writeAll(". ");
        if (warning.available) |bytes| {
            if (warning.reserve <= bytes) {
                try w.writeAll("The current settings fit available memory. This warning is about memory pressure.");
                return;
            }
        } else {
            try w.writeAll("Wait for memory pressure to ease before starting.");
            return;
        }
        if (warning.streams) |n| {
            if (n > 0) try w.print("An estimated --parallel {d} fits at this context. ", .{n});
        }
        if (warning.context) |n| {
            if (n > 0) try w.print("An estimated --context {d} fits at this parallelism. ", .{n});
            if (n == 0) try w.writeAll("Even the minimum context exceeds current available memory. ");
        }
        try w.writeAll("Consider a smaller --context or --parallel, or make memory available before starting.");
    }
};

/// A development cap can only reduce the device's reported working set.
pub fn workingSet(real: usize, text: ?[]const u8) !usize {
    const value = text orelse return real;
    const cap = std.fmt.parseInt(usize, value, 10) catch return error.BadWorkingSetCap;
    if (cap == 0) return error.BadWorkingSetCap;
    return @min(real, cap);
}

/// The same margin guards startup, cache growth and the first use of a later slot.
pub fn room(real: usize, used: usize, cap: ?[]const u8) !usize {
    const set = try workingSet(real, cap);
    return set -| used -| margin(set);
}

/// The iogpu.wired_limit_mb that fits `need` beside `used` and the margin while leaving the floor; null if RAM cannot.
pub fn wiredRaise(used: usize, need: usize, ram: usize) ?usize {
    const total = used +| need +| margin(ram -| floor);
    const mb = std.math.divCeil(usize, total, 1 << 20) catch unreachable;
    return if (mb *| (1 << 20) <= ram -| floor) mb else null;
}

/// The tail of a startup refusal: the one change that fits a stream beside the weights and the margin.
pub const Advice = union(enum) {
    lower,
    raise: struct { set: usize, mb: usize },
    no_raise: ?usize,

    pub fn format(a: Advice, w: *std.Io.Writer) !void {
        switch (a) {
            .lower => try w.writeAll(": lower --parallel or --context"),
            .raise => |r| try w.print(": Metal lets this Mac use {d:.1} GiB; sudo sysctl iogpu.wired_limit_mb={d} raises that limit enough for one stream at this context until reboot (or lower --context)", .{ gibs(r.set), r.mb }),
            .no_raise => |ram| if (ram) |bytes| try w.print(": no wired-limit raise fits one stream and leaves {d} GiB of this Mac's {d:.1} GiB of RAM to the system: lower --context", .{ floor >> 30, gibs(bytes) }) else try w.writeAll(": no wired-limit raise is known to fit one stream: lower --context"),
        }
    }
};

/// What a refusal should advise for one stream, from the set and margin the startup room counted.
pub fn advice(real: usize, used: usize, cap: ?[]const u8, one: usize, ram: ?usize) Advice {
    const set = workingSet(real, cap) catch return .lower;
    if (set != real or one <= set -| used -| margin(set)) return .lower;
    if (ram) |r| if (wiredRaise(used, one, r)) |mb| return .{ .raise = .{ .set = set, .mb = mb } };
    return .{ .no_raise = ram };
}

fn gibs(bytes: usize) f64 {
    return @as(f64, @floatFromInt(bytes)) / @as(f64, @floatFromInt(1 << 30));
}
