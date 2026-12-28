//! Read-only Metal admission, using the loader's placement counters and whole-path plan.
const std = @import("std");
const cfg = @import("config.zig");
const admission = @import("native_admission.zig");
const tfp6 = @import("metal_tfq6.zig");
const Storage = struct {
    pub const Buffer = void;
    pub const supports_utq = @hasDecl(@import("core"), "utq_metal");
    pub fn upload(_: *Storage, _: []const u8) !Buffer {
        return error.PlanWouldUpload;
    }
    pub fn release(_: *Storage, _: Buffer) void {
        unreachable;
    }
    pub fn allocationBytes(n: usize) !u64 {
        return n;
    }
};
pub const Inventory = struct {
    weights: u64,
    embedding: @import("input_embedding.zig").Bytes = .{},
    tfp6: bool = false,
    exl3: bool = false,
    fitq2: bool = false,
    fitq2_max_k: usize = 0,
    fitq2_unfused: bool = false,
    utq: bool = false,
    pub fn at(i: Inventory, c: *const cfg.Config, rows: usize) !u64 {
        const extra: u64 = if (i.tfp6)
            tfp6.scratchBytes(rows)
        else if (i.utq)
            try @import("utq_serve.zig").scratchBytes(c, rows)
        else if (i.exl3)
            try @import("metal_exl3_nax.zig").scratchBytes(c, rows)
        else if (i.fitq2) blk: {
            const use_rows = @max(rows, 1);
            var sc = @max(@as(usize, 256), std.mem.alignForward(usize, try std.math.mul(usize, try std.math.mul(usize, use_rows, @max(i.fitq2_max_k, 16)), 4), 256));
            if (c.experts > 0) {
                const slots = try std.math.mul(usize, use_rows, c.top_k);
                const acts = std.mem.alignForward(usize, try std.math.mul(usize, try std.math.mul(usize, slots, c.intermediate), 2), 256);
                const dn = std.mem.alignForward(usize, try std.math.mul(usize, try std.math.mul(usize, slots, c.hidden), 2), 256);
                sc = try std.math.add(usize, sc, try std.math.add(usize, acts, dn));
                if (i.fitq2_unfused) sc = try std.math.add(usize, sc, try std.math.mul(usize, acts, 2));
            }
            break :blk sc;
        } else 0;
        return std.math.add(u64, i.weights, extra);
    }
};
pub const Options = struct {
    context: ?i64 = null,
    lanes: u32 = 8,
    lanes_fixed: bool = false,
    prompt_cache_gib: ?f64 = null,
    metal4: bool = false,
    /// TF_QWEN4_TFP6_PREFILL_ROWS: 0, or any value without Metal 4, keeps TFP6 prompt passes at 16 rows.
    tfp6_prefill_rows: usize = 0,
};
pub const Fit = struct { plan: admission.Plan, context: usize, streams: usize, cache: u64, draw: u64 };

/// No weight uploads or kernels: mapped checkpoint data is released before returning.
pub fn inventory(a: std.mem.Allocator, io: std.Io, dir: []const u8, c: *const cfg.Config, p: *cfg.Problem) !Inventory {
    _ = try admission.check(c, .metal, p);
    const uses_fitq2 = try @import("core").checkpoint.fitq_model.format.v2.isDir(io, dir);
    const uses_tfp6 = !uses_fitq2 and c.experts > 0 and tfp6.hasFirst(a, io, dir);
    const uses_utq = !uses_fitq2 and !uses_tfp6 and c.experts > 0 and c.quant.mode == .utq;
    const uses_exl3 = !uses_fitq2 and !uses_tfp6 and !uses_utq and c.experts > 0 and c.quant.mode == .exl3;
    var reader = if (uses_fitq2)
        try @import("metal_fitq2.zig").openReader(a, io, dir, c, p)
    else
        try @import("reader.zig").Reader.openLayout(a, io, dir, c, if (uses_tfp6) .tfp6 else .safetensors, p);
    defer reader.close();
    const uses_bf16_moe = !uses_fitq2 and !uses_tfp6 and !uses_utq and !uses_exl3 and @import("metal_bf16_moe.zig").matches(&reader, c);
    var fitq2_max_k: usize = 0;
    var fitq2_unfused = false;
    const experts = if (uses_fitq2) blk: {
        const sz = try @import("metal_fitq2.zig").measureSizing(a, &reader, c, 1);
        fitq2_max_k = sz.max_k;
        fitq2_unfused = sz.any_unfused;
        break :blk sz.total - sz.scratch_bytes;
    } else if (uses_tfp6)
        try @import("metal_tfq6_layout.zig").bytes(a, io, dir, c, p)
    else if (uses_utq)
        try @import("utq_serve.zig").gpuBytes(a, io, dir, c, 0, p)
    else if (uses_exl3)
        try @import("metal_exl3_nax.zig").bytes(&reader, c, 0, p) - try @import("metal_exl3_nax.zig").scratchBytes(c, 0)
    else if (uses_bf16_moe)
        try @import("metal_bf16_moe.zig").bytes(&reader, c, p)
    else
        try @import("moe_quant.zig").bytes(a, io, dir, c, p);
    const weights = try @import("device_weights.zig").Placed(Storage).measure(a, &reader, c, p);
    const embedding = try @import("input_embedding.zig").measure(Storage, &reader, c, .auto, p);
    return .{ .weights = try std.math.add(u64, weights, experts), .tfp6 = uses_tfp6, .exl3 = uses_exl3, .fitq2 = uses_fitq2, .fitq2_max_k = fitq2_max_k, .fitq2_unfused = fitq2_unfused, .utq = uses_utq, .embedding = embedding };
}

pub fn room(working_set: u64, allocated: u64, reserve: u64) !u64 {
    if (working_set == 0) return error.Qwen4MemoryBudget;
    return working_set -| allocated -| reserve;
}
pub fn cacheBytes(room_bytes: u64, asked: ?f64) !u64 {
    if (asked) |g| {
        if (!std.math.isFinite(g) or g < 0 or g >= 0x1p34) return error.BadCacheBudget;
        return @intFromFloat(g * 0x1p30);
    }
    return @min(@as(u64, 8) << 30, room_bytes / 10);
}
pub fn fit(c: *const cfg.Config, i: Inventory, o: Options, available: u64, p: *cfg.Problem) !Fit {
    if (admission.requiresMetal4Exl3(c) and (!o.metal4 or !i.exl3 or i.tfp6)) return p.reject(admission.metal4_moe_refusal);
    const capacity = try @import("serve_context.zig").choose(o.context, c.context, c.context, p);
    if (o.lanes == 0 or o.lanes > 128) return p.reject("--parallel");
    const cache = try cacheBytes(available, o.prompt_cache_gib);
    if (cache > available) return error.Qwen4PathDoesNotFit;
    var streams: usize = o.lanes;
    while (streams > 0) : (streams -= 1) {
        const rows = @min(@as(usize, 128), streams * 16);
        const draw = try @import("metal_draw.zig").requestedBytes(c.vocab, rows, streams);
        if (draw > available - cache) {
            if (o.lanes_fixed) return error.Qwen4PathDoesNotFit;
            continue;
        }
        const all_pw = [_]usize{ 8192, 4096, 2048, 1024, 512, 256, 16 };
        const tfp6_override = o.metal4 and i.tfp6 and o.tfp6_prefill_rows > 0;
        // UTQ kernels give one row the same bits at every width, so wide passes need no Metal 4 kernel set.
        const wide_prefill = i.utq or (o.metal4 and (i.exl3 or (i.tfp6 and !tfp6_override)));
        const cap_floor: usize = if (capacity > 262144) 2 else 0;
        const room_floor: usize = if (available >= @as(u64, 64) << 30) 0 else if (available >= @as(u64, 32) << 30) 1 else if (available >= @as(u64, 16) << 30) 2 else 6;
        const pw_start: usize = if (!wide_prefill) 6 else @max(cap_floor, room_floor);
        const tfp6_pw = [_]usize{ o.tfp6_prefill_rows, 16 };
        // pre-M5 Metal keeps every prompt pass at the 16-row state window (975-M1)
        const tfp6_wide = tfp6_override;
        for (if (tfp6_wide) tfp6_pw[0..] else all_pw[pw_start..]) |pw| {
            const o_pw: admission.Options = .{ .capacity = capacity, .window = 16, .prefill_window = pw, .streams = streams, .budget = available - cache - draw, .embedding = i.embedding };
            const plan = admission.Plan.make(c, .metal, try i.at(c, try admission.maxBatchRows(o_pw)), o_pw, p) catch |err| {
                if (err == error.Qwen4PathDoesNotFit) continue;
                return err;
            };
            return .{ .plan = plan, .context = capacity, .streams = streams, .cache = cache, .draw = draw };
        }
        if (o.lanes_fixed) return error.Qwen4PathDoesNotFit;
    }
    return error.Qwen4PathDoesNotFit;
}

/// The maximum byte budget or token window that the unchanged admission accepts, changing one flag at a time.
pub fn hint(buf: []u8, c: *const cfg.Config, i: Inventory, o: Options, available: u64) ![]const u8 {
    var p: cfg.Problem = .{};
    if (fit(c, i, o, available, &p)) |_| return "" else |err| if (err != error.Qwen4PathDoesNotFit) return "";
    const capacity = try @import("serve_context.zig").choose(o.context, c.context, c.context, &p);
    var off = o;
    off.prompt_cache_gib = 0;
    if (!o.lanes_fixed) off.lanes = 1;
    var used: usize = 0;
    if (fit(c, i, off, available, &p)) |f| {
        const maximum = available - f.plan.device - f.draw;
        const text = try std.fmt.bufPrint(buf, "; use --prompt-cache-gib {d:.30} or less at --context {d}", .{ @as(f64, @floatFromInt(maximum)) / 0x1p30, capacity });
        used = text.len;
    } else |err| if (err != error.Qwen4PathDoesNotFit) return "";
    var low: usize = 0;
    var high: usize = @min(capacity, c.context);
    while (low < high) {
        const mid = low + (high - low + 1) / 2;
        var smaller = o;
        smaller.context = @intCast(mid);
        if (fit(c, i, smaller, available, &p)) |_| {
            low = mid;
        } else |err| {
            if (err != error.Qwen4PathDoesNotFit) return "";
            high = mid - 1;
        }
    }
    if (low > 0 and low < capacity) {
        const text = try std.fmt.bufPrint(buf[used..], "; use --context {d} or less with the current prompt cache", .{low});
        used += text.len;
    }
    return buf[0..used];
}

/// Diagnostics are best effort: an unreadable inventory never replaces the original admission error.
pub fn fitHint(a: std.mem.Allocator, io: std.Io, o: anytype, c: *const cfg.Config, available: u64, problem: *cfg.Problem) void {
    var ignored: cfg.Problem = .{};
    const i = inventory(a, io, o.dir, c, &ignored) catch return;
    const tfp6_rows: usize = if (i.tfp6) @import("tfp6_prefill_rows.zig").read() catch 0 else 0;
    const text = hint(&problem.fit_hint, c, i, .{ .context = o.context, .lanes = o.lanes, .lanes_fixed = o.lanes_fixed, .prompt_cache_gib = o.prompt_cache_gib, .metal4 = admission.requiresMetal4Exl3(c), .tfp6_prefill_rows = tfp6_rows }, available) catch return;
    problem.fit_hint_len = text.len;
}
