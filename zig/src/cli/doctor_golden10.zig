//! `tensorfold doctor --golden10`: the Golden-10 flagship pairs on this machine, judged by the audited fit engine.
const std = @import("std");
const fit = @import("fit_recommend.zig");

/// A pair's verdict from the audited engine, or why it has none: no size is invented and no memory is guessed.
pub const Status = enum { fits, tight, oom_risk, needs_cluster, unsupported_hardware, other_backend, not_audited, not_measured };

/// The kind of machine the fit engine sees.
pub const DeviceClass = enum { apple_silicon, cuda_unified, cuda_discrete, cpu };

/// A model on a backend, priced by an audited catalog entry; null when its sizes are not audited yet.
pub const Pair = struct {
    id: []const u8,
    model: []const u8,
    format: ?[]const u8,
    backend: fit.Backend,
    catalog_id: ?[]const u8,
};

/// Flash Next on each backend its audited entries admit, then the flagships whose sizes are not audited yet.
pub const table = [_]Pair{
    .{ .id = "flash-next-4bit/metal", .model = "Qwen3.8 Flash Next", .format = "MLX 4-bit + MTP", .backend = .metal, .catalog_id = "qwen3.8-flash-next-4bit" },
    .{ .id = "flash-next-4bit/cuda", .model = "Qwen3.8 Flash Next", .format = "MLX 4-bit + MTP", .backend = .cuda, .catalog_id = "qwen3.8-flash-next-4bit" },
    .{ .id = "flash-next-4bit/hip", .model = "Qwen3.8 Flash Next", .format = "MLX 4-bit + MTP", .backend = .hip, .catalog_id = "qwen3.8-flash-next-4bit" },
    .{ .id = "flash-next-6bit/metal", .model = "Qwen3.8 Flash Next", .format = "MLX 6-bit + MTP", .backend = .metal, .catalog_id = "qwen3.8-flash-next-6bit" },
    .{ .id = "qwen4/metal", .model = "Qwen4", .format = null, .backend = .metal, .catalog_id = null },
    .{ .id = "qwen4/cuda", .model = "Qwen4", .format = null, .backend = .cuda, .catalog_id = null },
    .{ .id = "deepseek-v4.1/metal", .model = "DeepSeek V4.1", .format = null, .backend = .metal, .catalog_id = null },
    .{ .id = "deepseek-v4.1/cuda", .model = "DeepSeek V4.1", .format = null, .backend = .cuda, .catalog_id = null },
    .{ .id = "muse-glimmer/metal", .model = "Muse Glimmer", .format = null, .backend = .metal, .catalog_id = null },
    .{ .id = "muse-glimmer/cuda", .model = "Muse Glimmer", .format = null, .backend = .cuda, .catalog_id = null },
};

comptime {
    std.debug.assert(table.len == 10);
}

/// This machine as the engine reads it; `memory_known` false means memory was not read, so nothing is judged.
pub const Host = struct {
    hw: fit.HardwareProfile,
    class: DeviceClass,
    memory_known: bool,
    disk_free_bytes: ?u64 = null,
};

pub fn classOf(hw: fit.HardwareProfile) DeviceClass {
    return switch (hw.backend) {
        .metal => .apple_silicon,
        .cuda => if (hw.is_unified_memory) .cuda_unified else .cuda_discrete,
        else => .cpu,
    };
}

/// Whether the memory the engine prices against was read: a discrete GPU's limit, else the machine's memory.
pub fn memoryKnown(discrete_gpu: bool, memory: u64, gpu_limit: u64) bool {
    return if (discrete_gpu) gpu_limit > 0 else memory > 0;
}

/// One judged pair; the sizes are the engine's for its audited entry, null where it gave none.
pub const Row = struct {
    id: []const u8,
    model: []const u8,
    format: ?[]const u8,
    backend: []const u8,
    tier: []const u8,
    on_this_machine: bool,
    status: Status,
    fit_tier: ?fit.FitTier = null,
    weights_bytes: ?u64 = null,
    usable_mem_bytes: ?u64 = null,
    footprint_bytes: ?u64 = null,
    headroom_bytes: ?u64 = null,
    context: ?u32 = null,
    parallel: ?u32 = null,
    reason: []const u8,
};

pub const golden_tier = "golden10";
pub const experimental_tier = "experimental";

pub fn findCandidate(id: []const u8) ?fit.Candidate {
    for (fit.default_catalog) |c| if (std.mem.eql(u8, c.id, id)) return c;
    return null;
}

/// The engine's verdict for `p` on `host`; a pair without audited sizes, or a machine of unread memory, gets none.
pub fn judge(host: Host, p: Pair, tier: []const u8) Row {
    var row: Row = .{
        .id = p.id,
        .model = p.model,
        .format = p.format,
        .backend = @tagName(p.backend),
        .tier = tier,
        .on_this_machine = p.backend == host.hw.backend,
        .status = .not_audited,
        .reason = "no audited sizes yet: `tensorfold fit DIR` prices a local checkpoint by its loader's own plan",
    };
    const id = p.catalog_id orelse return row;
    const c = findCandidate(id) orelse {
        row.reason = "its audited catalog entry is missing; nothing is judged without it";
        return row;
    };
    row.weights_bytes = c.weights_bytes;
    if (!row.on_this_machine) {
        row.status = .other_backend;
        row.reason = "this machine has no such backend";
        return row;
    }
    if (!host.memory_known) {
        row.status = .not_measured;
        row.reason = "this machine's memory was not read; none is assumed";
        return row;
    }
    const rec = fit.evaluate(host.hw, .coding, c);
    row.fit_tier = rec.fit;
    row.usable_mem_bytes = rec.usable_mem_bytes;
    row.reason = rec.reason;
    row.status = switch (rec.fit) {
        .optimal, .comfortable => .fits,
        .tight => .tight,
        .too_large => .oom_risk,
        .cluster_required => .needs_cluster,
        .unsupported_backend => .other_backend,
        .unsupported_hardware, .lossy_rejected => .unsupported_hardware,
    };
    if (rec.fits) {
        row.footprint_bytes = rec.estimated_footprint_bytes;
        row.headroom_bytes = rec.headroom_bytes;
        row.context = rec.recommended_context;
        row.parallel = rec.recommended_parallel;
    }
    return row;
}

pub fn judgeTable(host: Host) [table.len]Row {
    var rows: [table.len]Row = undefined;
    for (&rows, table) |*r, p| r.* = judge(host, p, golden_tier);
    return rows;
}

fn inTable(id: []const u8) bool {
    for (table) |p| if (p.catalog_id) |c| if (std.mem.eql(u8, c, id)) return true;
    return false;
}

/// Every other audited entry this machine's backend admits, judged the same way and marked experimental.
pub fn judgeExperimental(a: std.mem.Allocator, host: Host) ![]Row {
    var out: std.ArrayList(Row) = .empty;
    errdefer out.deinit(a);
    for (fit.default_catalog) |c| {
        if (inTable(c.id) or !c.backends.supports(host.hw.backend)) continue;
        const p: Pair = .{ .id = c.id, .model = c.title, .format = c.format, .backend = host.hw.backend, .catalog_id = c.id };
        try out.append(a, judge(host, p, experimental_tier));
    }
    return out.toOwnedSlice(a);
}

/// How many rows got each status.
pub const Summary = struct {
    fits: u32 = 0,
    tight: u32 = 0,
    oom_risk: u32 = 0,
    needs_cluster: u32 = 0,
    unsupported_hardware: u32 = 0,
    other_backend: u32 = 0,
    not_audited: u32 = 0,
    not_measured: u32 = 0,
};

pub fn summarize(rows: []const Row) Summary {
    var s: Summary = .{};
    for (rows) |r| switch (r.status) {
        inline else => |tag| @field(s, @tagName(tag)) += 1,
    };
    return s;
}

fn gib(bytes: u64) f64 {
    return @as(f64, @floatFromInt(bytes)) / (1024.0 * 1024.0 * 1024.0);
}

fn writeRow(out: *std.Io.Writer, r: Row) !void {
    try out.print("  {s:<21} {s}", .{ @tagName(r.status), r.model });
    if (r.format) |f| try out.print(" ({s})", .{f});
    try out.print(" on {s}\n", .{r.backend});
    if (r.headroom_bytes) |h| {
        try out.print("                        {d:.1} GiB used, {d:.1} GiB headroom", .{ gib(r.footprint_bytes.?), gib(h) });
        return out.print(" at {d} tokens x {d} streams, bit-exact BF16 KV\n", .{ r.context.?, r.parallel.? });
    }
    try out.print("                        {s}\n", .{r.reason});
}

/// The terminal view: the machine, the Golden-10 rows, then the experimental ones that fit or nearly fit.
pub fn writeHuman(out: *std.Io.Writer, host: Host, chip: []const u8, golden: []const Row, others: []const Row) !void {
    try out.print("TensorFold Golden-10 fit\n------------------------\nMachine: {s}, {s}", .{ if (chip.len > 0) chip else "unnamed", @tagName(host.class) });
    if (host.memory_known) try out.print(", {d:.1} GiB memory\n", .{gib(host.hw.total_mem_bytes)}) else try out.writeAll(", memory not read\n");
    if (host.disk_free_bytes) |d| try out.print("Model cache volume: {d:.1} GiB free\n", .{gib(d)});
    for (golden) |r| try writeRow(out, r);
    var shown = false;
    for (others) |r| if (r.status == .fits or r.status == .tight) {
        if (!shown) try out.writeAll("Experimental (outside the Golden-10):\n");
        shown = true;
        try writeRow(out, r);
    };
    const s = summarize(golden);
    try out.print("\nGolden-10: {d} fit, {d} tight, {d} OOM risk, {d} not audited, {d} on other backends\n", .{ s.fits, s.tight, s.oom_risk, s.not_audited, s.other_backend });
}
