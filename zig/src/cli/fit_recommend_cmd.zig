//! Live CLI helpers wiring `fit_recommend.zig` and `auto_serve_defaults.zig` into `tensorfold fit`.
const std = @import("std");
const Allocator = std.mem.Allocator;
const auto_serve_defaults = @import("auto_serve_defaults");
const fit_recommend = @import("fit_recommend.zig");
const sys = @import("sys");
const Machine = sys.machine.Machine;

pub const usage =
    \\usage: tensorfold fit --recommend [--intent coding|chat|reasoning|vision|fast] [--all] [--json]
    \\       tensorfold fit --defaults [MODEL] [--intent coding|chat|reasoning|vision|fast] [--context N] [--parallel N] [--json]
    \\
;

pub const Submode = enum { recommend, defaults };

pub const Options = struct {
    mode: Submode,
    model: ?[]const u8 = null,
    intent: fit_recommend.Intent = .coding,
    include_unfit: bool = false,
    explicit_context: ?u32 = null,
    explicit_parallel: ?u32 = null,
    json: bool = false,
    help: bool = false,
};

/// Returns true when `args` asks for `fit --recommend` or `fit --defaults`.
pub fn wants(args: []const []const u8) bool {
    if (args.len == 0) return false;
    return std.mem.eql(u8, args[0], "--recommend") or std.mem.eql(u8, args[0], "--defaults");
}

/// Parses flags for `fit --recommend` and `fit --defaults`; returns null on malformed flags.
pub fn parseArgs(args: []const []const u8) ?Options {
    if (args.len == 0) return null;
    const mode: Submode = if (std.mem.eql(u8, args[0], "--recommend"))
        .recommend
    else if (std.mem.eql(u8, args[0], "--defaults"))
        .defaults
    else
        return null;

    var out: Options = .{ .mode = mode };
    var i: usize = 1;
    while (i < args.len) : (i += 1) {
        const arg = args[i];
        if (std.mem.eql(u8, arg, "--help") or std.mem.eql(u8, arg, "-h")) {
            out.help = true;
        } else if (std.mem.eql(u8, arg, "--json")) {
            out.json = true;
        } else if (std.mem.eql(u8, arg, "--all")) {
            if (mode != .recommend) return null;
            out.include_unfit = true;
        } else if (std.mem.eql(u8, arg, "--intent")) {
            i += 1;
            if (i >= args.len) return null;
            out.intent = fit_recommend.parseIntent(args[i]) orelse return null;
        } else if (std.mem.eql(u8, arg, "--context")) {
            if (mode != .defaults) return null;
            i += 1;
            if (i >= args.len) return null;
            const c = std.fmt.parseInt(u32, args[i], 10) catch return null;
            if (c == 0) return null;
            out.explicit_context = c;
        } else if (std.mem.eql(u8, arg, "--parallel")) {
            if (mode != .defaults) return null;
            i += 1;
            if (i >= args.len) return null;
            const p = std.fmt.parseInt(u32, args[i], 10) catch return null;
            if (p == 0 or p > 256) return null;
            out.explicit_parallel = p;
        } else if (mode == .defaults and !std.mem.startsWith(u8, arg, "--") and out.model == null) {
            out.model = arg;
        } else {
            return null;
        }
    }
    return out;
}

/// Converts a probed `sys.machine.Machine` into a `fit_recommend.HardwareProfile`.
pub fn hardwareProfileFromMachine(mc: *const Machine) fit_recommend.HardwareProfile {
    const backend: fit_recommend.Backend = switch (mc.backend) {
        .metal => .metal,
        .cuda => .cuda,
        .none => .cpu,
    };
    const is_unified = mc.backend == .metal or mc.unified;
    const dev_count: u32 = @max(@as(u32, 1), mc.gpus);
    const total_mem = if (!is_unified and mc.backend != .none and mc.gpu_limit > 0)
        mc.gpu_limit *| dev_count
    else if (mc.memory > 0)
        mc.memory
    else
        16 * fit_recommend.GiB;
    const avail_mem = if (!is_unified and mc.backend != .none and mc.gpu_limit > 0)
        mc.gpu_limit *| dev_count
    else if (mc.gpu_limit > 0)
        mc.gpu_limit
    else
        total_mem;
    const bw_gbps: u32 = @intCast(@min(mc.bandwidth / 1_000_000_000, std.math.maxInt(u32)));
    const chip_name = mc.chip();
    const supports_m4 = mc.backend == .metal and std.mem.indexOf(u8, chip_name, "M5") != null;
    return .{
        .name = if (chip_name.len > 0) chip_name else "this machine",
        .backend = backend,
        .total_mem_bytes = total_mem,
        .avail_mem_bytes = avail_mem,
        .bandwidth_gbps = bw_gbps,
        .is_unified_memory = is_unified,
        .supports_metal4 = supports_m4,
        .device_count = dev_count,
    };
}

/// Result of backend/topology-admitted defaults planning for a catalog candidate.
pub const DefaultsOutcome = union(enum) {
    admitted: auto_serve_defaults.Plan,
    refused: fit_recommend.AdmissionDenial,
};

/// Computes admitted, effective-workspace `auto_serve_defaults.Plan` for a candidate on `hw`.
pub fn serveDefaultsForCandidate(
    hw: fit_recommend.HardwareProfile,
    c: fit_recommend.Candidate,
    overrides: auto_serve_defaults.UserOverrides,
) DefaultsOutcome {
    if (fit_recommend.admissionError(hw, c)) |denial| return .{ .refused = denial };

    const raw_default = if (c.default_context > 0) c.default_context else 32768;
    const model_trained = if (c.max_context > 0) c.max_context else raw_default;
    const trained = if (hw.backend == .vulkan) @min(model_trained, fit_recommend.vulkan_max_context) else model_trained;
    const target_ctx = @min(overrides.explicit_context orelse raw_default, trained);
    const ec = fit_recommend.effectiveCandidate(hw, c, target_ctx);

    const backend: auto_serve_defaults.Backend = switch (hw.backend) {
        .metal => .metal,
        .cuda => .cuda,
        .hip => .hip,
        .vulkan => .vulkan,
        .cpu => .cpu,
    };
    const hip_fn_cap: u32 = if (hw.backend == .hip and ec.rank_policy == .flashnext_mlx_4bit) 64 else 0;
    const asd_hw: auto_serve_defaults.HardwareProfile = .{
        .backend = backend,
        .total_mem_bytes = hw.total_mem_bytes,
        .avail_mem_bytes = hw.avail_mem_bytes,
        .bandwidth_gbps = hw.bandwidth_gbps,
        .is_unified_memory = hw.is_unified_memory,
        .supports_metal4 = hw.supports_metal4,
        .sm_version = hw.sm_version,
        .spill_fs_is_tmpfs = hw.spill_fs_is_tmpfs,
        .spill_disk_is_slow = hw.spill_disk_is_slow,
        .spill_dir_configured = hw.spill_dir_configured,
        .device_count = hw.device_count,
        .max_hardware_lanes = hip_fn_cap,
    };
    const model: auto_serve_defaults.ModelProfile = .{
        .weights_bytes = ec.weights_bytes,
        .kv_bytes_per_token = ec.kv_bytes_per_token,
        .stream_fixed_bytes = ec.stream_fixed_bytes,
        .multi_stream_extra_bytes = ec.multi_stream_extra_bytes,
        .scratch_fixed_bytes = ec.scratch_fixed_bytes,
        .scratch_per_row_bytes = ec.scratch_per_row_bytes,
        .supports_mtp = ec.supports_mtp,
        .supports_dflash2 = ec.supports_dflash2,
        .drafter_bytes = ec.drafter_bytes,
        .default_context = @min(raw_default, trained),
        .max_context = trained,
        .min_context = @min(trained, @max(@as(u32, 256), ec.min_context)),
    };
    return .{ .admitted = auto_serve_defaults.plan(asd_hw, model, overrides) };
}

fn findCandidate(query: []const u8) ?fit_recommend.Candidate {
    for (fit_recommend.default_catalog) |c| {
        if (std.ascii.eqlIgnoreCase(c.id, query) or std.ascii.eqlIgnoreCase(c.repo, query) or std.ascii.eqlIgnoreCase(c.title, query)) {
            return c;
        }
    }
    return null;
}

/// Runs `fit --recommend` or `fit --defaults` against an explicit `HardwareProfile`.
pub fn runWithHardware(
    a: Allocator,
    out: *std.Io.Writer,
    err_w: *std.Io.Writer,
    args: []const []const u8,
    hw: fit_recommend.HardwareProfile,
) !u8 {
    const opts = parseArgs(args) orelse {
        try err_w.writeAll(usage);
        return 2;
    };
    if (opts.help) {
        try out.writeAll(usage);
        return 0;
    }
    const recs = try fit_recommend.recommendDefault(a, hw, opts.intent);
    defer a.free(recs);

    if (opts.mode == .recommend) {
        if (opts.json) {
            try fit_recommend.writeJson(a, recs, hw, opts.intent, out);
            try out.writeByte('\n');
        } else {
            try fit_recommend.writeTable(recs, hw, opts.intent, opts.include_unfit, out);
        }
        return if (fit_recommend.bestFit(recs) != null) 0 else 1;
    }

    const chosen: fit_recommend.Candidate = if (opts.model) |q|
        findCandidate(q) orelse {
            try err_w.print("tensorfold fit --defaults: unknown catalog model '{s}'; run 'tensorfold fit --recommend' to list checkpoints\n", .{q});
            return 2;
        }
    else if (fit_recommend.bestFit(recs)) |best|
        best.candidate
    else if (recs.len > 0)
        recs[0].candidate
    else
        return 1;

    switch (serveDefaultsForCandidate(hw, chosen, .{
        .explicit_context = opts.explicit_context,
        .explicit_parallel = opts.explicit_parallel,
    })) {
        .refused => |denial| {
            if (opts.json) {
                const payload = .{
                    .schema = @as(u32, 1),
                    .fits = false,
                    .admitted = false,
                    .fit_tier = @tagName(denial.fit),
                    .reason = denial.reason,
                    .model_id = chosen.id,
                    .title = chosen.title,
                    .repo = chosen.repo,
                    .backend = @tagName(hw.backend),
                    .exactness = "bit_exact",
                    .kv_precision = "bf16",
                };
                try std.json.Stringify.value(payload, .{}, out);
                try out.writeByte('\n');
            } else {
                try out.print("Model: {s} ({s})\nRefused [{s}]: {s}\n", .{ chosen.title, chosen.repo, @tagName(denial.fit), denial.reason });
            }
            return 1;
        },
        .admitted => |plan| {
            if (opts.json) {
                try auto_serve_defaults.writeJson(plan, out);
                try out.writeByte('\n');
            } else {
                try out.print("Model: {s} ({s})\n", .{ chosen.title, chosen.repo });
                try auto_serve_defaults.formatExplain(plan, out);
            }
            return if (plan.fits) 0 else 1;
        },
    }
}

/// Runs `fit --recommend` or `fit --defaults` against an explicit `Machine` profile.
pub fn runWithMachine(
    a: Allocator,
    out: *std.Io.Writer,
    err_w: *std.Io.Writer,
    args: []const []const u8,
    mc: *const Machine,
) !u8 {
    return runWithHardware(a, out, err_w, args, hardwareProfileFromMachine(mc));
}

/// Production entry point invoked by `fit_source.main` for `--recommend` and `--defaults`.
pub fn run(
    a: Allocator,
    io: std.Io,
    out: *std.Io.Writer,
    err_w: *std.Io.Writer,
    args: []const []const u8,
) !u8 {
    const mc = sys.machine.detect(a, io);
    return runWithMachine(a, out, err_w, args, &mc);
}
