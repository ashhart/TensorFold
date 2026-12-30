//! Zero-flag serve: an omitted --context takes the measured fit plan; unpriced setups keep the engine's sizing.
const std = @import("std");
const json = @import("json");
const api = @import("engine_api");
const core = @import("core");
const cli = @import("cli.zig");
const auto_fit = @import("auto_fit_cli.zig");
const fit = @import("checkpoint_cli").fit;

/// The plan a fitting receipt froze into the startup arguments: its tuple and the device bytes it prices.
pub const Plan = struct { context: u32, streams: u32, device_total: u64, usable: u64, cache: u64 };

/// Where the context a serve starts with comes from.
pub const Sizing = union(enum) {
    /// --context or --auto-fit was named: those flags rule and nothing here measured.
    named: []const u8,
    /// The measured plan sized context, streams and prompt cache together.
    planned: Plan,
    /// The engine sizes itself as before: why fit could not price this setup.
    engine: []const u8,
    /// Priced and short of device memory: the refusal, so no load runs into an out-of-memory error.
    refused: []const u8,
};

/// The startup sizing with the build's fit source: fit's family adapters and its non-loading measurement.
pub fn resolve(a: std.mem.Allocator, io: std.Io, dir: []const u8, args: *cli.Args, ring: bool) !Sizing {
    if (named(args.*)) |flag| return .{ .named = flag };
    if (ring) return .{ .engine = "TF_STAGE_RANK splits the layers across a ring" };
    if (skipped(args.*)) |why| return .{ .engine = why };
    return resolveWithSource(a, io, dir, args, try @import("checkpoint_cli").fit_source.source(a, io, dir));
}

/// The flag that keeps sizing in the operator's hands, else null.
pub fn named(args: cli.Args) ?[]const u8 {
    if (args.auto_fit) return "--auto-fit";
    if (args.context != null) return "--context";
    return null;
}

/// Why an omitted context stays the engine's: a setting the fit executor has no complete cost for.
pub fn skipped(args: cli.Args) ?[]const u8 {
    if (args.switching()) return "--allow-switch opens other checkpoints later";
    var asked = args;
    asked.auto_fit = true;
    return unprefixed(auto_fit.unsupported(asked) orelse return null);
}

/// The receipt for these arguments; only a fitting one changes them, and then all three planned settings at once.
pub fn resolveWithSource(a: std.mem.Allocator, io: std.Io, dir: []const u8, args: *cli.Args, source: fit.Source) !Sizing {
    if (named(args.*)) |flag| return .{ .named = flag };
    if (skipped(args.*)) |why| return .{ .engine = why };
    var problem: core.fit_checkpoint.Problem = .{ .reason = .invalid_checkpoint, .detail = "" };
    const read = core.fit_checkpoint.read(a, io, dir, &problem) catch |e| switch (e) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return .{ .engine = try std.fmt.allocPrint(a, "the checkpoint metadata read failed ({s})", .{@errorName(e)}) },
    };
    const meta = read orelse return .{ .engine = problem.detail };
    const family = source.family(source.ctx, a, meta) catch |e| switch (e) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return .{ .engine = try std.fmt.allocPrint(a, "the fit family check failed ({s})", .{@errorName(e)}) },
    } orelse return .{ .engine = try std.fmt.allocPrint(a, "no fit family serves model_type {s}", .{meta.model_type}) };
    if (family.costs == null) return .{ .engine = family.missing };
    const held = try a.create(Priced);
    held.* = .{ .inner = source, .family = family };
    const priced: fit.Source = .{ .ctx = held, .family = Priced.get, .measure = Priced.measure };
    const r = fit.receipt(a, io, dir, fit.serveFlags(args.*), priced) catch |e| switch (e) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return .{ .engine = try std.fmt.allocPrint(a, "the fit measurement failed ({s})", .{@errorName(e)}) },
    };
    if (!std.mem.eql(u8, args.backend, "auto") and !std.mem.eql(u8, args.backend, r.identity.backend))
        return .{ .engine = "the selected backend is not the measured one" };
    var prose: std.Io.Writer.Allocating = .init(a);
    r.writeProse(&prose.writer) catch return error.OutOfMemory;
    const text = std.mem.trimEnd(u8, prose.written(), "\n");
    switch (core.fit_receipt.exitCode(r.reason)) {
        0 => {},
        1 => return .{ .refused = try std.fmt.allocPrint(a, "{s} Name --context N to size it yourself.", .{text}) },
        else => return .{ .engine = text },
    }
    var next = args.*;
    next.auto_fit = true;
    fit.runtime.apply(a, &next, r) catch |e| switch (e) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return .{ .engine = unprefixed(fit.runtime.failure(e)) },
    };
    next.auto_fit = false;
    args.* = next;
    const peaks = r.peaks.?;
    return .{ .planned = .{ .context = r.context, .streams = r.streams, .device_total = peaks.device_total, .usable = r.usable, .cache = peaks.cache } };
}

/// One family pricing the receipt reuses: an unpriced family is never measured, a priced one checked once.
const Priced = struct {
    inner: fit.Source,
    family: core.fit_contract.Family,
    fn get(ptr: *const anyopaque, _: std.mem.Allocator, _: core.fit_checkpoint.Metadata) anyerror!?core.fit_contract.Family {
        return @as(*const Priced, @ptrCast(@alignCast(ptr))).family;
    }
    fn measure(ptr: *const anyopaque, a: std.mem.Allocator, io: std.Io) anyerror!core.fit_contract.Measured {
        const p: *const Priced = @ptrCast(@alignCast(ptr));
        return p.inner.measure(p.inner.ctx, a, io);
    }
};

fn unprefixed(text: []const u8) []const u8 {
    const prefix = "--auto-fit: ";
    return if (std.mem.startsWith(u8, text, prefix)) text[prefix.len..] else text;
}

/// What the one startup summary line reads: the resolved model, sizing, engine facts and request defaults.
pub const Facts = struct {
    served: []const u8,
    model_type: []const u8,
    backend: []const u8,
    sizing: Sizing,
    context: ?i64 = null,
    info: api.Info = .{},
    sampling: ?json.Value = null,
    eos: usize = 0,
    /// --no-drafts: the serving line names no draft source, as `draft_line.shown` does.
    no_drafts: bool = false,
};

/// The summary line without its ``[tensorfold]`` prefix.
pub fn writeSummary(w: *std.Io.Writer, f: Facts) std.Io.Writer.Error!void {
    try w.print("ready: model {s} ({s}, {s}) | budget ", .{ f.served, f.model_type, f.backend });
    switch (f.sizing) {
        .planned => |p| try w.print("{d:.2} of {d:.2} GiB usable device memory planned", .{ gib(p.device_total), gib(p.usable) }),
        .named => |flag| try w.print("not measured ({s} named)", .{flag}),
        .engine => try w.writeAll("engine-sized"),
        .refused => |why| try w.print("refused ({s})", .{why}),
    }
    try w.writeAll(" | context ");
    const window: ?u32 = if (f.info.context_window > 0) f.info.context_window else f.info.reported_context_window;
    if (window) |n| try w.print("{d}", .{n}) else if (f.context) |n| try w.print("{d}", .{n}) else try w.writeAll("engine-owned");
    switch (f.sizing) {
        .planned => try w.writeAll(" (fit plan)"),
        .named => |flag| try w.print(" ({s})", .{flag}),
        .engine => |why| try w.print(" (engine default: {s})", .{why}),
        .refused => {},
    }
    try w.print(", {d} lane{s} | sampling ", .{ f.info.lanes, if (f.info.lanes == 1) "" else "s" });
    try writeSampling(w, f.sampling);
    try w.print(", eos {d} id{s} | lossless: ", .{ f.eos, if (f.eos == 1) "" else "s" });
    try writeLossless(w, f.info, f.no_drafts);
}

/// The request defaults a request starts from; ``greedy`` when none samples.
fn writeSampling(w: *std.Io.Writer, set: ?json.Value) std.Io.Writer.Error!void {
    const s = set orelse return w.writeAll("greedy");
    const t = if (s.get("temperature")) |v| v.float64() orelse 0 else 0;
    if (!(t > 0)) try w.writeAll("greedy") else try w.print("temperature={d}", .{t});
    for ([_][]const u8{ "top_p", "top_k", "min_p", "presence_penalty", "frequency_penalty", "repetition_penalty" }) |k| {
        const v = (s.get(k) orelse continue).float64() orelse continue;
        try w.print(" {s}={d}", .{ k, v });
    }
}

/// The exact accelerators this engine runs: verified drafts and the prompt cache's restored states.
fn writeLossless(w: *std.Io.Writer, info: api.Info, no_drafts: bool) std.Io.Writer.Error!void {
    var any = false;
    if (!no_drafts and !info.plain_only) {
        if (info.draft_sources.drafter) |d| {
            try w.print("drafter {s}", .{if (d.name.len > 0) d.name else d.kind});
            any = true;
        }
        if (info.draft_sources.mtp) {
            try w.writeAll(if (any) ", mtp drafts" else "mtp drafts");
            any = true;
        }
        if (info.draft_sources.copies) {
            try w.writeAll(if (any) ", copy drafts" else "copy drafts");
            any = true;
        }
    }
    if (info.prompt_cache) {
        try w.writeAll(if (any) ", prompt cache" else "prompt cache");
        any = true;
    }
    if (!any) try w.writeAll("none");
}

fn gib(bytes: u64) f64 {
    return @as(f64, @floatFromInt(bytes)) / (1 << 30);
}

/// The summary as one log line, written once after the engine and request defaults are settled.
pub fn announce(a: std.mem.Allocator, f: Facts) void {
    var out: std.Io.Writer.Allocating = .init(a);
    defer out.deinit();
    writeSummary(&out.writer, f) catch return;
    @import("log.zig").line("{s}", .{out.written()});
}

test {
    _ = @import("fit_forget_test.zig");
}
