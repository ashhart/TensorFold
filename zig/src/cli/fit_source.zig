//! The build's fit source: registered families by model_type, and the engines' non-loading measurement.
const std = @import("std");
const core = @import("core");
const engines = @import("native_engines");
const hub = @import("hub.zig");
const fit = @import("fit.zig");
const cli_hints = @import("cli_hints.zig");
const fit_recommend_cmd = @import("fit_recommend_cmd.zig");
const sys = @import("sys");

/// A family without a complete backend cost adapter stays explicitly unpriced.
const unpriced = "this family/backend has no complete KV, recurrent, scratch and staging cost adapter for fit";

const Context = struct { io: std.Io, dir: []const u8 };

fn family(ptr: *const anyopaque, a: std.mem.Allocator, meta: core.fit_checkpoint.Metadata) anyerror!?core.fit_contract.Family {
    const ctx: *const Context = @ptrCast(@alignCast(ptr));
    if (comptime @hasDecl(engines, "fit")) if (comptime @hasDecl(engines.fit, "family")) {
        if (try engines.fit.family(a, ctx.io, ctx.dir, meta)) |priced| return priced;
    };
    const registered = hub.family(meta.model_type) orelse return null;
    const trained = meta.trained_context orelse 1;
    return .{ .name = registered.title, .limits = .{ .trained_context = trained, .default_context = trained, .max_streams = 1 }, .costs = null, .missing = unpriced };
}

fn measure(_: *const anyopaque, a: std.mem.Allocator, io: std.Io) anyerror!core.fit_contract.Measured {
    if (comptime @hasDecl(engines, "fit")) return engines.fit.measure(a, io);
    return .{ .backend = "this build", .blocked = .{ .reason = .measurement_unavailable, .detail = "this build's engines have no fit adapter" } };
}

pub fn source(a: std.mem.Allocator, io: std.Io, dir: []const u8) !fit.Source {
    const ctx = try a.create(Context);
    ctx.* = .{ .io = io, .dir = dir };
    return .{ .ctx = ctx, .family = family, .measure = measure };
}

/// `tensorfold fit MODEL ...`: a cached repo id or a directory; nothing downloads. Exit 2 when MODEL is not found.
pub fn main(a: std.mem.Allocator, io: std.Io, out: *std.Io.Writer, err: *std.Io.Writer, env: ?*const std.process.Environ.Map, args: []const []const u8) !u8 {
    if (fit_recommend_cmd.wants(args)) return fit_recommend_cmd.run(a, io, out, err, args);
    const parsed = fit.parse(args) orelse {
        try err.writeAll("usage:\n" ++ fit.usage ++ fit_recommend_cmd.usage);
        return 2;
    };
    const dir: []const u8 = blk: {
        if (hub.isDir(io, parsed.model)) break :blk parsed.model;
        if (hub.isRepoIdLike(parsed.model)) {
            const root = try hub.cacheDir(a, env, null);
            if (try hub.cachedSnapshot(a, io, root, parsed.model)) |snapshot| break :blk snapshot;
            try err.print("{s} is not in the Hugging Face cache; fit reads cached metadata only: tensorfold pull {s}\n", .{ parsed.model, parsed.model });
            return 2;
        }
        try err.print("{s} is neither a directory nor a Hugging Face repo id (owner/name)\n", .{parsed.model});
        return 2;
    };
    const r = try fit.receipt(a, io, dir, parsed.flags, try source(a, io, dir));
    if (parsed.json) try r.writeJson(a, out) else try r.writeProse(out);
    if (!parsed.json and r.reason != .fits) {
        const mc = sys.machine.detect(a, io);
        const req_ctx: u32 = if (parsed.flags.context) |c| @intCast(@max(@as(i64, 0), @min(c, std.math.maxInt(u32)))) else 0;
        _ = try cli_hints.writeForFitReceipt(a, err, r, cli_hints.contextFromMachine(&mc, parsed.model, req_ctx));
    }
    return r.exit();
}
