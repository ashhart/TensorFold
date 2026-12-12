//! The build's fit source: registered families by model_type, and the engines' non-loading measurement.
const std = @import("std");
const core = @import("core");
const engines = @import("native_engines");
const hub = @import("hub.zig");
const fit = @import("fit.zig");

/// No family prices its complete service peak for fit yet, so every registered one is named and left unpriced.
const unpriced = "no family adapter prices its KV, recurrent, scratch and staging peaks for fit yet";

fn family(_: *const anyopaque, _: std.mem.Allocator, meta: core.fit_checkpoint.Metadata) anyerror!?core.fit_contract.Family {
    const registered = hub.family(meta.model_type) orelse return null;
    const trained = meta.trained_context orelse 1;
    return .{ .name = registered.title, .limits = .{ .trained_context = trained, .default_context = trained, .max_streams = 1 }, .costs = null, .missing = unpriced };
}

fn measure(_: *const anyopaque, a: std.mem.Allocator, io: std.Io) anyerror!core.fit_contract.Measured {
    if (comptime @hasDecl(engines, "fit")) return engines.fit.measure(a, io);
    return .{ .backend = "this build", .blocked = .{ .reason = .measurement_unavailable, .detail = "this build's engines have no fit adapter" } };
}

const nothing: u8 = 0;

pub fn source() fit.Source {
    return .{ .ctx = &nothing, .family = family, .measure = measure };
}

/// `tensorfold fit MODEL ...`: a cached repo id or a directory; nothing downloads. Exit 2 when MODEL is not found.
pub fn main(a: std.mem.Allocator, io: std.Io, out: *std.Io.Writer, err: *std.Io.Writer, env: ?*const std.process.Environ.Map, args: []const []const u8) !u8 {
    const parsed = fit.parse(args) orelse {
        try err.writeAll("usage:\n" ++ fit.usage);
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
    return fit.run(a, io, out, dir, parsed, source());
}
