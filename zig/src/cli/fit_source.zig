//! The build's fit source: registered families by model_type, and the engines' non-loading measurement.
const std = @import("std");
const core = @import("core");
const engines = @import("native_engines");
const hub = @import("hub.zig");
const fit = @import("fit.zig");
const cli_hints = @import("cli_hints.zig");
const fit_recommend_cmd = @import("fit_recommend_cmd.zig");
const pull_tree = @import("pull_tree.zig");
const sys = @import("sys");

pub const QuantSizing = pull_tree.QuantSizing;
pub const isAuxiliaryGguf = pull_tree.isAuxiliaryGguf;

/// Totals base vs auxiliary (`mmproj`/`mtp`/`dflash`) GGUF bytes inside `dir` for quant sizing.
pub fn ggufSizingInDir(a: std.mem.Allocator, io: std.Io, dir: []const u8, repo_name: []const u8) !QuantSizing {
    var d = try std.Io.Dir.cwd().openDir(io, dir, .{ .iterate = true });
    defer d.close(io);
    var walker = try d.walk(a);
    defer walker.deinit();
    var out: QuantSizing = .{};
    while (try walker.next(io)) |entry| {
        if (entry.kind != .file) continue;
        if (entry.path.len < 5 or !std.ascii.eqlIgnoreCase(entry.path[entry.path.len - 5 ..], ".gguf")) continue;
        const st = entry.dir.statFile(io, entry.basename, .{}) catch continue;
        if (isAuxiliaryGguf(repo_name, entry.path)) {
            out.excluded_aux_bytes +|= st.size;
            out.excluded_aux_files += 1;
        } else {
            out.base_gguf_bytes +|= st.size;
            out.base_gguf_files += 1;
        }
    }
    return out;
}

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
    if (parsed.json) try r.writeJson(a, out) else {
        try r.writeProse(out);
        if (ggufSizingInDir(a, io, dir, parsed.model) catch null) |gguf| {
            if (gguf.base_gguf_files > 0 and gguf.excluded_aux_files > 0) {
                try out.print(
                    "gguf base sizing: {d:.2} MiB ({d} base, {d} auxiliary excluded)\n",
                    .{
                        @as(f64, @floatFromInt(gguf.base_gguf_bytes)) / (1 << 20),
                        gguf.base_gguf_files,
                        gguf.excluded_aux_files,
                    },
                );
            }
        }
    }
    if (!parsed.json and r.reason != .fits) {
        const mc = sys.machine.detect(a, io);
        const req_ctx: u32 = if (parsed.flags.context) |c| @intCast(@max(@as(i64, 0), @min(c, std.math.maxInt(u32)))) else 0;
        _ = try cli_hints.writeForFitReceipt(a, err, r, cli_hints.contextFromMachine(&mc, parsed.model, req_ctx));
    }
    return r.exit();
}
