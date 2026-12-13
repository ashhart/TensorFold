//! `tensorfold tune --run MODEL`: measure exact settings on this device and save the winner as a sealed recipe.
const std = @import("std");
const core = @import("core");
const hub = @import("hub.zig");
const managed = @import("benchmark_server.zig");
const startup = @import("tune_startup.zig");
const serve = @import("tune_serve.zig");
const driver = core.tune_driver;
const recipe = core.tune_recipe;
const fingerprint = core.tune_fingerprint;
const Allocator = std.mem.Allocator;

pub const usage =
    \\usage: tensorfold tune --run MODEL [--backend B] [--device N] [--drafter DIR|none] [--context N]
    \\                       [--min-gain PCT] [--budget SECONDS] [--startup-timeout SECONDS] [--recipe-dir DIR]
    \\                       [--dry-run] [--json]
    \\
;

pub const Options = struct {
    model: []const u8 = "",
    backend: []const u8 = "auto",
    device: ?u32 = null,
    drafter: ?[]const u8 = null,
    context: ?i64 = null,
    min_gain_pct: f64 = recipe.min_gain_floor_pct,
    budget_seconds: f64 = 1800,
    startup_timeout_s: f64 = 600,
    recipe_dir: ?[]const u8 = null,
    dry_run: bool = false,
    json: bool = false,
};

/// Whether `args` (after `tune`) ask for a measured run, which needs this serving binary.
pub fn wanted(args: []const []const u8) bool {
    for (args) |arg| if (std.mem.eql(u8, arg, "--run")) return true;
    return false;
}

fn number(comptime T: type, text: []const u8) ?T {
    return switch (@typeInfo(T)) {
        .float => blk: {
            const x = std.fmt.parseFloat(T, text) catch break :blk null;
            break :blk if (std.math.isFinite(x) and x >= 0) x else null;
        },
        else => std.fmt.parseInt(T, text, 10) catch null,
    };
}

/// Parses the arguments after `tune`; null with `why` on any unknown flag, missing or out-of-range value.
pub fn parseArgs(args: []const []const u8, why: *[]const u8) ?Options {
    var o: Options = .{};
    var i: usize = 0;
    why.* = "";
    while (i < args.len) : (i += 1) {
        const arg = args[i];
        if (std.mem.eql(u8, arg, "--dry-run")) {
            o.dry_run = true;
            continue;
        }
        if (std.mem.eql(u8, arg, "--json")) {
            o.json = true;
            continue;
        }
        if (i + 1 >= args.len) {
            why.* = "every option but --dry-run and --json takes a value";
            return null;
        }
        const v = args[i + 1];
        i += 1;
        if (std.mem.eql(u8, arg, "--run")) o.model = v else if (std.mem.eql(u8, arg, "--backend")) o.backend = v else if (std.mem.eql(u8, arg, "--drafter")) o.drafter = v else if (std.mem.eql(u8, arg, "--recipe-dir")) o.recipe_dir = v else if (std.mem.eql(u8, arg, "--device")) {
            o.device = number(u32, v) orelse return refuse(why, "--device takes a whole GPU ordinal");
        } else if (std.mem.eql(u8, arg, "--context")) {
            o.context = number(i64, v) orelse return refuse(why, "--context takes a whole token count");
        } else if (std.mem.eql(u8, arg, "--min-gain")) {
            o.min_gain_pct = number(f64, v) orelse return refuse(why, "--min-gain takes a percentage");
            if (o.min_gain_pct < recipe.min_gain_floor_pct) return refuse(why, "--min-gain is at least 3 (percent): noise never replaces the defaults");
        } else if (std.mem.eql(u8, arg, "--budget")) {
            o.budget_seconds = number(f64, v) orelse return refuse(why, "--budget takes seconds");
        } else if (std.mem.eql(u8, arg, "--startup-timeout")) {
            o.startup_timeout_s = number(f64, v) orelse return refuse(why, "--startup-timeout takes seconds");
            if (o.startup_timeout_s < 1 or o.startup_timeout_s > 3600) return refuse(why, "--startup-timeout is 1 to 3600 seconds");
        } else return refuse(why, "unknown option");
    }
    if (o.model.len == 0) return refuse(why, "--run MODEL is required");
    return o;
}

fn refuse(why: *[]const u8, text: []const u8) ?Options {
    why.* = text;
    return null;
}

fn modelType(a: Allocator, io: std.Io, dir: []const u8, problem: *[]const u8) ![]const u8 {
    const bytes = (try @import("checkpoint_config").read(a, io, dir, problem)) orelse return "unknown";
    const doc = std.json.parseFromSliceLeaky(std.json.Value, a, bytes, .{}) catch return "unknown";
    if (doc != .object) return "unknown";
    const t = doc.object.get("model_type") orelse return "unknown";
    return if (t == .string) @import("checkpoint_config").canonicalModelType(t.string) else "unknown";
}

fn fail(io: std.Io, text: []const u8) u8 {
    std.Io.File.stderr().writeStreamingAll(io, text) catch {};
    std.Io.File.stderr().writeStreamingAll(io, "\n") catch {};
    return 1;
}

const DriverGpus = @FieldType(startup.Serving, "driver_gpus");
const unidentified = "tensorfold tune: this GPU is not known exactly: CUDA needs its driver's list, Metal and HIP " ++
    "one GPU, each a readable driver version and checkpoint";

/// The command; `version` is this binary's release version, `driver_gpus` its driver's GPU list (CUDA builds).
pub fn main(init: std.process.Init, args: []const [:0]const u8, version: []const u8, driver_gpus: DriverGpus) !u8 {
    const a = init.arena.allocator();
    const io = init.io;
    var why: []const u8 = "";
    const o = parseArgs(@ptrCast(args), &why) orelse {
        try std.Io.File.stderr().writeStreamingAll(io, usage);
        if (why.len > 0) try std.Io.File.stderr().writeStreamingAll(io, try std.fmt.allocPrint(a, "tensorfold tune: {s}\n", .{why}));
        return 2;
    };
    var problem: []const u8 = "";
    const dir = try hub.resolve(a, io, init.environ_map, o.model, &problem) orelse return fail(io, problem);
    const model_type = try modelType(a, io, dir, &problem);
    const backend = if (std.mem.eql(u8, o.backend, "auto")) managed.buildBackend() else o.backend;
    // the serve children inherit this environment and get --device, so the same ordinal names their GPU
    const s: startup.Serving = .{
        .model_dir = dir,
        .model_type = model_type,
        .backend = backend,
        .device_index = try startup.ordinal(backend, o.device, init.environ_map),
        .version = version,
        .driver_gpus = driver_gpus,
    };
    const here = startup.live(a, io, s) orelse return fail(io, unidentified);
    const recipe_dir = (if (o.recipe_dir) |d| d else try startup.recipeDir(a, init.environ_map)) orelse
        return fail(io, "tensorfold tune: no HOME or USERPROFILE and no --recipe-dir or TF_TUNE_RECIPE_DIR");
    const work_dir = try std.fs.path.join(a, &.{ recipe_dir, ".runs" });
    try std.Io.Dir.cwd().createDirPath(io, work_dir);
    const exe = try std.process.executablePathAlloc(io, a);
    const child_argv = try serve.argv(a, .{ .exe = exe, .dir = dir, .backend = backend, .max_tokens = driver.builtin_corpus.max_tokens, .context = o.context, .device = o.device, .drafter = o.drafter });
    var harness = serve.Serve.init(init.gpa, io, init.environ_map, child_argv, work_dir, o.startup_timeout_s);
    defer harness.deinit();
    const stamp = core.tune_profile.formatUtcTimestamp(io);
    var out = driver.tune(init.gpa, io, harness.harness(), .{
        .target = here.target,
        .fingerprint = here.fp,
        .created_utc = &stamp,
        .min_gain_pct = o.min_gain_pct,
        .budget_seconds = o.budget_seconds,
    }) catch |e| return fail(io, if (harness.problem.len > 0) harness.problem else switch (e) {
        error.NondeterministicBaseline => "tensorfold tune: two runs of the defaults gave different tokens or logprobs; nothing can be proved exact here",
        else => try std.fmt.allocPrint(a, "tensorfold tune: {s}", .{@errorName(e)}),
    });
    defer out.deinit(init.gpa);
    if (harness.teardown_failed) return fail(io, harness.problem);
    const saved: ?[]const u8 = if (out.body != null and !o.dry_run) try recipe.save(a, io, recipe_dir, out.body.?) else null;
    var text: std.Io.Writer.Allocating = .init(a);
    if (o.json) try report(&text.writer, out, here.fp, saved) else try prose(&text.writer, out, here.fp, saved, o.dry_run);
    try std.Io.File.stdout().writeStreamingAll(io, text.written());
    return 0;
}

pub fn report(w: *std.Io.Writer, out: driver.Outcome, fp: fingerprint.Fingerprint, saved: ?[]const u8) !void {
    const Trial = struct { knob: []const u8, value: []const u8, accepted: bool, reason: []const u8, gain_pct: f64 };
    var trials: [256]Trial = undefined;
    var n: usize = 0;
    if (out.sweep) |sw| for (sw.trials) |t| if (n < trials.len) {
        trials[n] = .{ .knob = t.knob_name, .value = t.candidate_value, .accepted = t.accepted, .reason = @tagName(t.reason), .gain_pct = t.gain_pct };
        n += 1;
    };
    const id = fingerprint.id(fp);
    try std.json.Stringify.value(.{
        .verdict = out.verdict.label(),
        .fingerprint_id = &id,
        .fingerprint = fp,
        .baseline_tok_s = out.baseline.median_tok_s,
        .trials = trials[0..n],
        .recipe = out.body,
        .saved = saved,
    }, .{ .whitespace = .indent_2 }, w);
    try w.writeByte('\n');
}

pub fn prose(w: *std.Io.Writer, out: driver.Outcome, fp: fingerprint.Fingerprint, saved: ?[]const u8, dry_run: bool) !void {
    try w.print("device: {s} ({s}, {s}), engine {s}\nmodel: {s} ({s})\n", .{ fp.device, fp.arch, fp.driver, fp.engine, fp.model_type, fp.model_format });
    try w.print("defaults: {d:.2} committed tok/s, TTFT {d:.1} ms\n", .{ out.baseline.median_tok_s, out.baseline.ttft_ms });
    if (out.sweep) |sw| for (sw.trials) |t| {
        const sign: []const u8 = if (t.gain_pct >= 0) "+" else "";
        try w.print("  {s}={s}: {s} ({s}, {s}{d:.2}%)\n", .{ t.knob_name, t.candidate_value, if (t.accepted) "kept" else "rejected", @tagName(t.reason), sign, t.gain_pct });
    };
    switch (out.verdict) {
        .winner => {
            const r = out.body.?.receipt;
            try w.print("winner: +{d:.2}% committed tok/s ({d:.2} -> {d:.2}), bit-exact on {d} prompts\n", .{ r.gain_pct, r.baseline_tok_s, r.candidate_tok_s, r.prompts });
            for (out.body.?.overrides) |ov| try w.print("  {s}={s}\n", .{ ov.name, ov.value });
            if (saved) |p| try w.print("saved: {s} (serve applies it; --no-recipe or TF_TUNE_RECIPE=0 turns it off)\n", .{p});
            if (dry_run) try w.writeAll("dry run: nothing saved\n");
        },
        else => try w.print("no recipe ({s}): serve keeps its defaults\n", .{out.verdict.label()}),
    }
}

test {
    _ = @import("tune_run_test.zig");
}
