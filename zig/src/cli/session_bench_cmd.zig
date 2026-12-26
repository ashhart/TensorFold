//! `tensorfold session bench`: Phase 0 exact E-Snapshot vs R-Recompute A/B and reuse economics on one GGUF.
const std = @import("std");
const core = @import("core");
const hib = core.agent_hibernate;
const sub = @import("session_fork_cmd.zig");
const Allocator = std.mem.Allocator;

pub const default_prompt = "Explain in one paragraph why exact agent session snapshots must round-trip bit-for-bit.";
pub const default_snapshot = "tensorfold-session-bench.tfsnap";

/// Parsed bench flags; `null` model means the caller must refuse with usage.
pub const Args = struct {
    model_path: ?[]const u8 = null,
    prompt: []const u8 = default_prompt,
    tokens_csv: ?[]const u8 = null,
    snapshot_path: []const u8 = default_snapshot,
    keep_snapshot: bool = false,
    json: bool = false,
    steps: u32 = 16,
    rounds: u32 = 3,
    sampling: hib.SamplingState = .{},
    prices: hib.bench.Prices = .{},
};

fn parseF64(args: []const []const u8, i: *usize) ?f64 {
    const v = std.fmt.parseFloat(f64, sub.nextArg(args, i) orelse return null) catch return null;
    return if (std.math.isFinite(v)) v else null;
}

/// Parses `session bench` flags, printing the offending flag; returns null on a usage error.
pub fn parseArgs(err: *std.Io.Writer, args: []const []const u8) !?Args {
    var o: Args = .{};
    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const arg = args[i];
        const ok = blk: {
            if (std.mem.eql(u8, arg, "--model")) {
                o.model_path = sub.nextArg(args, &i) orelse break :blk false;
            } else if (std.mem.eql(u8, arg, "--prompt")) {
                o.prompt = sub.nextArg(args, &i) orelse break :blk false;
            } else if (std.mem.eql(u8, arg, "--tokens")) {
                o.tokens_csv = sub.nextArg(args, &i) orelse break :blk false;
            } else if (std.mem.eql(u8, arg, "--snapshot")) {
                o.snapshot_path = sub.nextArg(args, &i) orelse break :blk false;
            } else if (std.mem.eql(u8, arg, "--keep-snapshot")) {
                o.keep_snapshot = true;
            } else if (std.mem.eql(u8, arg, "--json")) {
                o.json = true;
            } else if (std.mem.eql(u8, arg, "--steps")) {
                o.steps = std.fmt.parseInt(u32, sub.nextArg(args, &i) orelse break :blk false, 10) catch break :blk false;
            } else if (std.mem.eql(u8, arg, "--rounds")) {
                o.rounds = std.fmt.parseInt(u32, sub.nextArg(args, &i) orelse break :blk false, 10) catch break :blk false;
            } else if (std.mem.eql(u8, arg, "--seed")) {
                o.sampling.seed = std.fmt.parseInt(u64, sub.nextArg(args, &i) orelse break :blk false, 10) catch break :blk false;
            } else if (std.mem.eql(u8, arg, "--temperature")) {
                o.sampling.temperature = parseF64(args, &i) orelse break :blk false;
                o.sampling.enabled = o.sampling.temperature > 0.0;
            } else if (std.mem.eql(u8, arg, "--top-k")) {
                o.sampling.top_k = std.fmt.parseInt(u32, sub.nextArg(args, &i) orelse break :blk false, 10) catch break :blk false;
            } else if (std.mem.eql(u8, arg, "--disk-read-mib-s")) {
                o.prices.disk_read_mib_s = parseF64(args, &i) orelse break :blk false;
            } else if (std.mem.eql(u8, arg, "--gpu-cost-per-hr")) {
                o.prices.gpu_cost_per_hr = parseF64(args, &i) orelse break :blk false;
            } else if (std.mem.eql(u8, arg, "--ram-cost-per-gb-hr")) {
                o.prices.ram_cost_per_gb_hr = parseF64(args, &i) orelse break :blk false;
            } else if (std.mem.eql(u8, arg, "--retain-hours")) {
                o.prices.retain_hours = parseF64(args, &i) orelse break :blk false;
            } else break :blk false;
            break :blk true;
        };
        if (!ok) {
            try err.print("tensorfold session bench: invalid or incomplete flag '{s}'\n", .{arg});
            return null;
        }
    }
    if (o.model_path == null) {
        try err.writeAll("tensorfold session bench: requires --model FILE.gguf\n");
        return null;
    }
    if (o.rounds == 0 or o.rounds > hib.bench.max_rounds or o.steps == 0 or !o.prices.valid()) {
        try err.print("tensorfold session bench: --rounds must be 1..{d}, --steps >= 1, prices finite and >= 0\n", .{
            hib.bench.max_rounds,
        });
        return null;
    }
    return o;
}

/// The exit status of a finished bench: 0 only when every round was bit-exact, else 1.
pub fn exitCode(rep: *const hib.bench.Report) u8 {
    return if (rep.all_exact) 0 else 1;
}

fn refuseExisting(err: *std.Io.Writer, path: []const u8) !u8 {
    try err.print("tensorfold session bench: --snapshot {s} already exists; the bench writes only a new file\n", .{path});
    return 1;
}

/// Runs the bench and prints the human summary or `--json`; exit 1 when any round is not bit-exact.
pub fn run(gpa: Allocator, io: std.Io, out: *std.Io.Writer, err: *std.Io.Writer, args: []const []const u8) !u8 {
    const o = (try parseArgs(err, args)) orelse return 2;
    // refused before the model loads; the bench's exclusive create still refuses a file that appears later
    if (std.Io.Dir.cwd().access(io, o.snapshot_path, .{})) |_| return refuseExisting(err, o.snapshot_path) else |_| {}
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var problem: []const u8 = "";
    var rt = hib.LoadedRuntime.open(gpa, io, o.model_path.?, a, &problem) catch {
        try err.print("tensorfold session bench: {s}\n", .{if (problem.len > 0) problem else "failed to load model"});
        return 1;
    };
    defer rt.deinit();
    const prompt_ids = try sub.resolvePrompt(a, &rt, o.prompt, o.tokens_csv, true);
    var rep = hib.bench.run(gpa, io, &rt, .{
        .prompt_tokens = prompt_ids,
        .steps = o.steps,
        .rounds = o.rounds,
        .snapshot_path = o.snapshot_path,
        .keep_snapshot = o.keep_snapshot,
        .sampling = o.sampling,
        .prices = o.prices,
    }) catch |e| {
        if (e == error.SnapshotPathExists) return refuseExisting(err, o.snapshot_path);
        try err.print("tensorfold session bench: {s}\n", .{@errorName(e)});
        return 1;
    };
    defer rep.deinit();
    if (o.json) try hib.bench.writeJson(out, &rep) else try hib.bench.writeHuman(out, &rep);
    return exitCode(&rep);
}
