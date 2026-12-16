//! `tensorfold` on Linux with CUDA: a model run on token ids with no Python at all, plus the oracle checks.

const std = @import("std");
const cuda = @import("cuda");
const nemotron = @import("nemotron");
const core = @import("core");
const lanes = @import("lanes");
const checks = @import("cuda_checks.zig");
const kernel_checks = @import("cuda_kernel_checks.zig");
const precision = @import("cuda_precision.zig");
const kl = @import("cuda_kl.zig");
const shared_checks = @import("cuda_shared_checks.zig");
const checkpoint_cli = @import("checkpoint_cli");
const server_start = @import("server_start");
const cluster = @import("cluster");
const lanes_cli = @import("cuda_lanes.zig");
const segments_cli = @import("cuda_segments.zig");
const train_check = @import("cuda_train_check.zig");
const dory_cli = @import("cuda_dory.zig");
const ricursive_cli = @import("cuda_ricursive.zig");
const decode = nemotron.decode;

const usage =
    \\usage: tensorfold run MODEL --tokens ID,ID,... [--max-tokens N] [--no-drafts] [--report PATH] [--kernels DIR|native] [--device N]
    \\         [--temperature T] [--top-k K] [--top-p P] [--min-p M] [--seed S]   (temperature 0: greedy)
    \\         [--context N] [--ignore-eos] [--eager] [--costs MS1,...,MSW,LEVEL]   (W window rows: 32 for a latent MoE, else 16)
    \\         [--loops N]   (a Dory checkpoint: passes over its recurrent block, 1-4; default its n_recurrent_loops)
    \\         [--carveout]   (KV caches in GB10's display memory first; also TF_CUDA_CARVEOUT=1,
    \\         sized by TF_CUDA_CARVEOUT_MIB (default 1792), card TF_DRM_CARD (default /dev/dri/card0),
    \\         source TF_CUDA_CARVEOUT_SOURCE: drm (default) or daemon, whose socket is TF_CUDA_CARVEOUT_SOCKET and whose
    \\         key is TF_CUDA_CARVEOUT_KEY or the first line of TF_CUDA_CARVEOUT_KEY_FILE)
    \\         [--tokens-file PATH] [--segments N]   (N whole 2048-row prompt chunks a call as staggered segments,
    \\         1-4; default TF_CUDA_SEGMENTS, else 1)
    \\       tensorfold segments MODEL IDS_FILE... [--counts 1,2,3,4] [--repeat N] [--max-tokens N] [--profile]
    \\                (each prompt prefilled at every segment count, interleaved: state hashes, prompt and decode speed)
    \\       tensorfold check-weights MODEL DIGESTS.json [--kernels DIR]
    \\       tensorfold teacher MODEL TEACHER.json [--dump DIR] [--kernels DIR]
    \\       tensorfold prefill MODEL PROMPTS.json NAME [--dump DIR] [--kernels DIR]
    \\       tensorfold rounds MODEL --tokens ID,... [--max-tokens N]   (GPU ms a serial and a window graph round)
    \\       tensorfold check-draws MODEL FIXTURES_DIR   (MTP draws against the lane fixtures)
    \\       tensorfold shared-widths MODEL PROMPTS.json --streams N [--max-tokens N] [sampling as run]
    \\                (N streams' continuations as shared windows of varying splits against serial, 2 <= N <= 8; 16 wide)
    \\       tensorfold check-kernels MODEL   (lane_gemv and the forked MoE against the kernels they replace, real weights)
    \\       tensorfold train-check MODEL   (Sliding Weights' gradients against the forward by finite differences)
    \\       tensorfold check-precision MODEL --tokens ID,... --dump DIR   (ModelOpt projections against fp64 and NVIDIA's math)
    \\       tensorfold margins MODEL --tokens ID,... --gold ID,...   (a gold reply teacher-forced: where argmax differs)
    \\       tensorfold digest MODEL   (every byte of the checkpoint hashed, as a tensor-parallel rank checks it at load)
    \\       tensorfold kl MODEL --tokens ID,... [--gold ID,...] [--max-tokens N] (--dump FILE | --against FILE) [--precision P]
    \\                (logits rows to FILE, fed --gold then greedy; or FILE's tokens fed: KL, top-1 and NLL against its rows)
    \\                [--gold-file PATH] [--chunk ROWS]   (a Ripple checkpoint: every prompt row's logits, the prompt in chunks of ROWS)
    \\       tensorfold widths MODEL --tokens ID,... [--max-tokens N] [--eager] [sampling as run]
    \\                (every verify width, 1-32 for a latent MoE else 1-16, against serial decoding, a wrong draft every third window)
    \\       tensorfold models
    \\       tensorfold info MODEL
    \\       tensorfold pull REPO[@REVISION]
    \\       tensorfold rm REPO[@REVISION] [--yes] [--dry-run]
    \\       tensorfold tfq3 MODEL [--out DIR] [--profile 4b|3.5b|3b] [--dry-run]
    \\       tensorfold log [list|show ID|follow] [PATH] [--json]   (the request journal, read-only)
    \\       tensorfold tune --catalog|--show|--reset|--verify-profile PATH [--json]
    \\       tensorfold verify --model MODEL [--url URL] [--out PATH] [--json]
    \\       tensorfold lanes MODEL PROMPTS.json [--solo] [--max-tokens N] [--no-drafts] [sampling as run] [--report PATH]
    \\                (every prompt through the lane core at once, or one at a time with --solo)
    \\       tensorfold config validate FILE
    \\       tensorfold doctor [--json] [--port PORT] [--cache-dir DIR] [--spill-dir DIR]
    \\       tensorfold update [--check] [--version VER] [--allow-prerelease] [--base-url URL] [--json]
    \\       tensorfold cluster init|join|check|status
    \\       tensorfold serve [MODEL] --cluster FILE
    \\       tensorfold node --name NAME --cluster FILE
    \\
;

pub fn main(init: std.process.Init) !u8 {
    const gpa = init.gpa;
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    // The version must work without a model, driver or GPU, and reach scripts on stdout.
    if (args.len >= 2 and std.mem.eql(u8, args[1], "--version")) {
        if (args.len > 2) {
            std.debug.print("{s}", .{usage});
            return 2;
        }
        try std.Io.File.stdout().writeStreamingAll(init.io, "tensorfold " ++ @import("build_options").version ++ "\n");
        return 0;
    }
    // Cluster commands must work without a model load. node joins over MCDMA, through the library each node names.
    if (args.len >= 2 and checkpoint_cli.wantsClusterWizard(@ptrCast(args[1..]))) return checkpoint_cli.main(init, args[1..]);
    if (args.len >= 2 and cluster.cli.wants(@ptrCast(args[1..]))) return cluster.cli.main(init, args[1..]);
    if (args.len >= 2 and cluster.validate.wants(@ptrCast(args[1..]))) return cluster.validate.main(init, args[1..]);
    // Interactive zero-arg launch opens the hardware-ranked model picker only on a live TTY.
    if (args.len == 1 and checkpoint_cli.interactive_picker.isInteractiveTty(init.io)) return checkpoint_cli.runZeroArgInteractive(init);
    // The checkpoint commands must work without a model, driver or GPU too.
    if (args.len >= 2 and std.mem.eql(u8, args[1], "start")) return server_start.mainCuda(init, args[2..]);
    if (args.len >= 2 and checkpoint_cli.wants(@ptrCast(args[1..]))) return checkpoint_cli.main(init, args[1..]);
    // A leading flag is not a command: the usage covers it, without touching the GPU.
    if (args.len >= 2 and std.mem.startsWith(u8, args[1], "--")) {
        std.debug.print("{s}", .{usage});
        return 2;
    }
    if (args.len < 3) {
        std.debug.print("{s}", .{usage});
        return 2;
    }
    var opts = Options{ .model = args[2] };
    var positional: std.ArrayList([]const u8) = .empty;
    defer positional.deinit(gpa);
    defer gpa.free(opts.tokens);
    defer gpa.free(opts.gold);
    defer if (opts.costs) |c| gpa.free(c);
    var i: usize = 3;
    while (i < args.len) : (i += 1) {
        const a = args[i];
        const value = if (i + 1 < args.len) args[i + 1] else "";
        if (std.mem.eql(u8, a, "--tokens")) {
            opts.tokens = try parseIds(gpa, value);
            i += 1;
        } else if (std.mem.eql(u8, a, "--gold")) {
            opts.gold = try parseIds(gpa, value);
            i += 1;
        } else if (std.mem.eql(u8, a, "--gold-file")) {
            gpa.free(opts.gold);
            opts.gold = try segments_cli.readIds(gpa, init.io, value);
            i += 1;
        } else if (std.mem.eql(u8, a, "--chunk")) {
            opts.chunk = try std.fmt.parseInt(usize, value, 10);
            i += 1;
        } else if (std.mem.eql(u8, a, "--precision")) {
            opts.math = std.meta.stringToEnum(nemotron.Precision, value) orelse return error.BadPrecision;
            i += 1;
        } else if (std.mem.eql(u8, a, "--against")) {
            opts.against = value;
            i += 1;
        } else if (std.mem.eql(u8, a, "--max-tokens")) {
            opts.max_tokens = try std.fmt.parseInt(u32, value, 10);
            i += 1;
        } else if (std.mem.eql(u8, a, "--temperature")) {
            opts.sampling.temperature = try std.fmt.parseFloat(f64, value);
            i += 1;
        } else if (std.mem.eql(u8, a, "--top-k")) {
            opts.sampling.top_k = try std.fmt.parseInt(u32, value, 10);
            i += 1;
        } else if (std.mem.eql(u8, a, "--top-p")) {
            opts.sampling.top_p = try std.fmt.parseFloat(f64, value);
            i += 1;
        } else if (std.mem.eql(u8, a, "--min-p")) {
            opts.sampling.min_p = try std.fmt.parseFloat(f64, value);
            i += 1;
        } else if (std.mem.eql(u8, a, "--seed")) {
            opts.sampling.seed = try std.fmt.parseInt(u64, value, 10);
            i += 1;
        } else if (std.mem.eql(u8, a, "--report")) {
            opts.report = value;
            i += 1;
        } else if (std.mem.eql(u8, a, "--kernels")) {
            opts.kernels = value;
            i += 1;
        } else if (std.mem.eql(u8, a, "--device")) {
            opts.device = try std.fmt.parseInt(u32, value, 10);
            i += 1;
        } else if (std.mem.eql(u8, a, "--dump")) {
            opts.dump = value;
            i += 1;
        } else if (std.mem.eql(u8, a, "--costs")) {
            opts.costs = try parseFloats(gpa, value);
            i += 1;
        } else if (std.mem.eql(u8, a, "--tokens-file")) {
            gpa.free(opts.tokens);
            opts.tokens = try segments_cli.readIds(gpa, init.io, value);
            i += 1;
        } else if (std.mem.eql(u8, a, "--loops")) {
            opts.loops = try std.fmt.parseInt(usize, value, 10);
            i += 1;
        } else if (std.mem.eql(u8, a, "--segments")) {
            opts.segments = try std.fmt.parseInt(usize, value, 10);
            i += 1;
        } else if (std.mem.eql(u8, a, "--counts")) {
            opts.counts = try parseCounts(value);
            i += 1;
        } else if (std.mem.eql(u8, a, "--streams")) {
            opts.streams = try std.fmt.parseInt(usize, value, 10);
            i += 1;
        } else if (std.mem.eql(u8, a, "--repeat")) {
            opts.repeat = try std.fmt.parseInt(usize, value, 10);
            i += 1;
        } else if (std.mem.eql(u8, a, "--profile")) {
            opts.profile = true;
        } else if (std.mem.eql(u8, a, "--context")) {
            opts.context = try std.fmt.parseInt(u32, value, 10);
            i += 1;
        } else if (std.mem.eql(u8, a, "--no-drafts")) {
            opts.drafts = false;
        } else if (std.mem.eql(u8, a, "--solo")) {
            opts.solo = true;
        } else if (std.mem.eql(u8, a, "--ignore-eos")) {
            opts.stop_eos = false;
        } else if (std.mem.eql(u8, a, "--eager")) {
            opts.graphs = false;
        } else if (std.mem.eql(u8, a, "--carveout")) {
            opts.carveout = true;
        } else if (std.mem.startsWith(u8, a, "--")) {
            std.debug.print("unknown option {s}\n{s}", .{ a, usage });
            return 2;
        } else try positional.append(gpa, a);
    }
    if (std.mem.eql(u8, args[1], "digest")) { // no GPU: every byte of the checkpoint, as a TP rank hashes it at load
        const c = try nemotron.identity.Content.start(gpa, init.io, opts.model, (try nemotron.Config.read(gpa, init.io, opts.model)).held != null);
        const d = try c.finish();
        std.debug.print("RESULT digest {s}\n", .{&std.fmt.bytesToHex(d, .lower)});
        return 0;
    }
    const settings = @import("sys").environment;
    if (try startRefusal(init.arena.allocator(), init.environ_map, .{ .cuda = true, .device = opts.device, .segments = if (opts.segments) |n| @intCast(n) else null, .carveout = opts.carveout })) |why| {
        std.debug.print("{s}\n", .{why});
        return 2;
    }
    if (try core.cuda_vmm_sleep.refusal(init.arena.allocator(), init.environ_map)) |why| {
        std.debug.print("{s}\n", .{why});
        return 2;
    }
    if (@import("sys").metal_idle_hold.refusal(init.environ_map.get("TF_METAL_IDLE_RESIDENCY_HOLD"), .non_metal)) |why| {
        std.debug.print("{s}\n", .{why});
        return 2;
    }
    if (try settings.read(bool, "TF_METAL_BATCHED_DFLASH2_VERIFY", false)) {
        std.debug.print("TF_METAL_BATCHED_DFLASH2_VERIFY=1: verified dormant opt-in Metal batched DFlash2 verify planner is not wired into live serving yet; unset TF_METAL_BATCHED_DFLASH2_VERIFY or set it to 0\n", .{});
        return 2;
    }
    const device = try deviceOrdinal(opts.device, init.environ_map.get("TF_CUDA_DEVICE"));
    var driver = try cuda.Driver.open();
    defer driver.close();
    var ctx = try cuda.Context.init(&driver, @intCast(device));
    defer ctx.deinit();
    const kernels: ?[]const u8 = switch (try cuda.aot.pick(init.arena.allocator(), init.io, opts.kernels orelse init.environ_map.get("TENSORFOLD_CUDA_KERNELS"), try ctx.capability())) {
        .native => null,
        .captured => |dir| dir,
        .missing => |dir| {
            std.debug.print("{s} holds no aot.json: give a captured set's folder, or native for our own glue kernels\n", .{dir});
            return 2;
        },
    };
    if (std.mem.eql(u8, args[1], "run") and dory_cli.wants(gpa, init.io, opts.model)) {
        const s: ?lanes.Sampling = if (opts.sampling.temperature > 0) opts.sampling else null;
        return dory_cli.run(gpa, init.io, &ctx, opts.model, .{ .tokens = opts.tokens, .max_tokens = opts.max_tokens, .loops = opts.loops, .context = opts.context, .drafts = opts.drafts, .graphs = opts.graphs, .stop_eos = opts.stop_eos, .sampling = s });
    }
    if (ricursive_cli.wants(gpa, init.io, opts.model)) {
        if (kernels != null or opts.sampling.temperature > 0 or opts.loops != null) {
            std.debug.print("Ripple on CUDA runs greedily on its own kernels: --kernels native, temperature 0, no --loops\n", .{});
            return 2;
        }
        const ro: ricursive_cli.Options = .{ .tokens = opts.tokens, .gold = opts.gold, .max_tokens = opts.max_tokens, .context = opts.context, .stop_eos = opts.stop_eos, .report = opts.report, .chunk = opts.chunk, .dump = opts.dump, .against = opts.against, .graphs = opts.graphs };
        if (std.mem.eql(u8, args[1], "run")) return ricursive_cli.run(gpa, init.io, &ctx, opts.model, ro);
        if (std.mem.eql(u8, args[1], "kl")) return ricursive_cli.klRun(gpa, init.io, &ctx, opts.model, ro);
        std.debug.print("Ripple on CUDA takes run and kl so far\n", .{});
        return 2;
    }
    if (opts.loops != null) {
        std.debug.print("--loops sets a Dory checkpoint's recurrent passes: {s} is not one\n", .{opts.model});
        return 2;
    }
    if (opts.chunk != null) {
        std.debug.print("--chunk forwards a Ripple prompt in chunks: {s} is not a Ripple checkpoint\n", .{opts.model});
        return 2;
    }
    const env = init.environ_map;
    var carve: ?cuda.Carveout = null;
    if (try cuda.carveout.requested(.read(opts.carveout, env))) |want| {
        carve = try cuda.Carveout.from(&driver, want);
        std.debug.print("display carveout: {d} MiB, {s}\n", .{ carve.?.bytes() >> 20, carve.?.how() });
    }
    defer if (carve) |*c| c.close();
    const cmd = args[1];
    const bench = std.mem.eql(u8, cmd, "segments");
    const decoding = std.mem.eql(u8, cmd, "run") or std.mem.eql(u8, cmd, "lanes") or bench;
    const mtp = std.mem.eql(u8, cmd, "check-weights") or std.mem.eql(u8, cmd, "rounds") or std.mem.eql(u8, cmd, "check-draws") or std.mem.eql(u8, cmd, "widths") or std.mem.eql(u8, cmd, "check-kernels") or (decoding and opts.drafts);
    const widths = std.mem.eql(u8, cmd, "widths");
    const graphs = opts.graphs and (std.mem.eql(u8, cmd, "run") or std.mem.eql(u8, cmd, "rounds") or bench or widths);
    const sampling: ?lanes.Sampling = if ((std.mem.eql(u8, cmd, "run") or widths) and opts.sampling.temperature > 0) opts.sampling else null;
    const segments = opts.segments orelse @as(usize, @intCast((try settings.parse("TF_CUDA_SEGMENTS", init.environ_map.get("TF_CUDA_SEGMENTS"))) orelse 1));
    // a rank past 0 of a tensor-parallel latent MoE holds expert shares and serves rank 0's jobs, whatever the command
    if (init.environ_map.get("TF_NEMOTRON_RANK")) |r| if (!std.mem.eql(u8, r, "0")) {
        nemotron.worker.serve(gpa, init.io, &ctx, opts.model, opts.math, null) catch |err| {
            cuda.tp_watch.fail(@errorName(err)); // rank 0 stops with this rank's error
            std.log.err("expert rank stopped: {s}", .{@errorName(err)});
            std.c._exit(1); // a stream may still wait on rank 0: a normal exit would join it
        };
        return 0;
    };
    _ = try @import("sys").environment.read(bool, "TF_NEMOTRON_WIDE_ROUNDS", false); // a malformed switch refuses; unset or 0, main's
    const engine = nemotron.Engine.init(gpa, init.io, &ctx, opts.model, kernels, .{ .context = opts.context, .mtp = mtp, .graphs = graphs, .sampling = sampling, .segments = segments, .carveout = if (carve) |*c| c else null, .precision = opts.math }) catch |err| {
        cuda.tp_watch.fail(@errorName(err)); // the other ranks stop with this error
        return err;
    };
    defer engine.deinit();
    if (carve) |*c| {
        const free = (try ctx.memInfo()).free;
        std.debug.print("cache room: {d} MiB free on the device + {d} MiB left in the carveout; own KV planes carved {d} MiB\n", .{ free >> 20, c.freeBytes() >> 20, engine.b.carvedBytes() >> 20 });
    }
    const rest = positional.items;
    if (std.mem.eql(u8, cmd, "run")) return run(gpa, init.io, engine, opts);
    if (std.mem.eql(u8, cmd, "lanes") and rest.len == 1) {
        const s: ?lanes.Sampling = if (opts.sampling.temperature > 0) opts.sampling else null;
        return lanes_cli.run(gpa, init.io, engine, opts.model, .{ .prompts = rest[0], .max_tokens = @intCast(opts.max_tokens), .sampling = s, .drafts = opts.drafts, .solo = opts.solo, .report = opts.report });
    }
    if (bench and rest.len >= 1) {
        var drafter: ?nemotron.Drafter = if (opts.drafts) try nemotron.Drafter.init(gpa, init.io, engine, opts.model, opts.graphs, opts.costs) else null;
        defer if (drafter) |*d| d.deinit();
        const counts = opts.counts.items[0..opts.counts.len];
        return segments_cli.run(gpa, init.io, engine, if (drafter) |*d| d else null, .{ .files = rest, .counts = counts, .repeat = opts.repeat, .max_tokens = opts.max_tokens, .stop_eos = opts.stop_eos, .profile = opts.profile, .report = opts.report });
    }
    if (std.mem.eql(u8, cmd, "check-weights") and rest.len == 1) return checks.weights(gpa, init.io, engine, rest[0]);
    if (std.mem.eql(u8, cmd, "teacher") and rest.len == 1) return checks.teacher(gpa, init.io, engine, rest[0], opts.dump);
    if (std.mem.eql(u8, cmd, "prefill") and rest.len == 2) return checks.prefill(gpa, init.io, engine, rest[0], rest[1], opts.dump);
    if (std.mem.eql(u8, cmd, "rounds")) return checks.rounds(engine, opts.tokens, opts.max_tokens);
    if (std.mem.eql(u8, cmd, "margins")) return checks.margins(gpa, engine, opts.tokens, opts.gold);
    if (std.mem.eql(u8, cmd, "kl")) return kl.run(gpa, init.io, engine, opts.tokens, opts.gold, opts.max_tokens, opts.dump, opts.against);
    if (widths) return checks.widths(gpa, engine, opts.tokens, opts.max_tokens);
    if (std.mem.eql(u8, cmd, "check-draws") and rest.len == 1) return checks.draws(gpa, init.io, engine, rest[0]);
    if (std.mem.eql(u8, cmd, "shared-widths") and rest.len == 1) {
        const s: ?lanes.Sampling = if (opts.sampling.temperature > 0) opts.sampling else null;
        return shared_checks.widths(gpa, init.io, engine, rest[0], opts.streams, opts.max_tokens, s);
    }
    if (std.mem.eql(u8, cmd, "check-precision")) return precision.check(gpa, init.io, engine, opts.model, opts.tokens, opts.dump orelse return error.NeedsDumpDir);
    if (std.mem.eql(u8, cmd, "check-kernels")) {
        try engine.reset();
        return kernel_checks.check(gpa, engine);
    }
    if (std.mem.eql(u8, cmd, "train-check")) return train_check.check(gpa, init.io, engine, opts.model);
    std.debug.print("{s}", .{usage});
    return 2;
}

const Options = struct {
    model: []const u8,
    tokens: []u32 = &.{},
    gold: []u32 = &.{},
    math: ?nemotron.Precision = null, // --precision checkpoint|full (null: the checkpoint's math where it is built)
    against: ?[]const u8 = null, // kl: the reference run's logits file
    max_tokens: usize = 256,
    sampling: lanes.Sampling = .{ .seed = 0, .temperature = 0 },
    drafts: bool = true,
    report: ?[]const u8 = null,
    kernels: ?[]const u8 = null,
    device: ?u32 = null,
    dump: ?[]const u8 = null,
    context: ?usize = null,
    stop_eos: bool = true,
    graphs: bool = true,
    solo: bool = false,
    costs: ?[]f64 = null,
    segments: ?usize = null,
    loops: ?usize = null, // a Dory checkpoint's recurrent passes (run only)
    chunk: ?usize = null, // kl on a Ripple checkpoint: every prompt row's logits, the prompt in chunks of this many rows
    counts: Counts = .{ .items = .{ 1, 2, 3, 4 }, .len = 4 },
    repeat: usize = 3,
    streams: usize = 4,
    profile: bool = false,
    carveout: bool = false,
};

/// Segment counts for `segments`, one to four of them.
const Counts = struct { items: [4]usize, len: usize };

fn parseCounts(text: []const u8) !Counts {
    var c: Counts = .{ .items = undefined, .len = 0 };
    var it = std.mem.tokenizeAny(u8, text, ", ");
    while (it.next()) |t| {
        if (c.len == c.items.len) return error.TooManyCounts;
        c.items[c.len] = try std.fmt.parseInt(usize, t, 10);
        c.len += 1;
    }
    return c;
}

/// The GPU ordinal `--device` or `TF_CUDA_DEVICE` picks before an engine loads (PR #354); nothing set means 0.
fn deviceOrdinal(flag: ?u32, env: ?[]const u8) !u32 {
    return @import("sys").environment.device(flag, env);
}

fn parseFloats(gpa: std.mem.Allocator, text: []const u8) ![]f64 {
    var out: std.ArrayList(f64) = .empty;
    errdefer out.deinit(gpa);
    var it = std.mem.tokenizeAny(u8, text, ", ");
    while (it.next()) |t| try out.append(gpa, try std.fmt.parseFloat(f64, t));
    return out.toOwnedSlice(gpa);
}

fn parseIds(gpa: std.mem.Allocator, text: []const u8) ![]u32 {
    var out: std.ArrayList(u32) = .empty;
    errdefer out.deinit(gpa);
    var it = std.mem.tokenizeAny(u8, text, ", ");
    while (it.next()) |t| try out.append(gpa, try std.fmt.parseInt(u32, t, 10));
    return out.toOwnedSlice(gpa);
}

fn run(gpa: std.mem.Allocator, io: std.Io, e: *nemotron.Engine, o: Options) !u8 {
    if (o.tokens.len == 0) return error.NoPromptTokens;
    const room = e.max_len - o.tokens.len - nemotron.state.max_rows;
    const count = @max(1, @min(o.max_tokens, room));
    var drafter: ?nemotron.Drafter = if (o.drafts) try nemotron.Drafter.init(gpa, io, e, o.model, o.graphs, o.costs) else null;
    defer if (drafter) |*d| d.deinit();
    if (drafter) |d| {
        const v = d.rules.subset.costs.verify;
        const w = d.rules.subset.costs.rows;
        std.debug.print("up to {d} MTP drafts a round, each verified while it pays for its row (measured: {d:.2}/{d:.2}/{d:.2}/{d:.2}/{d:.2} ms at 1/2/4/8/{d} rows, {d:.3} ms a draft)\n", .{ w - 1, v[1], v[2], v[4], v[8], v[w], w, d.rules.subset.costs.level });
    }
    const res = try decode.generate(gpa, io, e, if (drafter) |*d| d else null, o.tokens, count, .{ .stop_eos = o.stop_eos });
    defer gpa.free(res.tokens);
    var digest: [32]u8 = undefined;
    const text = try core.ids_json.write(gpa, res.tokens);
    defer gpa.free(text);
    std.crypto.hash.sha2.Sha256.hash(text, &digest, .{});
    const hex = std.fmt.bytesToHex(digest, .lower);
    const steps = @max(1, res.tokens.len - 1);
    const ms = res.decode_seconds * 1e3 / @as(f64, @floatFromInt(steps));
    std.debug.print("tokens {d} sha {s} prefill {d:.4}s decode {d:.4}s {d:.3} ms/token rounds {d} accepted {d} segments {d}\n", .{ res.tokens.len, hex[0..12], res.prefill_seconds, res.decode_seconds, ms, res.rounds, res.accepted, e.segments });
    if (o.report) |path| {
        const report = .{
            .engine = "zig-cuda",
            .prompt_tokens = o.tokens,
            .tokens = res.tokens,
            .token_sha256 = hex,
            .prefill_seconds = res.prefill_seconds,
            .decode_seconds = res.decode_seconds,
            .ms_per_token = ms,
            .rounds = res.rounds,
            .accepted_drafts = res.accepted,
            .drafted = res.drafted,
            .drafts = o.drafts,
            .sampling = e.sampling,
            .graphs = o.graphs,
            .load_seconds = e.load_seconds,
            .max_len = e.max_len,
            .segments = e.segments,
            .carved_bytes = e.b.carvedBytes(),
        };
        const json = try std.json.Stringify.valueAlloc(gpa, report, .{});
        defer gpa.free(json);
        try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = path, .data = json });
    }
    return 0;
}

/// Refused before the CUDA driver opens: malformed settings and the unwired sink audit, then the decode feedback ring.
fn startRefusal(a: std.mem.Allocator, environment: anytype, flags: @import("sys").environment.Flags) !?[]const u8 {
    if (try @import("sys").verify_sink.startup(a, environment, flags)) |why| return why;
    return @import("native_engines").decode_feedback.refusal();
}

test "the decode feedback switch refuses on the direct CUDA CLI by cuda.open's name" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const env = @import("sys").env;
    const refused = @import("native_engines").decode_feedback.refused;
    var environ: std.process.Environ.Map = .{ .array_hash_map = .empty, .allocator = a };
    try std.testing.expect(try startRefusal(a, &environ, .{ .cuda = true }) == null);
    defer _ = env.unsetenv("TF_X_DECODE_FEEDBACK");
    for ([_][:0]const u8{ "0", "1" }) |raw| {
        try environ.put("TF_X_DECODE_FEEDBACK", raw);
        _ = env.setenv("TF_X_DECODE_FEEDBACK", raw, 1);
        const why = try startRefusal(a, &environ, .{ .cuda = true });
        if (raw[0] == '0') try std.testing.expect(why == null) else try std.testing.expectEqualStrings(refused, why.?);
    }
    try environ.put("TF_X_DECODE_FEEDBACK", "on");
    _ = env.setenv("TF_X_DECODE_FEEDBACK", "on", 1);
    const malformed = (try startRefusal(a, &environ, .{ .cuda = true })).?;
    try std.testing.expect(std.mem.startsWith(u8, malformed, "TF_X_DECODE_FEEDBACK=\"on\": expected 0 or 1"));
}

test "the device ordinal comes from --device, then TF_CUDA_DEVICE, else 0" {
    try std.testing.expectEqual(@as(u32, 1), try deviceOrdinal(1, null));
    try std.testing.expectEqual(@as(u32, 1), try deviceOrdinal(1, "7")); // the flag wins
    try std.testing.expectEqual(@as(u32, 3), try deviceOrdinal(null, "3"));
    try std.testing.expectEqual(@as(u32, 0), try deviceOrdinal(null, null));
    try std.testing.expectEqual(@as(u32, 0), try deviceOrdinal(null, ""));
    try std.testing.expectError(error.InvalidEnvironment, @import("sys").environment.parse("TF_CUDA_DEVICE", "4294967296"));
}

fn clusterDispatchTarget(args: []const []const u8) enum { wizard, file_cluster, other } {
    if (checkpoint_cli.wantsClusterWizard(args)) return .wizard;
    if (args.len >= 1 and std.mem.eql(u8, args[0], "cluster")) return .file_cluster;
    return .other;
}

test "cluster wizard precedence routes wizard subcommands ahead of file-based cluster.cli" {
    try std.testing.expectEqual(.wizard, clusterDispatchTarget(&.{ "cluster", "join", "tfjoin://v1/demo" }));
    try std.testing.expectEqual(.wizard, clusterDispatchTarget(&.{ "cluster", "init", "--name", "lab" }));
    try std.testing.expectEqual(.wizard, clusterDispatchTarget(&.{ "cluster", "status", "--json" }));
    try std.testing.expectEqual(.wizard, clusterDispatchTarget(&.{ "cluster", "--help" }));
    try std.testing.expectEqual(.file_cluster, clusterDispatchTarget(&.{ "cluster", "init", "--node", "a=127.0.0.1" }));
    try std.testing.expectEqual(.file_cluster, clusterDispatchTarget(&.{ "cluster", "check", "--cluster", "c.json" }));
    try std.testing.expectEqual(.file_cluster, clusterDispatchTarget(&.{ "cluster", "status", "--cluster", "c.json" }));
    try std.testing.expectEqual(.other, clusterDispatchTarget(&.{ "models", "--json" }));
}
