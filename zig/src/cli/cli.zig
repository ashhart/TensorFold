//! The tensorfold checkpoint subcommands (`models`, `info`, `pull`, `rm`, `plan`, `merge`, `tfq3`, `exl3`) and `log`.
const std = @import("std");
pub const oom_score = @import("core").oom_score;
const models = @import("models.zig");
pub const models_filter = @import("models_filter.zig");
/// The commands `tensorfold mcp` answers its tools with, and the cache helpers they share.
pub const info = @import("info.zig");
pub const pull = @import("pull.zig");
pub const hub = @import("hub.zig");
const delta = @import("delta.zig");
const plan = @import("plan.zig");
const pull_exlr8 = @import("pull_exlr8.zig");
const pull_tfq5 = @import("pull_tfq5.zig");
const rm = @import("rm.zig");
const tfq3 = @import("tfq3.zig");
const exl3_quant = @import("exl3_quant.zig");
const journal_log = @import("journal_log.zig");
const setup_agents = @import("setup_agents.zig");
const tune = @import("tune.zig");
const verify = @import("verify.zig");
const prove = @import("prove.zig");
const bench = @import("bench.zig");
const lora_merge = @import("core").lora_merge;
/// The checkpoints `models` lists, sized, for `tensorfold device`.
pub const onDisk = models.onDisk;
/// `tensorfold start`'s view of the existing registry, fit selector and pull implementation.
pub const start = @import("start.zig");
/// `tensorfold fit` and the source `serve --auto-fit` shares with it: one non-loading fit contract.
pub const fit = @import("fit.zig");
pub const fit_source = @import("fit_source.zig");
pub const model_ref = @import("model_ref.zig");
pub const run_cmd = @import("run_cmd.zig");
pub const dsv41_handoff = @import("dsv41_handoff.zig");
pub const doctor = @import("doctor.zig");
pub const update = @import("update.zig");
pub const update_cmd = @import("update_cmd.zig");
pub const cluster_wizard = @import("cluster_wizard.zig");
pub const cluster_state_store = @import("cluster_state_store.zig");
pub const cluster_wizard_transport = @import("cluster_wizard_transport.zig");
pub const cluster_cmd = @import("cluster_cmd.zig");
pub const settings_hive = @import("settings_hive.zig");
pub const session_cmd = @import("session_cmd.zig");
pub const image_cmd = @import("image_cmd.zig");
pub const interactive_picker = @import("interactive_picker.zig");
pub const refusal_hints = @import("refusal_hints.zig");
pub const cli_hints = @import("cli_hints.zig");
pub const fit_recommend = @import("fit_recommend.zig");
pub const fit_recommend_cmd = @import("fit_recommend_cmd.zig");
pub const wantsClusterWizard = cluster_cmd.wantsWizard;

const usage =
    \\usage: tensorfold models [--all] [--backend metal|cuda|hip|vulkan|cpu] [--max-gb N] [--fit] [--min-params B] [--max-params B] [--json]
    \\       tensorfold start [--yes] [--check] [--startup-timeout SECONDS]
    \\       tensorfold run [MODEL] [--serve] [--host HOST] [--port PORT] [--context N] [--parallel N|auto] [--check] [--dry-run] [--json]
    \\       tensorfold info MODEL [--context N] [--parallel N|auto]
    \\       tensorfold info --hexagon FILE.gguf|DIR
    \\       tensorfold rm REPO[@REVISION] [--yes] [--dry-run]
    \\       tensorfold pull REPO[@REVISION]
    \\       tensorfold pull REPO[@REVISION] --exlr8 PROFILE --node R/N --dir DIR
    \\       tensorfold pull REPO[@REVISION] --tfq TIER|GIB [--node R/N] --dir DIR
    \\                (tiers: ultra|pro|balanced|compact|micro, grades: 15..50 step 5, or RAM: 512g; --tfq5 alias)
    \\                (a gated or private REPO: set HF_TOKEN, or log in with `hf auth login`)
    \\       tensorfold fit MODEL [--json] [--context N] [--parallel N|auto] [--prompt-cache-gib GIB] [--kv-cache bf16|fp8]
    \\       tensorfold fit --recommend [--intent coding|chat|reasoning|vision|fast] [--all] [--json]
    \\       tensorfold fit --defaults [MODEL] [--intent coding|chat|reasoning|vision|fast] [--context N] [--parallel N] [--json]
    \\       tensorfold plan MODEL [--memory-gb GIB] [--ram GB]... [--context N] [--parallel N|auto] [--prompt-cache-gib GIB]
    \\       tensorfold merge MODEL ADAPTER OUT
    \\       tensorfold merge DENSE ADAPTER OUT --quantize SHIPPED
    \\       tensorfold delta diff OLD NEW -o PACK.tfdelta [--json]
    \\       tensorfold delta apply OLD PACK.tfdelta -o NEW [--expect SHA256] [--json]
    \\       tensorfold tfq3 MODEL [--out DIR] [--profile 4b|3.5b|3b] [--target-gib GB] [--fit auto|GB] [--native]
    \\       tensorfold exl3 quant MODEL --out DIR [--bits 4|3.5|...] [--codebook mul1|mcg|inst3] [--hessians DIR]
    \\       tensorfold exl3 inspect DIR
    \\       tensorfold log [list|show ID|follow] [PATH] [--json]   (the request journal, read-only)
    \\       tensorfold setup <claude-code|cursor|codex|opencode|aider|cline> [--url URL] [--model MODEL] [--json]
    \\       tensorfold tune --catalog|--show|--reset|--verify-profile PATH [--json]
    \\       tensorfold verify --model MODEL [--url URL] [--checks LIST] [--out PATH] [--json]
    \\       tensorfold verify --check-seal FILE.json [--json]
    \\       tensorfold prove keygen|sign|verify ...   (Ed25519 parity receipts from verify seals; prove --help)
    \\       tensorfold bench [--url URL] [--suite NAME] [--concurrency LIST] [--prompt-tokens LIST] [--max-tokens N] [--out PATH] [--markdown PATH] [--json]
    \\       tensorfold doctor [--json] [--port PORT] [--cache-dir DIR] [--spill-dir DIR]
    \\       tensorfold doctor --golden10 [--json] [--receipt PATH] [--snapshot FILE.tfsnap]   (local fit and proof receipt)
    \\       tensorfold update [--check] [--version VER] [--allow-prerelease] [--base-url URL] [--json]
    \\       tensorfold cluster init [--name NAME] [--host HOST] [--iface IFACE] [--port PORT] [--transport auto|usb4|rdma|tcp] [--ttl SEC] [--state-file PATH] [--listen] [--json]
    \\       tensorfold cluster join <token-or-uri> [--iface IFACE] [--state-file PATH] [--dry-run] [--json]
    \\       tensorfold cluster status [--state-file PATH] [--json]
    \\       tensorfold settings hive <status|contribute|fetch|sync|off|interval|help> [--json]
    \\       tensorfold session <freeze|thaw|fork|resume|control|verify|bench> [flags]
    \\       tensorfold image build <model_dir|file.gguf> -o <out.tfimage> [--sign-key KEY] [--json]
    \\       tensorfold image inspect <file.tfimage> [--json]
    \\       tensorfold image verify <file.tfimage> [--pubkey KEY] [--json]
    \\
;

/// The cached checkpoints `models` lists, by repo id: a router's models when it has no config.
pub const cachedRepos = @import("hub.zig").cachedRepos;
/// One checkpoint's memory floor and weights as `info` computes them: a router's memory check.
pub const memory = info.memory;

/// True when argv starts with a checkpoint subcommand.
pub fn wants(args: []const []const u8) bool {
    if (args.len == 0) return false;
    const cmd = args[0];
    if (std.mem.eql(u8, cmd, "delta")) return true;
    if (std.mem.eql(u8, cmd, "run")) return !run_cmd.isLowLevelRunnerArgs(args[1..]);
    if (std.mem.eql(u8, cmd, "cluster")) return cluster_cmd.wantsWizard(args);
    return std.mem.eql(u8, cmd, "models") or std.mem.eql(u8, cmd, "info") or std.mem.eql(u8, cmd, "pull") or std.mem.eql(u8, cmd, "merge") or std.mem.eql(u8, cmd, "plan") or std.mem.eql(u8, cmd, "fit") or std.mem.eql(u8, cmd, "rm") or std.mem.eql(u8, cmd, "tfq3") or std.mem.eql(u8, cmd, "exl3") or std.mem.eql(u8, cmd, "log") or std.mem.eql(u8, cmd, "setup") or std.mem.eql(u8, cmd, "tune") or std.mem.eql(u8, cmd, "verify") or std.mem.eql(u8, cmd, "prove") or std.mem.eql(u8, cmd, "bench") or std.mem.eql(u8, cmd, "doctor") or std.mem.eql(u8, cmd, "update") or std.mem.eql(u8, cmd, "settings") or std.mem.eql(u8, cmd, "session") or std.mem.eql(u8, cmd, "image");
}

/// Runs a checkpoint subcommand; `argv` is argv[1..] as in cluster.cli.main.
pub fn main(init: std.process.Init, argv: []const [:0]const u8) !u8 {
    if (argv.len >= 1 and std.mem.eql(u8, argv[0], "settings")) return settings_hive.runInit(init, argv[1..]);
    const a = init.arena.allocator();
    var out_buf: [64 << 10]u8 = undefined;
    var err_buf: [4 << 10]u8 = undefined;
    // Streaming keeps redirected stdout and stderr from overwriting each other.
    var out = std.Io.File.stdout().writerStreaming(init.io, &out_buf);
    var err = std.Io.File.stderr().writerStreaming(init.io, &err_buf);
    defer out.interface.flush() catch {};
    defer err.interface.flush() catch {};
    const args = try a.alloc([]const u8, argv.len);
    for (args, argv) |*x, y| x.* = y;
    return dispatch(a, init.gpa, init.io, &out.interface, &err.interface, init.environ_map, args);
}

/// Runs the interactive TTY model picker when invoked with no subcommand on an interactive terminal.
pub fn runZeroArgInteractive(init: std.process.Init) !u8 {
    return main(init, &.{"run"});
}

/// Dispatches a parsed subcommand argv slice against explicit stdout and stderr writers.
pub fn dispatch(
    a: std.mem.Allocator,
    gpa: std.mem.Allocator,
    io: std.Io,
    out: *std.Io.Writer,
    err: *std.Io.Writer,
    env: *const std.process.Environ.Map,
    args: []const []const u8,
) !u8 {
    if (args.len == 0) {
        try err.writeAll(usage);
        return 2;
    }
    if (args.len >= 2 and std.mem.eql(u8, args[0], "info") and std.mem.eql(u8, args[1], "--hexagon")) {
        if (args.len != 3) {
            try err.writeAll(usage);
            return 2;
        }
        return @import("info_hexagon.zig").run(a, io, out, err, args[2]);
    }
    if (std.mem.eql(u8, args[0], "models")) {
        const parsed = switch (try models_filter.parseArgs(a, args[1..])) {
            .ok => |o| o,
            .err => |msg| {
                try err.print("tensorfold models: {s}\n", .{msg});
                try err.writeAll(models_filter.usage);
                return 2;
            },
        };
        if (parsed.help) {
            try out.writeAll(models_filter.usage);
            return 0;
        }
        return models_filter.run(a, io, out, env, null, parsed, null);
    }
    if (std.mem.eql(u8, args[0], "pull")) {
        if (args.len < 2) {
            try err.writeAll(usage);
            return 2;
        }
        const tfq5_opts = pull_tfq5.parseFlags(args[2..]) catch {
            try err.writeAll(usage);
            return 2;
        };
        if (tfq5_opts) |o| return pull_tfq5.run(a, io, out, err, env, args[1], o);
        const node = pull_exlr8.parseFlags(args[2..]) catch {
            try err.writeAll(usage);
            return 2;
        };
        if (node) |o| return pull_exlr8.run(a, io, out, err, env, args[1], o);
        return pull.run(a, io, out, err, env, null, args[1]);
    }
    if (std.mem.eql(u8, args[0], "rm")) {
        const parsed = rm.parseArgs(args[1..]) orelse {
            try err.writeAll(usage);
            return 2;
        };
        var in_buf: [256]u8 = undefined;
        var input = std.Io.File.stdin().readerStreaming(io, &in_buf);
        const interactive = std.Io.File.stdin().isTty(io) catch false;
        return rm.run(a, io, out, err, env, null, parsed, .{ .interactive = interactive, .input = &input.interface });
    }
    if (std.mem.eql(u8, args[0], "log")) {
        if (args.len == 2 and (std.mem.eql(u8, args[1], "--help") or std.mem.eql(u8, args[1], "-h"))) {
            try out.writeAll(journal_log.usage);
            return 0;
        }
        return journal_log.run(a, io, out, err, env, args[1..]);
    }
    if (std.mem.eql(u8, args[0], "fit")) return fit_source.main(a, io, out, err, env, args[1..]);
    if (std.mem.eql(u8, args[0], "tune")) {
        return tune.run(a, io, out, err, env, args[1..]);
    }
    if (std.mem.eql(u8, args[0], "verify")) {
        return verify.run(a, io, out, err, env, args[1..]);
    }
    if (std.mem.eql(u8, args[0], "prove")) return prove.run(a, io, out, err, args[1..]);
    if (std.mem.eql(u8, args[0], "bench")) {
        return bench.run(a, io, out, err, env, args[1..]);
    }
    if (std.mem.eql(u8, args[0], "plan")) {
        const parsed = plan.parseArgs(a, args[1..]) orelse {
            try err.writeAll(usage);
            return 2;
        };
        if (comptime !plan.supported) {
            try err.writeAll("tensorfold plan: this build has no admission plan reader\n");
            return 2;
        }
        return plan.run(a, io, out, env, parsed.model, .{ .mem_gb = parsed.mem_gb, .ram = parsed.ram, .start = parsed.start });
    }
    if (std.mem.eql(u8, args[0], "merge")) {
        const m = lora_merge.parseArgs(args[1..]) orelse {
            try err.writeAll(usage);
            return 2;
        };
        return lora_merge.run(gpa, io, out, err, m.dense, m.adapter, m.dest, m.shipped);
    }
    if (std.mem.eql(u8, args[0], "delta")) {
        return delta.run(gpa, io, out, err, env, args[1..]);
    }
    if (std.mem.eql(u8, args[0], "tfq3")) {
        return tfq3.run(a, io, out, err, env, args[1..]);
    }
    if (std.mem.eql(u8, args[0], "exl3")) {
        return exl3_quant.run(gpa, io, out, err, env, args[1..]);
    }
    if (std.mem.eql(u8, args[0], "setup")) {
        return setup_agents.run(args[1..], out, err);
    }
    if (std.mem.eql(u8, args[0], "run")) {
        return run_cmd.run(a, io, out, err, env, args[1..]);
    }
    if (std.mem.eql(u8, args[0], "doctor")) {
        return doctor.run(a, io, out, err, env, args[1..]);
    }
    if (std.mem.eql(u8, args[0], "update")) {
        return update_cmd.run(a, io, out, err, env, args[1..]);
    }
    if (std.mem.eql(u8, args[0], "cluster")) {
        return cluster_cmd.run(a, io, out, err, env, args[1..]);
    }
    if (std.mem.eql(u8, args[0], "settings")) {
        return settings_hive.runWithWriters(a, io, env, args[1..], out, err);
    }
    if (std.mem.eql(u8, args[0], "session")) {
        return session_cmd.run(gpa, io, out, err, args[1..]);
    }
    if (std.mem.eql(u8, args[0], "image")) {
        return image_cmd.run(a, gpa, io, out, err, env, args[1..]);
    }
    const info_start = if (args.len >= 2) info.parseStart(args[2..]) else null;
    if (info_start == null) {
        try err.writeAll(usage);
        return 2;
    }
    return info.runStart(a, io, out, env, null, args[1], info_start.?);
}

test "wants only the checkpoint subcommands" {
    try std.testing.expect(wants(&.{"models"}));
    try std.testing.expect(wants(&.{ "info", "Org/Flash" }));
    try std.testing.expect(wants(&.{ "merge", "model", "adapter", "out" }));
    try std.testing.expect(wants(&.{ "merge", "dense", "adapter", "out", "--quantize", "shipped" }));
    try std.testing.expect(wants(&.{"delta"}) and wants(&.{ "delta", "diff", "old", "new", "-o", "pack" }));
    try std.testing.expect(wants(&.{ "rm", "Org/Flash@main", "--yes" }));
    try std.testing.expect(wants(&.{ "tfq3", "Qwen/Qwen3.8-27B" }));
    try std.testing.expect(wants(&.{ "exl3", "inspect", "dir" }));
    try std.testing.expect(wants(&.{"log"}) and wants(&.{ "log", "show", "chatcmpl-a" }));
    try std.testing.expect(wants(&.{ "setup", "claude-code" }));
    try std.testing.expect(wants(&.{"tune"}) and wants(&.{ "tune", "--catalog" }));
    try std.testing.expect(wants(&.{ "image", "build", "dir", "-o", "out.tfimage" }));
    try std.testing.expect(wants(&.{ "image", "inspect", "out.tfimage" }));
    try std.testing.expect(wants(&.{ "image", "verify", "out.tfimage" }));
    try std.testing.expect(wants(&.{"verify"}) and wants(&.{ "verify", "--model", "demo" }));
    try std.testing.expect(wants(&.{"prove"}) and wants(&.{ "prove", "verify", "receipt.json" }));
    try std.testing.expect(wants(&.{"bench"}) and wants(&.{ "bench", "--url", "http://127.0.0.1:8080" }));
    try std.testing.expect(wants(&.{ "fit", "Org/Flash", "--json" }));
    try std.testing.expect(wants(&.{"run"}) and wants(&.{ "run", "qwen4-35b", "--serve" }));
    try std.testing.expect(!wants(&.{ "run", "model", "--tokens", "1,2,3" }) and !wants(&.{ "run", "model", "--tokens-file", "ids.txt" }) and !wants(&.{}) and !wants(&.{"serve"}));
}

test {
    _ = @import("pipeline_admission_test.zig");
    _ = @import("model_ref_test.zig");
    _ = @import("run_check_test.zig");
    _ = @import("run_cmd_test.zig");
    _ = @import("dsv41_handoff.zig");
    _ = @import("refusal_hints.zig");
    _ = @import("cli_dispatch_test.zig");
    _ = @import("cli_wiring_ux_test.zig");
    _ = @import("models_filter_test.zig");
}

test "models filter: cli.dispatch routes filtered queries, help, and validation errors cleanly" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.testing.io;
    var env: std.process.Environ.Map = .init(a);

    var out: std.Io.Writer.Allocating = .init(a);
    var err_out: std.Io.Writer.Allocating = .init(a);
    const rc_ok = try dispatch(a, a, io, &out.writer, &err_out.writer, &env, &.{ "models", "--backend", "metal", "--max-gb", "32", "--json" });
    try std.testing.expectEqual(@as(u8, 0), rc_ok);
    try std.testing.expectEqualStrings("", err_out.written());
    var parsed = try std.json.parseFromSlice(std.json.Value, a, out.written(), .{});
    defer parsed.deinit();
    try std.testing.expectEqualStrings("metal", parsed.value.object.get("filters").?.object.get("backend").?.string);

    out.clearRetainingCapacity();
    err_out.clearRetainingCapacity();
    const rc_bad_backend = try dispatch(a, a, io, &out.writer, &err_out.writer, &env, &.{ "models", "--backend", "tpu" });
    try std.testing.expectEqual(@as(u8, 2), rc_bad_backend);
    try std.testing.expect(std.mem.indexOf(u8, err_out.written(), "unknown backend 'tpu'") != null);

    out.clearRetainingCapacity();
    err_out.clearRetainingCapacity();
    const rc_bad_gb = try dispatch(a, a, io, &out.writer, &err_out.writer, &env, &.{ "models", "--max-gb", "0" });
    try std.testing.expectEqual(@as(u8, 2), rc_bad_gb);
    try std.testing.expect(std.mem.indexOf(u8, err_out.written(), "invalid --max-gb '0'") != null);

    out.clearRetainingCapacity();
    err_out.clearRetainingCapacity();
    const rc_help = try dispatch(a, a, io, &out.writer, &err_out.writer, &env, &.{ "models", "--help" });
    try std.testing.expectEqual(@as(u8, 0), rc_help);
    try std.testing.expect(std.mem.indexOf(u8, out.written(), "--min-params") != null);
}
