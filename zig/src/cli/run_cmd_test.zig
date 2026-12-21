//! Host unit tests for `tensorfold run` parsing, chat/serve/check lifecycles, compatibility, and dispatch.
const std = @import("std");
const catalog = @import("catalog.zig");
const run_check = @import("run_check.zig");
const run_cmd = @import("run_cmd.zig");
const sys = @import("sys");
const Machine = sys.machine.Machine;

const gib: u64 = sys.machine.gib;

fn macChip(chip: []const u8, mem_gib: u64, gpu_gib: u64) Machine {
    var mc: Machine = .{ .backend = .metal, .memory = mem_gib * gib, .gpu_limit = gpu_gib * gib };
    mc.setChip(chip);
    return mc;
}

fn mac(mem_gib: u64, gpu_gib: u64) Machine {
    return macChip("Apple M5 Max", mem_gib, gpu_gib);
}

fn gpu(vram_gib: u64) Machine {
    var mc: Machine = .{ .backend = .cuda, .memory = vram_gib * gib, .gpu_limit = vram_gib * gib };
    mc.setChip("GB10");
    return mc;
}

test "run_cmd parses flags, defaults, and preserves all low-level runner invocations including --tokens-file" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    const empty = (try run_cmd.parseArgs(a, &.{})).ok;
    try std.testing.expect(empty.model == null and !empty.serve and !empty.host_explicit and !empty.port_explicit);

    const full = (try run_cmd.parseArgs(a, &.{
        "qwen4-35b",   "--serve",   "--host",            "::1",
        "--port=9090", "--context", "32768",             "--parallel=auto",
        "--api-key",   "sk-demo",   "--require-api-key", "--check",
        "--dry-run",   "--json",
    })).ok;
    try std.testing.expectEqualStrings("qwen4-35b", full.model.?);
    try std.testing.expect(full.serve and full.host_explicit and full.port_explicit and full.check and full.dry_run and full.json and full.require_api_key);
    try std.testing.expectEqual(@as(u16, 9090), full.port);
    try std.testing.expectEqual(@as(?u32, 32768), full.context);
    try std.testing.expectEqual(run_cmd.Parallel.auto, full.parallel);

    try std.testing.expect((try run_cmd.parseArgs(a, &.{"--help"})).ok.help);
    try std.testing.expect((try run_cmd.parseArgs(a, &.{"--unknown"}) == .err));
    try std.testing.expect((try run_cmd.parseArgs(a, &.{ "a", "b" }) == .err));
    try std.testing.expect((try run_cmd.parseArgs(a, &.{ "--port", "0" }) == .err));
    try std.testing.expect((try run_cmd.parseArgs(a, &.{ "--context", "0" }) == .err));
    try std.testing.expect((try run_cmd.parseArgs(a, &.{ "--parallel", "512" }) == .err));
    try std.testing.expect((try run_cmd.parseArgs(a, &.{ "--host", "bad host" }) == .err));
    try std.testing.expect((try run_cmd.parseArgs(a, &.{ "--api-key", "has space" }) == .err));

    try std.testing.expect(run_cmd.isLowLevelRunnerArgs(&.{ "model", "--tokens", "1,2,3" }));
    try std.testing.expect(run_cmd.isLowLevelRunnerArgs(&.{ "model", "--tokens-file", "ids.txt" }));
    try std.testing.expect(run_cmd.isLowLevelRunnerArgs(&.{ "model", "--tokens-file=ids.txt" }));
    try std.testing.expect(run_cmd.isLowLevelRunnerArgs(&.{ "model", "--gold-file", "g.bin" }));
    try std.testing.expect(run_cmd.isLowLevelRunnerArgs(&.{ "model", "--lanes=auto" }));
    try std.testing.expect(!run_cmd.isLowLevelRunnerArgs(&.{ "qwen4-35b", "--serve", "--port", "8080", "--context", "8192" }));

    for ([_][:0]const u8{ @embedFile("cuda_main.zig"), @embedFile("cuda_dory.zig"), @embedFile("cuda_ricursive.zig"), @embedFile("xpu_main.zig") }) |src| {
        var tok = std.zig.Tokenizer.init(src);
        while (true) {
            const t = tok.next();
            if (t.tag == .eof or t.tag == .keyword_test) break;
            if (t.tag != .string_literal) continue;
            const lit = src[t.loc.start + 1 .. t.loc.end - 1];
            if (!std.mem.startsWith(u8, lit, "--") or lit.len <= 2) continue;
            if (std.mem.indexOfAny(u8, lit, " =,") != null) continue;
            if (std.mem.eql(u8, lit, "--version") or std.mem.eql(u8, lit, "--context") or std.mem.eql(u8, lit, "--ctx")) continue;
            if (!run_cmd.isLowLevelRunnerArgs(&.{ "model", lit })) {
                std.debug.print("missing low-level runner flag in run_cmd.low_level_flags: {s}\n", .{lit});
                return error.MissedRunnerFlag;
            }
        }
    }
}

test "run_cmd chat mode honors chat_cli_child contract and refuses Windows and serve-only flags" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const cache_dir = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}/cache", .{tmp.sub_path});

    var out: std.Io.Writer.Allocating = .init(a);
    var err_out: std.Io.Writer.Allocating = .init(a);
    const code = try run_cmd.runWithDeps(a, io, &out.writer, &err_out.writer, null, &.{ "qwen4-35b", "--context", "16384", "--dry-run", "--json" }, .{
        .machine = mac(64, 48),
        .cache_override = cache_dir,
        .exe = "tensorfold-native",
        .is_windows = false,
    });
    try std.testing.expectEqual(@as(u8, 0), code);
    const parsed = try std.json.parseFromSlice(std.json.Value, a, out.written(), .{});
    const root = parsed.value.object;
    try std.testing.expectEqualStrings("chat", root.get("mode").?.string);
    try std.testing.expectEqual(@as(i64, 0), root.get("port").?.integer);
    try std.testing.expectEqualStrings("http://127.0.0.1:<auto>/v1", root.get("endpoint").?.string);
    try std.testing.expectEqualStrings("key-protected", root.get("auth").?.string);
    try std.testing.expect(root.get("memory_bytes").? == .null);
    const argv = root.get("command").?.array.items;
    try std.testing.expectEqualStrings("chat", argv[1].string);
    for (argv) |arg| {
        try std.testing.expect(!std.mem.eql(u8, arg.string, "--host"));
        try std.testing.expect(!std.mem.eql(u8, arg.string, "--port"));
        try std.testing.expect(!std.mem.eql(u8, arg.string, "--api-key"));
    }

    for ([_][]const []const u8{
        &.{ "qwen4-35b", "--port", "9000", "--dry-run" },
        &.{ "qwen4-35b", "--host", "127.0.0.1", "--dry-run" },
        &.{ "qwen4-35b", "--api-key", "sk-demo", "--dry-run" },
        &.{ "qwen4-35b", "--require-api-key", "--dry-run" },
    }) |bad_chat| {
        out.clearRetainingCapacity();
        err_out.clearRetainingCapacity();
        const rc = try run_cmd.runWithDeps(a, io, &out.writer, &err_out.writer, null, bad_chat, .{
            .machine = mac(64, 48),
            .cache_override = cache_dir,
            .exe = "tensorfold-native",
            .is_windows = false,
        });
        try std.testing.expectEqual(@as(u8, 2), rc);
        try std.testing.expect(std.mem.indexOf(u8, err_out.written(), "require --serve") != null);
    }

    err_out.clearRetainingCapacity();
    const win_rc = try run_cmd.runWithDeps(a, io, &out.writer, &err_out.writer, null, &.{"qwen4-35b"}, .{
        .machine = mac(64, 48),
        .cache_override = cache_dir,
        .exe = "tensorfold-native",
        .is_windows = true,
    });
    try std.testing.expectEqual(@as(u8, 2), win_rc);
    try std.testing.expect(std.mem.indexOf(u8, err_out.written(), "Windows") != null);
}

test "run_cmd refuses incompatible, multi-machine, untested, and over-budget catalog entries" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const cache_dir = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}/cache", .{tmp.sub_path});

    const cases = [_]struct { model: []const u8, mc: Machine, needle: []const u8 }{
        .{ .model = "inkling2-mini", .mc = gpu(128), .needle = "not supported on backend 'cuda'" },
        .{ .model = "nemotron-super", .mc = mac(256, 192), .needle = "not supported on backend 'metal'" },
        .{ .model = "glm-5.3-flash", .mc = mac(256, 192), .needle = "requires 2 machines" },
        .{ .model = "flint", .mc = macChip("Apple M4 Max", 64, 48), .needle = "untested on 'Apple M4 Max'" },
        .{ .model = "lfm2.5", .mc = gpu(13), .needle = "exceeding this machine's" },
    };
    for (cases) |c| {
        var out: std.Io.Writer.Allocating = .init(a);
        var err_out: std.Io.Writer.Allocating = .init(a);
        const rc = try run_cmd.runWithDeps(a, io, &out.writer, &err_out.writer, null, &.{ c.model, "--serve", "--dry-run" }, .{
            .machine = c.mc,
            .cache_override = cache_dir,
            .exe = "tensorfold-native",
        });
        try std.testing.expectEqual(@as(u8, 2), rc);
        try std.testing.expect(std.mem.indexOf(u8, err_out.written(), c.needle) != null);
    }

    const boundary = [_]catalog.Entry{
        .{ .title = "Qwen4-35B-A3B", .format = "TFQ", .repo = "Org/Boundary", .download = 20 * gib, .metal = true, .cuda = true, .recipe = "docs/recipes/qwen4-35b-a3b-cuda.md" },
    };
    var b_out: std.Io.Writer.Allocating = .init(a);
    var b_err: std.Io.Writer.Allocating = .init(a);
    const over_rc = try run_cmd.runWithDeps(a, io, &b_out.writer, &b_err.writer, null, &.{ "qwen4-35b", "--serve", "--dry-run" }, .{
        .entries = &boundary,
        .machine = gpu(21),
        .cache_override = cache_dir,
        .exe = "tensorfold-native",
    });
    try std.testing.expectEqual(@as(u8, 2), over_rc);
    try std.testing.expect(std.mem.indexOf(u8, b_err.written(), "needs 22.0 GiB") != null);
}

test "run_cmd honors catalog hf_dir manual-install directories and refuses missing manual installs" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const home_dir = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}/home", .{tmp.sub_path});
    const cache_dir = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}/cache", .{tmp.sub_path});
    var env: std.process.Environ.Map = .init(a);
    try env.put("HOME", home_dir);

    var miss_out: std.Io.Writer.Allocating = .init(a);
    var miss_err: std.Io.Writer.Allocating = .init(a);
    const miss_rc = try run_cmd.runWithDeps(a, io, &miss_out.writer, &miss_err.writer, &env, &.{ "flint", "--serve", "--dry-run" }, .{
        .machine = mac(64, 48),
        .cache_override = cache_dir,
        .exe = "tensorfold-native",
    });
    try std.testing.expectEqual(@as(u8, 2), miss_rc);
    try std.testing.expect(std.mem.indexOf(u8, miss_err.written(), "hf download RecursiveSI/flint-int4") != null);
    try std.testing.expect(std.mem.indexOf(u8, miss_err.written(), "~/models/flint-int4") != null);

    try tmp.dir.createDirPath(io, "home/models/flint-int4");
    var hit_out: std.Io.Writer.Allocating = .init(a);
    var hit_err: std.Io.Writer.Allocating = .init(a);
    const hit_rc = try run_cmd.runWithDeps(a, io, &hit_out.writer, &hit_err.writer, &env, &.{ "flint", "--serve", "--dry-run", "--json" }, .{
        .machine = mac(64, 48),
        .cache_override = cache_dir,
        .exe = "tensorfold-native",
    });
    try std.testing.expectEqual(@as(u8, 0), hit_rc);
    const parsed = try std.json.parseFromSlice(std.json.Value, a, hit_out.written(), .{});
    const root = parsed.value.object;
    try std.testing.expect(root.get("cached").?.bool);
    try std.testing.expect(!root.get("needs_pull").?.bool);
    const manual_dir = try std.fs.path.join(a, &.{ home_dir, "models", "flint-int4" });
    try std.testing.expectEqualStrings(manual_dir, root.get("command").?.array.items[2].string);
}

test "run_cmd formats 3-line summary, enforces loopback auth, suggests typos, and runs check-and-stop" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const cache_dir = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}/cache", .{tmp.sub_path});

    const entries = [_]catalog.Entry{
        .{ .title = "Qwen4-35B-A3B", .format = "tfq-packed", .repo = "Org/Demo", .revision = "2222222222222222222222222222222222222222", .download = 20 * gib, .metal = true, .cuda = true, .recipe = "docs/recipes/qwen4-35b-a3b-cuda.md" },
    };

    var out: std.Io.Writer.Allocating = .init(a);
    var err_out: std.Io.Writer.Allocating = .init(a);
    const rc_lan = try run_cmd.runWithDeps(a, io, &out.writer, &err_out.writer, null, &.{ "qwen4-35b", "--serve", "--host", "0.0.0.0", "--dry-run" }, .{
        .entries = &entries,
        .machine = mac(64, 48),
        .cache_override = cache_dir,
        .exe = "tensorfold-native",
    });
    try std.testing.expectEqual(@as(u8, 2), rc_lan);
    try std.testing.expect(std.mem.indexOf(u8, err_out.written(), "refusing to bind non-loopback host") != null);

    err_out.clearRetainingCapacity();
    const rc_typo = try run_cmd.runWithDeps(a, io, &out.writer, &err_out.writer, null, &.{ "qwen4-34b", "--serve", "--dry-run" }, .{
        .machine = mac(64, 48),
        .cache_override = cache_dir,
        .exe = "tensorfold-native",
        .is_windows = true,
    });
    try std.testing.expectEqual(@as(u8, 2), rc_typo);
    try std.testing.expect(std.mem.indexOf(u8, err_out.written(), "did you mean 'qwen4-35b'?") != null);

    const CheckState = struct {
        tmp_dir: std.Io.Dir,
        pulled: usize = 0,
        checked: bool = false,
        execed: bool = false,
        check_argv: []const []const u8 = &.{},

        fn fakePull(ctx: ?*anyopaque, _: std.mem.Allocator, io_arg: std.Io, _: *std.Io.Writer, _: *std.Io.Writer, _: ?*const std.process.Environ.Map, _: ?[]const u8, _: []const u8) anyerror!u8 {
            const self: *@This() = @ptrCast(@alignCast(ctx.?));
            self.pulled += 1;
            try self.tmp_dir.createDirPath(io_arg, "cache/models--Org--Demo/refs");
            try self.tmp_dir.createDirPath(io_arg, "cache/models--Org--Demo/snapshots/2222222222222222222222222222222222222222");
            try self.tmp_dir.writeFile(io_arg, .{ .sub_path = "cache/models--Org--Demo/refs/main", .data = "2222222222222222222222222222222222222222\n" });
            try self.tmp_dir.writeFile(io_arg, .{ .sub_path = "cache/models--Org--Demo/snapshots/2222222222222222222222222222222222222222/config.json", .data = "{}" });
            return 0;
        }
        fn fakeExec(ctx: ?*anyopaque, _: []const []const u8) anyerror!u8 {
            const self: *@This() = @ptrCast(@alignCast(ctx.?));
            self.execed = true;
            return 0;
        }
        fn fakeCheck(ctx: ?*anyopaque, argv: []const []const u8, _: run_cmd.Plan) anyerror!u8 {
            const self: *@This() = @ptrCast(@alignCast(ctx.?));
            self.checked = true;
            self.check_argv = argv;
            return 0;
        }
    };

    var st: CheckState = .{ .tmp_dir = tmp.dir };
    out.clearRetainingCapacity();
    err_out.clearRetainingCapacity();
    const rc_chk = try run_cmd.runWithDeps(a, io, &out.writer, &err_out.writer, null, &.{ "qwen4-35b", "--check", "--port", "9001" }, .{
        .entries = &entries,
        .machine = mac(64, 48),
        .cache_override = cache_dir,
        .exe = "tensorfold-native",
        .pull_ctx = &st,
        .pull_fn = CheckState.fakePull,
        .exec_ctx = &st,
        .exec_fn = CheckState.fakeExec,
        .check_ctx = &st,
        .check_fn = CheckState.fakeCheck,
    });
    try std.testing.expectEqual(@as(u8, 0), rc_chk);
    try std.testing.expectEqual(@as(usize, 1), st.pulled);
    try std.testing.expect(st.checked and !st.execed);
    try std.testing.expectEqual(@as(usize, 3), std.mem.count(u8, out.written(), "\n"));
    try std.testing.expect(std.mem.indexOf(u8, out.written(), "Format: TFQ") != null);
    try std.testing.expect(std.mem.indexOf(u8, out.written(), "check and stop") != null);
    try std.testing.expectEqualStrings("serve", st.check_argv[1]);
    try std.testing.expect(hasArgPair(st.check_argv, "--port", "9001"));

    out.clearRetainingCapacity();
    err_out.clearRetainingCapacity();
    const rc_auto_chk = try run_cmd.runWithDeps(a, io, &out.writer, &err_out.writer, null, &.{ "qwen4-35b", "--check", "--dry-run", "--json" }, .{
        .entries = &entries,
        .machine = mac(64, 48),
        .cache_override = cache_dir,
        .exe = "tensorfold-native",
    });
    try std.testing.expectEqual(@as(u8, 0), rc_auto_chk);
    var parsed_auto = try std.json.parseFromSlice(std.json.Value, a, out.written(), .{});
    defer parsed_auto.deinit();
    try std.testing.expectEqual(@as(i64, 0), parsed_auto.value.object.get("port").?.integer);
    try std.testing.expectEqualStrings("http://127.0.0.1:<auto>/v1", parsed_auto.value.object.get("endpoint").?.string);
    const auto_cmd = parsed_auto.value.object.get("command").?.array.items;
    var saw_port_zero = false;
    for (0..auto_cmd.len - 1) |i| {
        if (std.mem.eql(u8, auto_cmd[i].string, "--port") and std.mem.eql(u8, auto_cmd[i + 1].string, "0")) saw_port_zero = true;
    }
    try std.testing.expect(saw_port_zero);
}

fn hasArgPair(argv: []const []const u8, flag: []const u8, value: []const u8) bool {
    if (argv.len < 2) return false;
    for (0..argv.len - 1) |i| {
        if (std.mem.eql(u8, argv[i], flag) and std.mem.eql(u8, argv[i + 1], value)) return true;
    }
    return false;
}

fn hasFlag(argv: []const []const u8, flag: []const u8) bool {
    for (argv) |arg| if (std.mem.eql(u8, arg, flag)) return true;
    return false;
}

test "run_cmd preserves pre-M5 Metal drafter exclusion across no-model post-pull execution when drafter is cached" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.testing.io;

    const PullState = struct {
        tmp_dir: std.Io.Dir,
        sub_prefix: []const u8,
        pulled_specs: std.ArrayList([]const u8) = .empty,
        exec_argv: []const []const u8 = &.{},

        fn fakePull(ctx: ?*anyopaque, alloc: std.mem.Allocator, io_arg: std.Io, _: *std.Io.Writer, _: *std.Io.Writer, _: ?*const std.process.Environ.Map, _: ?[]const u8, spec: []const u8) anyerror!u8 {
            const self: *@This() = @ptrCast(@alignCast(ctx.?));
            try self.pulled_specs.append(alloc, try alloc.dupe(u8, spec));
            if (std.mem.startsWith(u8, spec, "mlx-community/gemma-4-31B-it-4bit")) {
                const rev = "696d436c404745a59f30e4939a658162b0a9e57f";
                const refs_dir = try std.fmt.allocPrint(alloc, "{s}/models--mlx-community--gemma-4-31B-it-4bit/refs", .{self.sub_prefix});
                const snap_dir = try std.fmt.allocPrint(alloc, "{s}/models--mlx-community--gemma-4-31B-it-4bit/snapshots/{s}", .{ self.sub_prefix, rev });
                const ref_file = try std.fmt.allocPrint(alloc, "{s}/main", .{refs_dir});
                const cfg_file = try std.fmt.allocPrint(alloc, "{s}/config.json", .{snap_dir});
                try self.tmp_dir.createDirPath(io_arg, refs_dir);
                try self.tmp_dir.createDirPath(io_arg, snap_dir);
                try self.tmp_dir.writeFile(io_arg, .{ .sub_path = ref_file, .data = rev ++ "\n" });
                try self.tmp_dir.writeFile(io_arg, .{ .sub_path = cfg_file, .data = "{}" });
            }
            return 0;
        }

        fn fakeExec(ctx: ?*anyopaque, argv: []const []const u8) anyerror!u8 {
            const self: *@This() = @ptrCast(@alignCast(ctx.?));
            self.exec_argv = argv;
            return 0;
        }
    };

    const draft_rev = "eabd648301ce28583cc14757912e5e0f84e152e1";
    const cases = [_]struct { sub: []const u8, chip: []const u8, want_drafter: bool }{
        .{ .sub = "cache-m4", .chip = "Apple M4 Max", .want_drafter = false },
        .{ .sub = "cache-m5", .chip = "Apple M5 Max", .want_drafter = true },
    };
    for (cases) |c| {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        const refs_dir = try std.fmt.allocPrint(a, "{s}/models--z-lab--gemma-4-31B-it-DFlash/refs", .{c.sub});
        const snap_dir = try std.fmt.allocPrint(a, "{s}/models--z-lab--gemma-4-31B-it-DFlash/snapshots/{s}", .{ c.sub, draft_rev });
        try tmp.dir.createDirPath(io, refs_dir);
        try tmp.dir.createDirPath(io, snap_dir);
        try tmp.dir.writeFile(io, .{ .sub_path = try std.fmt.allocPrint(a, "{s}/main", .{refs_dir}), .data = draft_rev ++ "\n" });
        try tmp.dir.writeFile(io, .{ .sub_path = try std.fmt.allocPrint(a, "{s}/config.json", .{snap_dir}), .data = "{}" });

        const cache_dir = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}/{s}", .{ tmp.sub_path, c.sub });
        var st: PullState = .{ .tmp_dir = tmp.dir, .sub_prefix = c.sub };
        var out: std.Io.Writer.Allocating = .init(a);
        var err_out: std.Io.Writer.Allocating = .init(a);
        const rc = try run_cmd.runWithDeps(a, io, &out.writer, &err_out.writer, null, &.{"--serve"}, .{
            .machine = macChip(c.chip, 36, 27),
            .cache_override = cache_dir,
            .exe = "tensorfold-native",
            .pull_ctx = &st,
            .pull_fn = PullState.fakePull,
            .exec_ctx = &st,
            .exec_fn = PullState.fakeExec,
        });
        try std.testing.expectEqual(@as(u8, 0), rc);
        try std.testing.expect(st.exec_argv.len >= 3);
        try std.testing.expect(std.mem.indexOf(u8, st.exec_argv[2], "696d436c404745a59f30e4939a658162b0a9e57f") != null);
        if (c.want_drafter) {
            try std.testing.expect(hasFlag(st.exec_argv, "--drafter"));
        } else {
            try std.testing.expectEqual(@as(usize, 1), st.pulled_specs.items.len);
            try std.testing.expect(!hasFlag(st.exec_argv, "--drafter"));
        }
    }
}

test "run_cmd auto-detects sibling tensorfold-dsv41 and injects hardware auto-fit KV/cache defaults" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "dsv41_ckpt");
    try tmp.dir.writeFile(io, .{ .sub_path = "dsv41_ckpt/config.json", .data = "{\"model_type\":\"deepseek_v41\"}" });
    const model_dir = try tmp.dir.realPathFileAlloc(io, "dsv41_ckpt", a);

    // Spark 128 GiB gets parallel=1, context=32768, prompt-cache-gib=2 automatically.
    var out: std.Io.Writer.Allocating = .init(a);
    var err_out: std.Io.Writer.Allocating = .init(a);
    const rc_spark = try run_cmd.runWithDeps(a, io, &out.writer, &err_out.writer, null, &.{ model_dir, "--serve", "--dry-run", "--json" }, .{
        .machine = gpu(128),
        .exe = "/opt/tensorfold/bin/tensorfold-native",
        .dsv41_exe = "/opt/tensorfold/bin/tensorfold-dsv41",
    });
    try std.testing.expectEqual(@as(u8, 0), rc_spark);
    const parsed_spark = try std.json.parseFromSlice(std.json.Value, a, out.written(), .{});
    const root_spark = parsed_spark.value.object;
    try std.testing.expect(root_spark.get("dsv41_handoff").?.bool);
    const spark_cmd = root_spark.get("command").?.array.items;
    try std.testing.expectEqualStrings("/opt/tensorfold/bin/tensorfold-dsv41", spark_cmd[0].string);
    var spark_argv = try a.alloc([]const u8, spark_cmd.len);
    for (spark_cmd, 0..) |v, idx| spark_argv[idx] = v.string;
    try std.testing.expect(hasArgPair(spark_argv, "--parallel", "1"));
    try std.testing.expect(hasArgPair(spark_argv, "--context", "32768"));
    try std.testing.expect(hasArgPair(spark_argv, "--prompt-cache-gib", "2"));

    // Explicit --context and --parallel override auto-fit defaults while still setting prompt-cache-gib.
    out.clearRetainingCapacity();
    err_out.clearRetainingCapacity();
    const rc_custom = try run_cmd.runWithDeps(a, io, &out.writer, &err_out.writer, null, &.{ model_dir, "--serve", "--context", "65536", "--parallel", "2", "--dry-run", "--json" }, .{
        .machine = mac(256, 224),
        .exe = "/opt/tensorfold/bin/tensorfold-native",
        .dsv41_exe = "/opt/tensorfold/bin/tensorfold-dsv41",
    });
    try std.testing.expectEqual(@as(u8, 0), rc_custom);
    const parsed_custom = try std.json.parseFromSlice(std.json.Value, a, out.written(), .{});
    const custom_cmd = parsed_custom.value.object.get("command").?.array.items;
    var custom_argv = try a.alloc([]const u8, custom_cmd.len);
    for (custom_cmd, 0..) |v, idx| custom_argv[idx] = v.string;
    try std.testing.expect(hasArgPair(custom_argv, "--context", "65536"));
    try std.testing.expect(hasArgPair(custom_argv, "--parallel", "2"));
    try std.testing.expect(hasArgPair(custom_argv, "--prompt-cache-gib", "4"));
}
