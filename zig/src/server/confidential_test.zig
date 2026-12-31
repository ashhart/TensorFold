//! --confidential: the flag, the flags and variables it refuses, and refusals that never show a value.
const std = @import("std");
const builtin = @import("builtin");
const cli = @import("cli.zig");
const confidential = @import("confidential.zig");
const t = std.testing;

fn parse(a: std.mem.Allocator, argv: []const []const u8) !cli.Args {
    var u: cli.Usage = .{};
    return cli.parse(a, argv, &u) catch |e| {
        std.debug.print("{s}\n", .{u.message});
        return e;
    };
}

test "confidential: off by default, and a plain start with HOME, PATH and HF_* set is not refused" {
    if (builtin.os.tag == .windows) return error.SkipZigTest; // the Windows build refuses --confidential itself
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var env: std.process.Environ.Map = .init(a);
    try env.put("TENSORFOLD_REQUEST_LOG", "/tmp/log");
    try env.put("LD_LIBRARY_PATH", "/tmp/loader");
    try t.expect(!(try parse(a, &.{"m"})).confidential);
    try t.expectEqual(@as(?[]const u8, null), try confidential.refusal(a, try parse(a, &.{"m"}), &env));
    var clean: std.process.Environ.Map = .init(a);
    for ([_][]const u8{ "HOME", "PATH", "TMPDIR", "HF_HUB_CACHE", "HF_HUB_OFFLINE", "HF_HOME" }) |name| try clean.put(name, "x");
    const on = try parse(a, &.{ "m", "--confidential", "--dashboard", "--prompt-cache-gib", "0" });
    try t.expect(on.confidential);
    try t.expectEqual(@as(?[]const u8, null), try confidential.refusal(a, on, &clean));
}

test "confidential mode: engine open keeps no prompt prefix or checkpoint state" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const plain = try cli.request(a, "d", "t", .{ .prompt_cache_gib = 4, .checkpoint_slots = 3 });
    try t.expectEqual(@as(?f64, 4), plain.prompt_cache_gib);
    try t.expectEqual(@as(?i64, 3), plain.keep);
    const on = try cli.request(a, "d", "t", .{ .confidential = true, .prompt_cache_gib = 4, .checkpoint_slots = 3 });
    try t.expectEqual(@as(?f64, 0), on.prompt_cache_gib);
    try t.expectEqual(@as(?i64, null), on.keep);
}

test "confidential: each flag that keeps or sends request content names itself" {
    if (builtin.os.tag == .windows) return error.SkipZigTest; // the Windows build refuses --confidential itself
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var env: std.process.Environ.Map = .init(a);
    const cases = [_]struct { flag: []const u8, argv: []const []const u8 }{
        .{ .flag = "--record", .argv = &.{ "--record", "/tmp/rows" } },
        .{ .flag = "--prompt-cache-gib", .argv = &.{ "--prompt-cache-gib", "2" } },
        .{ .flag = "--prompt-cache-disk or --learn-conversations", .argv = &.{ "--prompt-cache-disk", "/tmp/kept" } },
        .{ .flag = "--prompt-cache-disk or --learn-conversations", .argv = &.{"--learn-conversations"} },
        .{ .flag = "--learn", .argv = &.{"--learn"} },
        .{ .flag = "--learn", .argv = &.{ "--learn-dir", "/tmp/kept" } },
        .{ .flag = "--recall", .argv = &.{"--recall"} },
        .{ .flag = "--recall", .argv = &.{ "--recall-dir", "/tmp/recall" } },
        .{ .flag = "--slide", .argv = &.{"--slide"} },
        .{ .flag = "--slide", .argv = &.{ "--slide-graph", "/tmp/graph" } },
        .{ .flag = "--compact-memory", .argv = &.{ "--compact-memory", "/tmp/notes" } },
        .{ .flag = "--precog-dir", .argv = &.{ "--precog-dir", "/tmp/pckv" } },
        .{ .flag = "--cortheon", .argv = &.{"--cortheon"} },
        .{ .flag = "--vision-urls", .argv = &.{ "--vision", "--vision-urls" } },
        .{ .flag = "--vision-pdf", .argv = &.{ "--vision", "--vision-pdf" } },
        .{ .flag = "--manage-voices", .argv = &.{"--manage-voices"} },
        .{ .flag = "--vision", .argv = &.{"--vision"} },
    };
    for (cases) |c| {
        const args = try parse(a, try std.mem.concat(a, []const u8, &.{ &.{ "m", "--confidential" }, c.argv }));
        try t.expectEqualStrings(c.flag, confidential.kept(args).?);
        const why = (try confidential.refusal(a, args, &env)).?;
        try t.expect(std.mem.indexOf(u8, why, c.flag) != null);
    }
    // GPU-only flags use direct Args here: this native host build does not serve all of them.
    try t.expectEqualStrings("--checkpoint-slots", confidential.kept(.{ .confidential = true, .checkpoint_slots = 1 }).?);
    try t.expectEqualStrings("--horizon-kv", confidential.kept(.{ .confidential = true, .horizon_kv = "/tmp/horizon" }).?);
    try t.expectEqualStrings("--fsr-route-trace", confidential.kept(.{ .confidential = true, .fsr_trace = "/tmp/trace" }).?);
    // security: workspaces, media jobs and the remote prefill links keep or send request content as well
    const sent = [_]struct { []const u8, cli.Args }{
        .{ "--workspace or --workspace-state", .{ .confidential = true, .workspace = "/tmp/workspace" } },
        .{ "--workspace or --workspace-state", .{ .confidential = true, .workspace_state = "/tmp/workspace-state" } },
        .{ "--media-jobs-dir", .{ .confidential = true, .media_jobs_dir = "/tmp/jobs" } },
        .{ "--session-dir", .{ .confidential = true, .session_dir = "/tmp/sessions" } },
        .{ "--prefill-from or --mcdma-link", .{ .confidential = true, .remote_prefill = .{ .url = "http://127.0.0.1:9" } } },
        .{ "--prefill-from or --mcdma-link", .{ .confidential = true, .remote_prefill = .{ .link = "en7" } } },
        .{ "--mcdma-produce", .{ .confidential = true, .remote_prefill = .{ .produce = "en7" } } },
        .{ "--myelin", .{ .confidential = true, .myelin = true } },
        .{ "--myelin-day0", .{ .confidential = true, .myelin_day0 = true } },
        .{ "--myelin-cache-dir", .{ .confidential = true, .myelin_cache_dir = "/tmp/myelin-cache" } },
        .{ "--allow-myelin-install", .{ .confidential = true, .allow_myelin_install = true } },
    };
    for (sent) |c| {
        try t.expectEqualStrings(c[0], confidential.kept(c[1]).?);
        try t.expect(std.mem.indexOf(u8, (try confidential.refusal(a, c[1], &env)).?, c[0]) != null);
    }
}

test "confidential: every TensorFold and loader variable set is named, sorted, and its value never shown" {
    if (builtin.os.tag == .windows) return error.SkipZigTest; // the Windows build refuses --confidential itself
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var env: std.process.Environ.Map = .init(a);
    try env.put("HOME", "/tmp/home");
    try env.put("TF_TIMING", "secret-value-1");
    try env.put("TENSORFOLD_REQUEST_LOG", "secret-value-2");
    try env.put("MCDMA_RPC_LIBRARY", "secret-value-3");
    try env.put("DYLD_INSERT_LIBRARIES", "secret-value-4");
    try env.put("LD_LIBRARY_PATH", "secret-value-5");
    try env.put("HF_HUB_CACHE", "/tmp/hub");
    const why = (try confidential.refusal(a, try parse(a, &.{ "m", "--confidential" }), &env)).?;
    try t.expect(std.mem.endsWith(u8, why, "unset DYLD_INSERT_LIBRARIES, LD_LIBRARY_PATH, MCDMA_RPC_LIBRARY, TENSORFOLD_REQUEST_LOG, TF_TIMING"));
    try t.expect(std.mem.indexOf(u8, why, "secret-value") == null);
    for ([_][]const u8{
        "FZ_X",            "GLM_X",      "XPU_DUMP", "TF_NCCL_LIB",    "DYLD_LIBRARY_PATH", "DYLD_FALLBACK_LIBRARY_PATH", "DYLD_FRAMEWORK_PATH", "DYLD_INSERT_LIBRARIES",
        "LD_LIBRARY_PATH", "LD_PRELOAD", "LD_AUDIT", "LD_ORIGIN_PATH", "LD_HWCAP_MASK",     "LD_BIND_NOW",                "GLIBC_TUNABLES",
    }) |name| for ([_][]const u8{ "v", "" }) |value| {
        var one: std.process.Environ.Map = .init(a);
        try one.put(name, value);
        const named = try confidential.settings(a, &one);
        try t.expectEqual(@as(usize, 1), named.len);
        try t.expectEqualStrings(name, named[0]);
    };
}

test "confidential: accelerator plugin and kernel paths refuse empty values too" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const names = [_][]const u8{
        "NCCL_TUNER_PLUGIN", "NCCL_PROFILER_PLUGIN",    "NCCL_NET_PLUGIN",         "NCCL_COLLNET_PLUGIN",       "NCCL_EXAMPLE_PLUGIN",          "NCCL_NET_LIBRARY",
        "ZE_DRIVERS",        "ZE_LIBRARY_PATH",         "ROCBLAS_TENSILE_LIBRARY", "HIPBLASLT_TENSILE_LIBRARY", "HIPBLASLT_EXTOP_LIBRARY_PATH", "MIOPEN_DEVICE_LIB_PATH",
        "MIOPEN_COMPILER",   "MIOPEN_CUSTOM_CACHE_DIR", "MIOPEN_KERNELS_PATH",     "MIOPEN_CACHE_DIR",          "MIOPEN_GCN_ASM_PATH",
    };
    for (names) |name| for ([_][]const u8{ "v", "" }) |value| {
        var one: std.process.Environ.Map = .init(a);
        try one.put(name, value);
        const named = try confidential.settings(a, &one);
        try t.expectEqual(@as(usize, 1), named.len);
        try t.expectEqualStrings(name, named[0]);
    };
}

test "confidential: a credential the engine reads for an opt-in feature is named, and its value never shown" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var one: std.process.Environ.Map = .init(a);
    try one.put("BRAVE_SEARCH_API_KEY", "bsk-planted-value");
    const named = try confidential.settings(a, &one); // main: an empty list, so the key stays in the process
    try t.expectEqual(@as(usize, 1), named.len);
    try t.expectEqualStrings("BRAVE_SEARCH_API_KEY", named[0]);
}

test "confidential: tuning controls and MIOpen performance databases stay allowed" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var allowed: std.process.Environ.Map = .init(a);
    for ([_][]const u8{ "NCCL_ALGO", "NCCL_PROTO", "NCCL_COMM_ID", "ZE_AFFINITY_MASK", "ROCBLAS_LAYER", "HIPBLASLT_LOG_LEVEL", "HIPBLASLT_TUNING_FILE", "MIOPEN_SYSTEM_DB_PATH", "MIOPEN_USER_DB_PATH" }) |name| try allowed.put(name, "v");
    try t.expectEqual(@as(usize, 0), (try confidential.settings(a, &allowed)).len);
}

const TestOps = struct {
    const Failure = enum { none, status, core, dump, lock_limit, lock_unsupported, swap_unreadable };
    const encrypted: confidential.SwapUsage = .{ .total = 1 << 30, .avail = 1 << 29, .used = 1 << 29, .pagesize = 16384, .encrypted = 1 };
    var swap: confidential.SwapUsage = encrypted;
    var swap_reads: u8 = 0;
    var status: []const u8 = "Name:\ttest\nTracerPid:\t0\n";
    var second_status: ?[]const u8 = null;
    var status_reads: u8 = 0;
    var failure: Failure = .none;
    var step: u8 = 0;

    fn reset() void {
        status = "Name:\ttest\nTracerPid:\t0\n";
        second_status = null;
        status_reads = 0;
        failure = .none;
        step = 0;
        swap = encrypted;
        swap_reads = 0;
    }

    fn afterStatus() u8 {
        return if (comptime builtin.os.tag == .linux) 1 else 0;
    }

    fn afterAll() u8 {
        return afterStatus() + 3;
    }

    pub fn tracerStatus(buf: []u8) ![]const u8 {
        const second = status_reads != 0;
        if (!second and step != 0) return error.WrongOrder;
        if (second and step != afterStatus() + 2) return error.WrongOrder;
        status_reads += 1;
        if (!second) step = 1;
        if (failure == .status) return error.TracerStatusUnavailable;
        const current = if (second) second_status orelse status else status;
        if (current.len > buf.len) return error.TracerStatusUnavailable;
        @memcpy(buf[0..current.len], current);
        return buf[0..current.len];
    }

    pub fn coreLimit() !void {
        if (step != afterStatus()) return error.WrongOrder;
        step += 1;
        if (failure == .core) return error.InjectedCoreLimit;
        if (second_status != null) return;
        return confidential.native_ops.coreLimit();
    }

    pub fn noDump() !void {
        if (step != afterStatus() + 1) return error.WrongOrder;
        step += 1;
        if (failure == .dump) return error.Undumpable;
        if (second_status != null) return;
        return confidential.native_ops.noDump();
    }

    pub fn denyAttach() !void {
        if (step != afterStatus() + 1) return error.WrongOrder;
        step += 1;
        if (failure == .dump) return error.DenyAttach;
        return confidential.native_ops.denyAttach();
    }

    /// Read after debugger denial, in place of memory locking: macOS only.
    pub fn swapUsage() !confidential.SwapUsage {
        if (step != afterStatus() + 2) return error.WrongOrder;
        step += 1;
        swap_reads += 1;
        if (failure == .swap_unreadable) return error.SwapUnreadable;
        return swap;
    }

    pub fn lockMemory() !void {
        if (comptime builtin.os.tag.isDarwin()) return error.UnsupportedOperation; // as Darwin's own: no mlockall
        if (step != afterStatus() + 2) return error.WrongOrder;
        step += 1;
        if (failure == .lock_limit) return error.LockedMemoryLimitExceeded;
        if (failure == .lock_unsupported) return error.UnsupportedOperation;
    }
};

test "confidential: no core dumps, dumpability hardening and memory locking happen in order" {
    if (builtin.os.tag == .windows) return error.SkipZigTest;
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var env: std.process.Environ.Map = .init(a);
    TestOps.reset();
    defer TestOps.reset();
    try t.expectEqual(@as(?[]const u8, null), try confidential.enforceWith(a, .{ .confidential = true }, &env, TestOps));
    const after = try std.posix.getrlimit(.CORE);
    try t.expect(after.cur == 0 and after.max == 0);
    if (builtin.os.tag == .linux) try t.expectEqual(@as(usize, 0), std.os.linux.prctl(@backingInt(std.os.linux.PR.GET_DUMPABLE), 0, 0, 0, 0));
    try t.expectEqual(TestOps.afterAll(), TestOps.step);
}

test "confidential: an existing tracer refuses startup before dumpability or memory locking" {
    if (builtin.os.tag != .linux) return error.SkipZigTest;
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var env: std.process.Environ.Map = .init(a);
    TestOps.reset();
    TestOps.status = "Name:\ttest\nTracerPid:\t4321\n";
    const why = (try confidential.enforceWith(a, .{ .confidential = true }, &env, TestOps)).?;
    try t.expect(std.mem.indexOf(u8, why, "existing tracer") != null);
    try t.expect(std.mem.indexOf(u8, why, "TracerPid") != null);
    try t.expectEqual(@as(u8, 1), TestOps.step);
}

test "confidential: a tracer on the second read refuses before memory locking" {
    if (builtin.os.tag != .linux) return error.SkipZigTest;
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var env: std.process.Environ.Map = .init(a);
    TestOps.reset();
    TestOps.second_status = "Name:\ttest\nTracerPid:\t42\n";
    const why = try confidential.enforceWith(a, .{ .confidential = true }, &env, TestOps);
    try t.expect(why != null);
    try t.expect(std.mem.indexOf(u8, why.?, "existing tracer") != null);
    try t.expectEqual(@as(u8, 2), TestOps.status_reads);
    try t.expectEqual(TestOps.afterStatus() + 2, TestOps.step);
}

test "confidential: unknown tracer state and memory-lock failure are clear refusals" {
    if (builtin.os.tag != .linux) return error.SkipZigTest;
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var env: std.process.Environ.Map = .init(a);
    TestOps.reset();
    TestOps.status = "Name:\ttest\n";
    const invalid = (try confidential.enforceWith(a, .{ .confidential = true }, &env, TestOps)).?;
    try t.expect(std.mem.indexOf(u8, invalid, "invalid TracerPid") != null);
    try t.expectEqual(@as(u8, 1), TestOps.step);
    TestOps.reset();
    TestOps.failure = .status;
    const unreadable = (try confidential.enforceWith(a, .{ .confidential = true }, &env, TestOps)).?;
    try t.expect(std.mem.indexOf(u8, unreadable, "could not read /proc/self/status") != null);
    try t.expectEqual(@as(u8, 1), TestOps.step);
    TestOps.reset();
    TestOps.failure = .lock_limit;
    const limited = (try confidential.enforceWith(a, .{ .confidential = true }, &env, TestOps)).?;
    try t.expect(std.mem.indexOf(u8, limited, "RLIMIT_MEMLOCK") != null);
    try t.expectEqual(TestOps.afterAll(), TestOps.step);
    TestOps.reset();
    TestOps.failure = .lock_unsupported;
    const unsupported = (try confidential.enforceWith(a, .{ .confidential = true }, &env, TestOps)).?;
    try t.expect(std.mem.indexOf(u8, unsupported, "cannot lock process memory") != null);
    try t.expectEqual(TestOps.afterAll(), TestOps.step);
}

test "confidential: core-limit and dumpability failures stop before memory locking" {
    if (builtin.os.tag != .linux) return error.SkipZigTest;
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var env: std.process.Environ.Map = .init(a);
    TestOps.reset();
    TestOps.failure = .core;
    const core = (try confidential.enforceWith(a, .{ .confidential = true }, &env, TestOps)).?;
    try t.expect(std.mem.indexOf(u8, core, "RLIMIT_CORE") != null);
    try t.expectEqual(@as(u8, 2), TestOps.step);
    TestOps.reset();
    TestOps.failure = .dump;
    const dump = (try confidential.enforceWith(a, .{ .confidential = true }, &env, TestOps)).?;
    try t.expect(std.mem.indexOf(u8, dump, "non-dumpable") != null);
    try t.expectEqual(@as(u8, 3), TestOps.step);
}

test "confidential: non-confidential startup does no process hardening" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var env: std.process.Environ.Map = .init(a);
    TestOps.reset();
    try t.expectEqual(@as(?[]const u8, null), try confidential.enforceWith(a, .{}, &env, TestOps));
    try t.expectEqual(@as(u8, 0), TestOps.step);
}

test "confidential: TracerPid parsing is exact and fails closed" {
    try t.expectEqual(@as(u32, 0), try confidential.tracerPid("Name:\ttest\nTracerPid:\t0\n"));
    try t.expectEqual(@as(u32, 1234), try confidential.tracerPid("TracerPid: 1234\r\n"));
    for ([_][]const u8{ "", "Name:\ttest\n", "TracerPid:\n", "TracerPid:x\n", "TracerPid:0 junk\n", "TracerPid:4294967296\n", "TracerPid:0\nTracerPid:1\n" }) |status| {
        try t.expectError(error.TracerStatusInvalid, confidential.tracerPid(status));
    }
}

test "confidential: the GPU drivers' dump, injection and capture variables are refused" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const names = [_][]const u8{ "CUDA_ENABLE_COREDUMP_ON_EXCEPTION", "CUDA_ENABLE_USER_TRIGGERED_COREDUMP", "CUDA_COREDUMP_FILE", "CUDA_INJECTION64_PATH", "MTL_CAPTURE_ENABLED", "METAL_CAPTURE_ENABLED", "MTL_DEBUG_LAYER", "METAL_DEVICE_WRAPPER_TYPE", "MTL_SHADER_VALIDATION" };
    for (names) |name| {
        var one: std.process.Environ.Map = .init(a);
        try one.put(name, "1");
        try t.expectEqual(@as(usize, 1), (try confidential.settings(a, &one)).len);
    }
    var allowed: std.process.Environ.Map = .init(a);
    for ([_][]const u8{ "CUDA_VISIBLE_DEVICES", "CUDA_HOME", "MTL_HUD_ENABLED" }) |name| try allowed.put(name, "0");
    try t.expectEqual(@as(usize, 0), (try confidential.settings(a, &allowed)).len);
}

/// An engine nothing may reach: the refusal comes before serve.run uses it.
const Untouched = struct {
    fn engine(u: *Untouched) @import("engine_api").Engine {
        return .{ .ctx = u, .vtable = &.{ .info = info, .submit = submit, .cancel = cancel, .status = status, .memory = memory } };
    }
    fn info(_: *anyopaque) @import("engine_api").Info {
        @panic("serve.run reached the engine");
    }
    fn submit(_: *anyopaque, _: @import("engine_api").Id, _: *const @import("engine_api").Request, _: @import("engine_api").Sink) @import("engine_api").SubmitError!void {
        @panic("serve.run reached the engine");
    }
    fn cancel(_: *anyopaque, _: @import("engine_api").Id) void {}
    fn status(_: *anyopaque, _: *@import("engine_api").Status, _: []u32) void {}
    fn memory(_: *anyopaque, _: bool) ?@import("engine_api").Memory {
        return null;
    }
    fn close(_: *anyopaque) void {
        @panic("serve.run closed the engine");
    }
};

test "confidential: the shared serving path refuses too, before it listens or touches the engine" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    var env: std.process.Environ.Map = .init(arena.allocator());
    try env.put("TENSORFOLD_REQUEST_LOG", "/tmp/never");
    var engine: Untouched = .{};
    var text: @import("drain_test.zig").TestText = .{};
    const setup: @import("serve.zig").Setup = .{ .engine = engine.engine(), .text = text.text(), .served = "m", .environ = &env, .stop = .{ .ctx = &engine, .close = Untouched.close } };
    try t.expectEqual(@as(u8, 2), @import("serve.zig").run(t.allocator, t.io, .{ .confidential = true, .port = 0 }, setup));
    try t.expectEqual(@as(?[]const u8, null), try confidential.enforce(arena.allocator(), .{}, &env));
}

test "confidential: more than one rank and the two-Mac link are refused, and so is image input; one rank starts" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    // as parsed where the build serves them: --tp and --speed-up are flags of some engines only
    try t.expectEqualStrings("--tp", confidential.kept(.{ .confidential = true, .tp = 2, .tp_given = true }).?);
    try t.expectEqualStrings("--speed-up", confidential.kept(.{ .confidential = true, .speed_up = "/tmp/link.json" }).?);
    try t.expectEqual(@as(?[]const u8, null), confidential.kept(.{ .confidential = true, .tp = 1, .tp_given = true }));
    if (builtin.os.tag == .windows) return; // the Windows build refuses --confidential itself
    try t.expectEqualStrings("--vision", confidential.kept(try parse(a, &.{ "m", "--confidential", "--vision" })).?);
}

extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
extern "c" fn unsetenv(name: [*:0]const u8) c_int;

test "confidential: a prefill variable's value is shown without the flag, and never with it" {
    if (builtin.os.tag == .windows) return error.SkipZigTest;
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    try t.expectEqual(@as(c_int, 0), setenv("TENSORFOLD_PREFILL_POLICY", "secret-value", 1));
    defer _ = unsetenv("TENSORFOLD_PREFILL_POLICY");
    var u: cli.Usage = .{};
    try t.expectError(error.Usage, cli.parse(a, &.{"m"}, &u));
    try t.expect(std.mem.indexOf(u8, u.message, "secret-value") != null); // the control: the plain start's diagnostic
    var env: std.process.Environ.Map = .init(a);
    try env.put("TENSORFOLD_PREFILL_POLICY", "secret-value");
    const why = (try confidential.refusal(a, try parse(a, &.{ "m", "--confidential" }), &env)).?;
    try t.expect(std.mem.indexOf(u8, why, "TENSORFOLD_PREFILL_POLICY") != null);
    try t.expect(std.mem.indexOf(u8, why, "secret-value") == null);
}

test "confidential: the shared path refuses before a bad key file or a bad settings value can answer first" {
    if (builtin.os.tag == .windows) return error.SkipZigTest;
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    var env: std.process.Environ.Map = .init(arena.allocator());
    try env.put("TENSORFOLD_REQUEST_LOG", "/tmp/never");
    var engine: Untouched = .{};
    var text: @import("drain_test.zig").TestText = .{};
    const setup: @import("serve.zig").Setup = .{ .engine = engine.engine(), .text = text.text(), .served = "m", .environ = &env, .stop = .{ .ctx = &engine, .close = Untouched.close } };
    const missing = "/nonexistent/tensorfold-confidential-test/key";
    // the control: without the flag, the key file answers 1 before anything listens
    try t.expectEqual(@as(u8, 1), @import("serve.zig").run(t.allocator, t.io, .{ .api_key_file = missing, .port = 0 }, setup));
    try t.expectEqual(@as(u8, 2), @import("serve.zig").run(t.allocator, t.io, .{ .confidential = true, .api_key_file = missing, .port = 0 }, setup));
    try t.expectEqual(@as(c_int, 0), setenv("TF_DSV41_TOOL_GRAMMAR", "secret-value", 1));
    defer _ = unsetenv("TF_DSV41_TOOL_GRAMMAR");
    try t.expectEqual(@as(u8, 1), @import("serve.zig").run(t.allocator, t.io, .{ .port = 0 }, setup));
    try t.expectEqual(@as(u8, 2), @import("serve.zig").run(t.allocator, t.io, .{ .confidential = true, .port = 0 }, setup));
}

test "confidential: GEMMA_DRAFT_TRACE, which logs content by presence, is refused set to 1 or empty" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    for ([_][]const u8{ "1", "" }) |v| {
        var env: std.process.Environ.Map = .init(a);
        try env.put("GEMMA_DRAFT_TRACE", v);
        // the control: without the flag it is the engine's own setting
        try t.expectEqual(@as(?[]const u8, null), try confidential.refusal(a, .{}, &env));
        const why = (try confidential.refusal(a, .{ .confidential = true }, &env)).?;
        try t.expect(std.mem.endsWith(u8, why, "unset GEMMA_DRAFT_TRACE"));
    }
}

const swap_message = "--confidential needs encrypted swap on macOS; vm.swapusage reports it off or unreadable";

test "confidential: on macOS encrypted swap stands in for memory locking, read after debugger denial" {
    if (!builtin.os.tag.isDarwin()) return error.SkipZigTest;
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var env: std.process.Environ.Map = .init(a);
    TestOps.reset();
    defer TestOps.reset();
    try t.expectEqual(@as(?[]const u8, null), try confidential.enforceWith(a, .{ .confidential = true }, &env, TestOps));
    try t.expectEqual(@as(u8, 1), TestOps.swap_reads);
    try t.expectEqual(TestOps.afterAll(), TestOps.step);
}

test "confidential: on macOS unencrypted or unreadable swap refuses startup with the fixed message" {
    if (!builtin.os.tag.isDarwin()) return error.SkipZigTest;
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var env: std.process.Environ.Map = .init(a);
    defer TestOps.reset();
    TestOps.reset();
    TestOps.swap.encrypted = 0;
    try t.expectEqualStrings(swap_message, (try confidential.enforceWith(a, .{ .confidential = true }, &env, TestOps)).?);
    try t.expectEqual(TestOps.afterAll(), TestOps.step);
    TestOps.reset();
    TestOps.failure = .swap_unreadable;
    try t.expectEqualStrings(swap_message, (try confidential.enforceWith(a, .{ .confidential = true }, &env, TestOps)).?);
    try t.expectEqual(@as(u8, 1), TestOps.swap_reads);
}

test "confidential: this Mac's vm.swapusage reads through sysctlbyname" {
    if (!builtin.os.tag.isDarwin()) return error.SkipZigTest;
    const usage = try confidential.native_ops.swapUsage();
    try t.expect(usage.pagesize > 0);
}

test "spill age storage flags: the default is accepted and an explicit override names the age flag" {
    for ([_]f64{ 0, 0.5, 1, 8 }) |days| {
        const flag = confidential.kept(.{ .spill_max_age_days = days }) orelse return error.TestExpectedEqual;
        try std.testing.expectEqualStrings("--spill-max-age", flag);
    }
    try std.testing.expectEqual(@as(?[]const u8, null), confidential.kept(.{}));
    try std.testing.expectEqual(@as(?[]const u8, null), confidential.kept(.{ .spill_max_age_days = 7 }));
}

test "confidential: DeepSeek's start-up inputs given as flags start with no TF_* variable, and the variables stay refused (#10687)" {
    if (builtin.os.tag == .windows) return error.SkipZigTest;
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const sys = @import("sys");
    const names = [_][:0]const u8{ "TF_DSV41_ASSETS", "TF_DSV41_ENGRAM_DIR", "TF_EXPERIMENTAL" };
    var saved: [names.len]?[:0]u8 = undefined;
    for (names, &saved) |name, *s| s.* = if (sys.getenv(name)) |v| try a.dupeSentinel(u8, v, 0) else null;
    defer for (names, saved) |name, s| {
        _ = if (s) |v| sys.env.setenv(name, v, 1) else sys.env.unsetenv(name);
    };
    const on = try parse(a, &.{ "m", "--confidential", "--dsv41-assets", "/srv/assets", "--dsv41-engram-dir", "/srv/engram", "--experimental", "deepseek", "--prompt-cache-gib", "0" });
    try t.expectEqualStrings("/srv/assets", on.dsv41_assets.?);
    try t.expectEqualStrings("deepseek", sys.getenv("TF_EXPERIMENTAL").?);
    // the start-up environment is what --confidential reads: the flags' settings are not in it
    var env: std.process.Environ.Map = .init(a);
    try env.put("PATH", "/bin");
    try t.expectEqual(@as(?[]const u8, null), try confidential.refusal(a, on, &env));
    try env.put("TF_DSV41_ASSETS", "/srv/assets");
    try t.expect(try confidential.refusal(a, on, &env) != null);
    var u: cli.Usage = .{};
    try t.expectError(error.Usage, cli.parse(a, &.{ "m", "--experimental", "glm" }, &u));
}

test "confidential: the launcher's DeepSeek handoff starts from --experimental alone, and a caller's TF_* variable stays refused" {
    if (builtin.os.tag == .windows) return error.SkipZigTest;
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const sys = @import("sys");
    const handoff = @import("checkpoint_cli").dsv41_handoff;
    const saved = if (sys.getenv("TF_EXPERIMENTAL")) |v| try a.dupeSentinel(u8, v, 0) else null;
    defer _ = if (saved) |v| sys.env.setenv("TF_EXPERIMENTAL", v, 1) else sys.env.unsetenv("TF_EXPERIMENTAL");
    const on = try parse(a, &.{ "m", "--confidential", "--experimental", "deepseek", "--prompt-cache-gib", "0" });
    var env: std.process.Environ.Map = .init(a);
    try env.put("PATH", "/bin");
    // the child parses the same argv, so what it refuses is what the handoff put in its environment
    const child = try handoff.buildHandoffEnv(a, &env, on.experimental != null);
    try t.expectEqual(@as(?[]const u8, null), try confidential.refusal(a, on, &child.environ_map));
    try env.put("TF_EXPERIMENTAL", "deepseek");
    const named = try handoff.buildHandoffEnv(a, &env, on.experimental != null);
    try t.expect(std.mem.indexOf(u8, (try confidential.refusal(a, on, &named.environ_map)).?, "TF_EXPERIMENTAL") != null);
}

test "confidential: the engine is told, so DeepSeek opens one rank when neither --tp nor --rank is given (#10687)" {
    if (builtin.os.tag == .windows) return error.SkipZigTest;
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const o = try cli.request(a, "d", "deepseek_v41", try parse(a, &.{ "m", "--confidential", "--prompt-cache-gib", "0" }));
    try t.expect(o.confidential and !o.given.tp and !o.given.rank);
    try t.expectEqual(@as(u32, 1), o.tp);
    // the control: without the flag the engine keeps its own default
    try t.expect(!(try cli.request(a, "d", "deepseek_v41", try parse(a, &.{"m"}))).confidential);
}

test "confidential: --tp 2 is admitted only with --encrypt-link and a rank secret" {
    const ok: cli.Args = .{ .confidential = true, .tp = 2, .tp_given = true, .encrypt_link = true, .rank_secret = true };
    try std.testing.expectEqual(@as(?[]const u8, null), confidential.kept(ok));
    var args = ok;
    args.encrypt_link = false;
    try std.testing.expectEqualStrings("--tp", confidential.kept(args).?);
    args = ok;
    args.rank_secret = false;
    try std.testing.expectEqualStrings("--tp", confidential.kept(args).?);
    args = ok;
    args.tp = 3;
    try std.testing.expectEqualStrings("--tp", confidential.kept(args).?);
    // every other refusal stays
    args = ok;
    args.record = "/tmp/x";
    try std.testing.expectEqualStrings("--record", confidential.kept(args).?);
    args = ok;
    args.speed_up = "/tmp/link.json";
    try std.testing.expectEqualStrings("--speed-up", confidential.kept(args).?);
}
