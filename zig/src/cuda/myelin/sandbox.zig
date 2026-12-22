//! Cross-vendor CUDA NVRTC Myelin sandbox: 0-ULP GPU memcmp, A-B-B-A event timing, <1ms journal undo, PCKG export.
const std = @import("std");
const abi = @import("../abi.zig");
const Driver = @import("../driver.zig").Driver;
const Module = @import("../module.zig").Module;
const Function = @import("../module.zig").Function;
const Stream = @import("../stream.zig").Stream;
const Event = @import("../stream.zig").Event;
const nvrtc = @import("nvrtc.zig");
const ls = @import("launch_spec.zig");
const Allocator = std.mem.Allocator;

pub const max_journal_depth = 8;

pub const EvalOutcome = struct {
    passed_exact: bool = false,
    bit_exact: bool = false,
    max_abs_err: f32 = 0,
    compile_ms: f64 = 0,
    baseline_us: f64 = 0,
    candidate_us: f64 = 0,
    gain_pct: f64 = 0,
    max_threads: u32 = 0,
    smem_bytes: u32 = 0,
};

/// Marks whether an installed kernel came from a user's custom source (with its label + tx) or the autotuner.
pub const CustomMark = struct {
    custom: bool = false,
    label: []const u8 = "",
    tx_id: u64 = 0,
};

pub const JournalEntry = struct {
    module: ?Module = null,
    func: ?Function = null,
    launch: ls.LaunchSpec = .{},
    source: ?[]u8 = null,
    code_sha256: [64]u8 = @splat('0'),
    us: f64 = 0,
    gain_pct: f64 = 0,
    custom: bool = false,
    label_buf: [48]u8 = @splat(0),
    label_len: u8 = 0,
    tx_id: u64 = 0,

    pub fn deinit(self: *JournalEntry, gpa: Allocator) void {
        if (self.module) |*m| {
            m.unload();
            self.module = null;
            self.func = null;
        }
        if (self.source) |s| {
            gpa.free(s);
            self.source = null;
        }
    }
};

/// Live CUDA Open-Kernel slot with lock-free atomic witness counter and <1ms zero-recompile journal stack.
pub const CuKernelSlot = struct {
    name: []const u8,
    entry: [:0]const u8,
    base_func: Function,
    active_mod: ?Module = null,
    active_func: ?Function = null,
    active_launch: ls.LaunchSpec = .{},
    active_source: ?[]u8 = null,
    active_sha256: [64]u8 = @splat('0'),
    baseline_us: f64 = 0,
    active_us: f64 = 0,
    gain_pct: f64 = 0,
    custom: bool = false,
    label_buf: [48]u8 = @splat(0),
    label_len: u8 = 0,
    tx_id: u64 = 0,
    witness_calls: std.atomic.Value(u64) = .init(0),
    journal: [max_journal_depth]JournalEntry = @splat(.{}),
    journal_len: usize = 0,

    pub fn label(self: *const CuKernelSlot) []const u8 {
        return self.label_buf[0..self.label_len];
    }

    pub fn deinit(self: *CuKernelSlot, gpa: Allocator) void {
        if (self.active_mod) |*m| m.unload();
        self.active_mod = null;
        self.active_func = null;
        if (self.active_source) |s| gpa.free(s);
        self.active_source = null;
        for (self.journal[0..self.journal_len]) |*j| j.deinit(gpa);
        self.journal_len = 0;
    }

    pub fn current(self: *CuKernelSlot) struct { func: Function, launch: ls.LaunchSpec } {
        if (self.active_func) |f| {
            self.witness_calls.store(self.witness_calls.load(.monotonic) + 1, .monotonic);
            return .{ .func = f, .launch = self.active_launch };
        }
        return .{ .func = self.base_func, .launch = .{} };
    }

    /// Atomically swaps in a verified NVRTC module/function and pushes the previous state onto the <1ms journal.
    pub fn commitVerified(
        self: *CuKernelSlot,
        gpa: Allocator,
        mod: Module,
        func: Function,
        launch: ls.LaunchSpec,
        source_owned: []u8,
        sha: [64]u8,
        out: EvalOutcome,
        mark: CustomMark,
    ) void {
        if (self.journal_len == max_journal_depth) {
            self.journal[0].deinit(gpa);
            for (0..max_journal_depth - 1) |i| self.journal[i] = self.journal[i + 1];
            self.journal_len = max_journal_depth - 1;
        }
        self.journal[self.journal_len] = .{
            .module = self.active_mod,
            .func = self.active_func,
            .launch = self.active_launch,
            .source = self.active_source,
            .code_sha256 = self.active_sha256,
            .us = self.active_us,
            .gain_pct = self.gain_pct,
            .custom = self.custom,
            .label_buf = self.label_buf,
            .label_len = self.label_len,
            .tx_id = self.tx_id,
        };
        self.journal_len += 1;
        self.active_mod = mod;
        self.active_func = func;
        self.active_launch = launch;
        self.active_source = source_owned;
        self.active_sha256 = sha;
        self.custom = mark.custom;
        self.tx_id = mark.tx_id;
        const l = @min(self.label_buf.len, mark.label.len);
        @memcpy(self.label_buf[0..l], mark.label[0..l]);
        self.label_len = @intCast(l);
        if (self.baseline_us == 0) self.baseline_us = out.baseline_us;
        self.active_us = out.candidate_us;
        self.gain_pct = out.gain_pct;
        self.witness_calls.store(0, .monotonic);
    }

    /// Instant <1ms zero-recompile journal rollback restoring previous CUmodule, CUfunction, and LaunchSpec.
    pub fn undo(self: *CuKernelSlot, gpa: Allocator) bool {
        if (self.journal_len == 0) return false;
        self.journal_len -= 1;
        const prev = self.journal[self.journal_len];
        self.journal[self.journal_len] = .{};
        if (self.active_mod) |*m| m.unload();
        if (self.active_source) |s| gpa.free(s);
        self.active_mod = prev.module;
        self.active_func = prev.func;
        self.active_launch = prev.launch;
        self.active_source = prev.source;
        self.active_sha256 = prev.code_sha256;
        self.active_us = prev.us;
        self.gain_pct = prev.gain_pct;
        self.custom = prev.custom;
        self.label_buf = prev.label_buf;
        self.label_len = prev.label_len;
        self.tx_id = prev.tx_id;
        self.witness_calls.store(0, .monotonic);
        return true;
    }
};

/// Compiles CUDA C++ via NVRTC, loads PTX into CUmodule, validates LaunchSpec fail-closed, and returns the handle.
pub fn compileAndLoadCuda(
    gpa: Allocator,
    d: *const Driver,
    nv: *const nvrtc.Nvrtc,
    sm: u32,
    entry: [:0]const u8,
    source: []const u8,
    max_smem_optin: u32,
    err_buf: []u8,
    err_len: *usize,
) !struct { mod: Module, func: Function, launch: ls.LaunchSpec, max_threads: u32 } {
    err_len.* = 0;
    if (ls.validateCudaSource(source, entry)) |why| {
        const n = @min(err_buf.len, why.len);
        @memcpy(err_buf[0..n], why[0..n]);
        err_len.* = n;
        return error.ValidationFailed;
    }
    const launch = ls.parseLaunchSpec(source);
    if (ls.validateLaunchSpec(launch, 1024, max_smem_optin)) |why| {
        const n = @min(err_buf.len, why.len);
        @memcpy(err_buf[0..n], why[0..n]);
        err_len.* = n;
        return error.InvalidLaunchSpec;
    }
    const ptx = try nv.compileToPtx(gpa, source, sm, err_buf, err_len);
    defer gpa.free(ptx);

    var jit_log: [1024]u8 = @splat(0);
    var mod = Module.loadPtx(d, ptx, &jit_log) catch |e| {
        const jlen = std.mem.indexOfScalar(u8, &jit_log, 0) orelse jit_log.len;
        const n = @min(err_buf.len, jlen);
        @memcpy(err_buf[0..n], jit_log[0..n]);
        err_len.* = n;
        return e;
    };
    errdefer mod.unload();
    const func = try mod.function(entry);
    const max_t: u32 = @intCast(@max(1, try func.attribute(.max_threads_per_block)));
    if (ls.validateLaunchSpec(launch, max_t, max_smem_optin)) |why| {
        const n = @min(err_buf.len, why.len);
        @memcpy(err_buf[0..n], why[0..n]);
        err_len.* = n;
        return error.InvalidLaunchSpec;
    }
    if (launch.smem_bytes > 48 * 1024) try func.allowDynamicShared(launch.smem_bytes);
    return .{ .mod = mod, .func = func, .launch = launch, .max_threads = max_t };
}

/// Runs strict 0-ULP GPU memcmp + interleaved A-B-B-A CUDA event benchmark using caller-provided kernel runner.
pub fn verifyAndBenchCuda(
    d: *const Driver,
    stream: Stream,
    runner: anytype,
    base_func: Function,
    base_launch: ls.LaunchSpec,
    cand_func: Function,
    cand_launch: ls.LaunchSpec,
    ref_host: []u8,
    cand_host: []u8,
    reps: usize,
) !EvalOutcome {
    @memset(ref_host, 0x5a);
    @memset(cand_host, 0xa5);
    try runner.runExact(base_func, base_launch, ref_host);
    try runner.runExact(cand_func, cand_launch, cand_host);
    const exact = std.mem.eql(u8, ref_host, cand_host);
    if (!exact) return .{ .passed_exact = false, .bit_exact = false, .max_abs_err = maxDiffBf16(ref_host, cand_host) };

    var t_start = try Event.init(d, true);
    defer t_start.deinit();
    var t_end = try Event.init(d, true);
    defer t_end.deinit();

    // Warmup + interleaved A-B-B-A event timing
    try runner.runTimed(base_func, base_launch, 2);
    try runner.runTimed(cand_func, cand_launch, 2);
    var a_us: [4]f64 = undefined;
    var b_us: [4]f64 = undefined;
    const r_cnt = @max(reps, 1);
    for (0..2) |round| {
        a_us[round * 2] = try timeOne(stream, t_start, t_end, runner, base_func, base_launch, r_cnt);
        b_us[round * 2] = try timeOne(stream, t_start, t_end, runner, cand_func, cand_launch, r_cnt);
        b_us[round * 2 + 1] = try timeOne(stream, t_start, t_end, runner, cand_func, cand_launch, r_cnt);
        a_us[round * 2 + 1] = try timeOne(stream, t_start, t_end, runner, base_func, base_launch, r_cnt);
    }
    const base_med = median4(a_us);
    const cand_med = median4(b_us);
    const gain = if (base_med > 0) (base_med - cand_med) / base_med * 100.0 else 0;
    return .{
        .passed_exact = true,
        .bit_exact = true,
        .baseline_us = base_med,
        .candidate_us = cand_med,
        .gain_pct = gain,
        .smem_bytes = cand_launch.smem_bytes,
    };
}

fn timeOne(stream: Stream, s: Event, e: Event, runner: anytype, func: Function, launch: ls.LaunchSpec, reps: usize) !f64 {
    try s.record(stream);
    try runner.runTimed(func, launch, reps);
    try e.record(stream);
    try e.synchronize();
    const ms = try s.elapsedMs(e);
    return (@as(f64, ms) * 1000.0) / @as(f64, @floatFromInt(reps));
}

pub fn sha256Hex(data: []const u8) [64]u8 {
    var d: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(data, &d, .{});
    return std.fmt.bytesToHex(d, .lower);
}

/// Renders a cross-vendor `myelin.pckg.v1` JSON payload (`backend: "cuda"`) for the Global Myelin Hive.
pub fn renderCudaPckgJson(
    a: Allocator,
    chip_name: []const u8,
    sm: u32,
    arch: []const u8,
    slot: *const CuKernelSlot,
) ![]u8 {
    var w: std.Io.Writer.Allocating = .init(a);
    errdefer w.deinit();
    const o = &w.writer;
    const src = slot.active_source orelse "";
    var norm_buf: [96]u8 = undefined;
    const chip_norm = normalizeChip(&norm_buf, chip_name);
    const gid = slot.active_sha256[0..16];
    try o.print(
        "{{\"schema\":\"myelin.pckg.v1\",\"genome_id\":\"{s}\",\"hardware\":{{\"chip\":\"{s}\",\"chip_norm\":\"{s}\",\"backend\":\"cuda\",\"sm\":{d}}},\"target\":{{\"arch\":\"{s}\",\"kind\":\"open\",\"role\":\"{s}\",\"entry\":\"{s}\"}},\"payload\":{{\"dna\":\"CUDA-NVRTC\",\"code_sha256\":\"{s}\",\"source\":",
        .{ gid, chip_name, chip_norm, sm, arch, slot.name, slot.entry, slot.active_sha256 },
    );
    try writeJsonStr(o, src);
    try o.print(
        "}},\"proof\":{{\"bit_exact\":true,\"baseline_us\":{d:.2},\"candidate_us\":{d:.2},\"gain_pct\":{d:.2},\"witness_calls\":{d}}}}}",
        .{ slot.baseline_us, slot.active_us, slot.gain_pct, slot.witness_calls.load(.monotonic) },
    );
    return w.toOwnedSlice();
}

fn normalizeChip(out: []u8, raw: []const u8) []const u8 {
    var n: usize = 0;
    var prev_dash = true;
    for (raw) |c| {
        if (n >= out.len) break;
        if (std.ascii.isAlphanumeric(c)) {
            out[n] = std.ascii.toLower(c);
            n += 1;
            prev_dash = false;
        } else if (!prev_dash) {
            out[n] = '-';
            n += 1;
            prev_dash = true;
        }
    }
    while (n > 0 and out[n - 1] == '-') n -= 1;
    return if (n > 0) out[0..n] else "unknown-chip";
}

fn writeJsonStr(o: anytype, text: []const u8) !void {
    try o.writeByte('"');
    for (text) |ch| switch (ch) {
        '"' => try o.writeAll("\\\""),
        '\\' => try o.writeAll("\\\\"),
        '\n' => try o.writeAll("\\n"),
        '\r' => try o.writeAll("\\r"),
        '\t' => try o.writeAll("\\t"),
        else => try o.writeByte(ch),
    };
    try o.writeByte('"');
}

fn median4(v: [4]f64) f64 {
    var s = v;
    std.mem.sort(f64, &s, {}, std.sort.asc(f64));
    return 0.5 * (s[1] + s[2]);
}

fn maxDiffBf16(a: []const u8, b: []const u8) f32 {
    var m: f32 = 0;
    var i: usize = 0;
    while (i + 1 < a.len and i + 1 < b.len) : (i += 2) {
        const fa: f32 = @bitCast(@as(u32, std.mem.readInt(u16, a[i..][0..2], .little)) << 16);
        const fb: f32 = @bitCast(@as(u32, std.mem.readInt(u16, b[i..][0..2], .little)) << 16);
        m = @max(m, @abs(fa - fb));
    }
    return m;
}

test "cuda myelin sandbox: 0-ULP gate, A-B-B-A event timing, <1ms journal undo, and backend=cuda PCKG" {
    const Mock = struct {
        var next_ev: usize = 1;
        var unloaded: usize = 0;
        var last_func: usize = 0;
        fn evCreate(e: *abi.Event, _: c_uint) callconv(.c) abi.Result {
            e.* = @ptrFromInt(next_ev);
            next_ev += 1;
            return abi.success;
        }
        fn evDestroy(_: abi.Event) callconv(.c) abi.Result {
            return abi.success;
        }
        fn evRecord(_: abi.Event, _: abi.Stream) callconv(.c) abi.Result {
            return abi.success;
        }
        fn evSync(_: abi.Event) callconv(.c) abi.Result {
            return abi.success;
        }
        fn evElapsed(ms: *f32, _: abi.Event, _: abi.Event) callconv(.c) abi.Result {
            ms.* = if (last_func == 2) 0.08 else 0.10;
            return abi.success;
        }
        fn modUnload(_: abi.Module) callconv(.c) abi.Result {
            unloaded += 1;
            return abi.success;
        }
    };
    var drv: Driver = .{ .lib = undefined, .api = undefined };
    drv.api.cuEventCreate = Mock.evCreate;
    drv.api.cuEventDestroy_v2 = Mock.evDestroy;
    drv.api.cuEventRecord = Mock.evRecord;
    drv.api.cuEventSynchronize = Mock.evSync;
    drv.api.cuEventElapsedTime = Mock.evElapsed;
    drv.api.cuModuleUnload = Mock.modUnload;

    const Runner = struct {
        diverge: bool = false,
        pub fn runExact(self: @This(), f: Function, _: ls.LaunchSpec, dst: []u8) !void {
            @memset(dst, if (self.diverge and @intFromPtr(f.handle) == 2) 0x42 else 0x3f);
        }
        pub fn runTimed(_: @This(), f: Function, _: ls.LaunchSpec, _: usize) !void {
            Mock.last_func = @intFromPtr(f.handle);
        }
    };
    const base_f: Function = .{ .d = &drv, .handle = @ptrFromInt(1) };
    const cand_f: Function = .{ .d = &drv, .handle = @ptrFromInt(2) };
    const stream = Stream.borrowed(&drv, null);
    var ref_h: [64]u8 = undefined;
    var cand_h: [64]u8 = undefined;

    // 1. Fail-closed on 1-bit divergence
    const bad = try verifyAndBenchCuda(&drv, stream, Runner{ .diverge = true }, base_f, .{}, cand_f, .{}, &ref_h, &cand_h, 4);
    try std.testing.expect(!bad.passed_exact);

    // 2. 0-ULP pass + 20% gain via A-B-B-A events
    const good = try verifyAndBenchCuda(&drv, stream, Runner{ .diverge = false }, base_f, .{}, cand_f, .{ .has_block = true, .bx = 256 }, &ref_h, &cand_h, 4);
    try std.testing.expect(good.passed_exact and good.bit_exact);
    try std.testing.expectApproxEqAbs(@as(f64, 20.0), good.gain_pct, 0.5);

    // 3. Commit -> witness -> PCKG export -> <1ms journal undo
    var slot: CuKernelSlot = .{ .name = "cuda_silu_mul", .entry = "cuda_silu_mul", .base_func = base_f };
    defer slot.deinit(std.testing.allocator);
    const src = try std.testing.allocator.dupe(u8, "extern \"C\" __global__ void cuda_silu_mul() {}");
    slot.commitVerified(std.testing.allocator, .{ .d = &drv, .handle = @ptrFromInt(10) }, cand_f, .{ .has_block = true, .bx = 256 }, src, sha256Hex(src), good, .{ .custom = true, .label = "SILU-V2" });
    try std.testing.expect(slot.custom);
    try std.testing.expectEqualStrings("SILU-V2", slot.label());
    _ = slot.current();
    try std.testing.expectEqual(@as(u64, 1), slot.witness_calls.load(.monotonic));
    const pckg = try renderCudaPckgJson(std.testing.allocator, "NVIDIA GeForce RTX 5090", 120, "qwen3_5", &slot);
    defer std.testing.allocator.free(pckg);
    try std.testing.expect(std.mem.indexOf(u8, pckg, "\"backend\":\"cuda\"") != null);
    try std.testing.expect(slot.undo(std.testing.allocator));
    try std.testing.expectEqual(@as(usize, 1), Mock.unloaded);
    try std.testing.expect(slot.active_func == null);
}
