//! `tensorfold doctor --golden10`: the fit, a snapshot proof and this run's measures as one hashed local receipt.
const std = @import("std");
const builtin = @import("builtin");
const g10 = @import("doctor_golden10.zig");
const snapshot = @import("doctor_snapshot.zig");
const fit_cmd = @import("fit_recommend_cmd.zig");
const Machine = @import("sys").machine.Machine;
const Allocator = std.mem.Allocator;
const Sha256 = std.crypto.hash.sha2.Sha256;

pub const schema = "tensorfold.doctor.golden10/1";
const head = "{\"schema\":\"" ++ schema ++ "\",\"body_sha256\":\"";
const middle = "\",\"body\":";

/// A figure this process measured, or `not_measured` without a value: nothing in a receipt is estimated.
pub const Measure = struct {
    status: []const u8,
    value: ?u64 = null,
    unit: []const u8,
};

fn measured(value: u64, unit: []const u8) Measure {
    return .{ .status = "measured", .value = value, .unit = unit };
}

fn notMeasured(unit: []const u8) Measure {
    return .{ .status = "not_measured", .unit = unit };
}

/// The machine's facts as read; no path, host name or user name is kept.
pub const Hardware = struct {
    device_class: g10.DeviceClass,
    backend: []const u8,
    chip: []const u8,
    memory_bytes: ?u64,
    gpu_limit_bytes: ?u64,
    devices: u32,
    unified_memory: bool,
    model_cache_free_bytes: ?u64,
};

pub const Measures = struct {
    probe_to_report: Measure,
    peak_rss: Measure,
    energy: Measure = .{ .status = "not_measured", .unit = "joules" },
};

/// The first-run readiness record: serve does not write one yet, so it is reported unmeasured.
pub const Readiness = struct {
    status: []const u8 = "not_measured",
    reason: []const u8 = "serve does not record cold-boot-to-ready, load result or resume exactness yet",
};

pub const Body = struct {
    hardware: Hardware,
    golden10: []const g10.Row,
    summary: g10.Summary,
    experimental: []const g10.Row,
    snapshot: ?snapshot.Proof,
    measures: Measures,
    readiness: Readiness = .{},
};

/// The engine's view of `mc`, and whether the memory it prices against was read at all.
pub fn hostOf(mc: *const Machine, disk_free: ?u64) g10.Host {
    const hw = fit_cmd.hardwareProfileFromMachine(mc);
    const discrete = mc.backend == .cuda and !mc.unified;
    return .{ .hw = hw, .class = g10.classOf(hw), .memory_known = g10.memoryKnown(discrete, mc.memory, mc.gpu_limit), .disk_free_bytes = disk_free };
}

pub fn hardwareOf(mc: *const Machine, host: g10.Host) Hardware {
    return .{
        .device_class = host.class,
        .backend = @tagName(host.hw.backend),
        .chip = mc.chip(),
        .memory_bytes = if (mc.memory > 0) mc.memory else null,
        .gpu_limit_bytes = if (mc.gpu_limit > 0) mc.gpu_limit else null,
        .devices = host.hw.device_count,
        .unified_memory = host.hw.is_unified_memory,
        .model_cache_free_bytes = host.disk_free_bytes,
    };
}

/// This process's peak resident set from getrusage (KiB on Linux, bytes on macOS); elsewhere not measured.
pub fn peakRss() Measure {
    switch (builtin.os.tag) {
        .linux, .macos => {
            const u = std.posix.getrusage(std.posix.rusage.SELF);
            const raw: u64 = @intCast(@max(0, u.maxrss));
            return measured(if (builtin.os.tag == .linux) raw * 1024 else raw, "bytes");
        },
        else => return notMeasured("bytes"),
    }
}

pub fn elapsed(started_ns: i96, now_ns: i96) Measure {
    if (now_ns < started_ns) return notMeasured("nanoseconds");
    return measured(@intCast(@min(now_ns - started_ns, std.math.maxInt(u64))), "nanoseconds");
}

/// The receipt: schema, the SHA-256 of the body's exact bytes, then those bytes; `check` re-derives the hash.
pub fn encodeAlloc(a: Allocator, body: Body) Allocator.Error![]u8 {
    const text = try std.json.Stringify.valueAlloc(a, body, .{});
    defer a.free(text);
    var digest: [32]u8 = undefined;
    Sha256.hash(text, &digest, .{});
    return std.fmt.allocPrint(a, "{s}{s}{s}{s}}}\n", .{ head, &std.fmt.bytesToHex(digest, .lower), middle, text });
}

pub const CheckError = error{ NotAReceipt, BodyHashMismatch, BadBody, OutOfMemory };

/// The body's SHA-256 when `doc` is a receipt whose body still hashes to its recorded digest.
pub fn check(a: Allocator, doc: []const u8) CheckError![32]u8 {
    if (!std.mem.startsWith(u8, doc, head)) return error.NotAReceipt;
    const rest = doc[head.len..];
    if (rest.len < 64 + middle.len + 2 or !std.mem.startsWith(u8, rest[64..], middle)) return error.NotAReceipt;
    const tail = std.mem.trimEnd(u8, rest[64 + middle.len ..], "\n");
    if (tail.len < 2 or tail[tail.len - 1] != '}') return error.NotAReceipt;
    const body = tail[0 .. tail.len - 1];
    var want: [32]u8 = undefined;
    _ = std.fmt.hexToBytes(&want, rest[0..64]) catch return error.NotAReceipt;
    var got: [32]u8 = undefined;
    Sha256.hash(body, &got, .{});
    if (!std.mem.eql(u8, &want, &got)) return error.BodyHashMismatch;
    const parsed = std.json.parseFromSlice(std.json.Value, a, body, .{}) catch |e| switch (e) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return error.BadBody,
    };
    defer parsed.deinit();
    if (parsed.value != .object) return error.BadBody;
    return got;
}

pub const Request = struct {
    json: bool = false,
    receipt_path: ?[]const u8 = null,
    snapshot_path: ?[]const u8 = null,
};

/// Judges the table on `mc`, proves the snapshot if one is named, then prints and optionally writes the receipt.
pub fn run(a: Allocator, io: std.Io, out: *std.Io.Writer, err: *std.Io.Writer, req: Request, mc: *const Machine, disk_free: ?u64, started_ns: i96) !u8 {
    const host = hostOf(mc, disk_free);
    const golden = g10.judgeTable(host);
    const others = try g10.judgeExperimental(a, host);
    defer a.free(others);
    const proof: ?snapshot.Proof = if (req.snapshot_path) |p| try snapshot.proveFile(a, a, io, p) else null;
    const body: Body = .{
        .hardware = hardwareOf(mc, host),
        .golden10 = &golden,
        .summary = g10.summarize(&golden),
        .experimental = others,
        .snapshot = proof,
        .measures = .{ .probe_to_report = elapsed(started_ns, std.Io.Clock.awake.now(io).toNanoseconds()), .peak_rss = peakRss() },
    };
    const doc = try encodeAlloc(a, body);
    defer a.free(doc);
    if (req.receipt_path) |path| {
        var file = std.Io.Dir.cwd().createFile(io, path, .{ .exclusive = true }) catch |e| {
            try err.print("tensorfold doctor: cannot create receipt '{s}' (an existing file is never overwritten): {s}\n", .{ path, @errorName(e) });
            return 1;
        };
        defer file.close(io);
        try file.writeStreamingAll(io, doc);
    }
    if (req.json) {
        try out.writeAll(doc);
    } else {
        try g10.writeHuman(out, host, mc.chip(), &golden, others);
        if (proof) |p| try snapshot.writeHuman(out, p);
        if (req.receipt_path) |path| try out.print("Receipt: {s} (body sha256 {s})\n", .{ path, doc[head.len..][0..64] });
    }
    return if (proof) |p| (if (p.exact()) 0 else 1) else 0;
}

/// `tensorfold doctor --check-receipt FILE`: 0 when the body still hashes to its digest, 1 otherwise.
pub fn runCheck(a: Allocator, io: std.Io, out: *std.Io.Writer, err: *std.Io.Writer, path: []const u8) !u8 {
    const doc = std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(16 << 20)) catch |e| {
        try err.print("tensorfold doctor: cannot read receipt '{s}': {s}\n", .{ path, @errorName(e) });
        return 1;
    };
    defer a.free(doc);
    const digest = check(a, doc) catch |e| {
        if (e == error.OutOfMemory) return e;
        try err.print("tensorfold doctor: receipt '{s}' FAILED: {s}\n", .{ path, @errorName(e) });
        return 1;
    };
    try out.print("receipt ok: body sha256 {s}\n", .{&std.fmt.bytesToHex(digest, .lower)});
    return 0;
}
