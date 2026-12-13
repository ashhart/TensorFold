//! Load-time MXFP8/NVFP4 re-coding of target dense BF16 projections (TF_FLASHNEXT_DENSE_QUANT).
const std = @import("std");
const core = @import("core");
const cuda = @import("cuda");
const dh = @import("cuda_dflash_head.zig");
const projection = @import("cuda_projection.zig");

pub const env_flag: [:0]const u8 = "TF_FLASHNEXT_DENSE_QUANT";

/// How the target's dense projections are held: the setting's accepted words, in order.
pub const Mode = enum { off, mxfp8, nvfp4, mxfp8_attn_nvfp4_ffn };

/// One projection's resident format.
pub const Format = enum { mxfp8, nvfp4 };

/// The part of the layer a projection belongs to.
pub const Class = enum { gdn, qsa, shared_expert };

pub fn parseMode(raw: ?[]const u8) error{InvalidEnvironment}!Mode {
    const idx = try @import("sys").environment.value(u2, env_flag, raw, @backingInt(Mode.off));
    return @fromBackingInt(idx);
}

pub fn modeEnv() error{InvalidEnvironment}!Mode {
    const idx = try @import("sys").environment.read(u2, env_flag, @backingInt(Mode.off));
    return @fromBackingInt(idx);
}

/// The target's layer root; drafters and lm_head never match it.
const layer_root = "language_model.model.layers.";

/// Classify target dense projections (GDN, attention, or shared expert linears).
pub fn classify(prefix: []const u8) ?Class {
    if (!std.mem.startsWith(u8, prefix, layer_root)) return null;
    const rest = prefix[layer_root.len..];
    var at: usize = 0;
    while (at < rest.len and std.ascii.isDigit(rest[at])) at += 1;
    if (at == 0 or at >= rest.len or rest[at] != '.') return null;
    const tail = rest[at..];
    if (std.mem.eql(u8, tail, ".linear_attn") or std.mem.eql(u8, tail, ".linear_attn.out_proj")) return .gdn;
    if (std.mem.eql(u8, tail, ".self_attn") or std.mem.eql(u8, tail, ".self_attn.o_proj")) return .qsa;
    inline for (.{ "gate_proj", "up_proj", "down_proj" }) |name| {
        if (std.mem.eql(u8, tail, ".mlp.shared_expert." ++ name)) return .shared_expert;
    }
    return null;
}

/// The packed lane format a projection of `class` takes under `mode`.
pub fn formatFor(mode: Mode, class: Class) ?Format {
    return switch (mode) {
        .off => null,
        .mxfp8 => .mxfp8,
        .nvfp4 => .nvfp4,
        .mxfp8_attn_nvfp4_ffn => if (class == .shared_expert) .nvfp4 else .mxfp8,
    };
}

/// Smallest shape the lane packs: 64-input stages and 64-row tiles. Anything smaller stays BF16.
pub fn eligible(n: usize, k: usize) bool {
    return n >= 64 and k >= 64 and k % 64 == 0;
}

/// Target format for `prefix` of shape [n, k], or null when left as stored.
pub fn decide(mode: Mode, prefix: []const u8, n: usize, k: usize) ?Format {
    const class = classify(prefix) orelse return null;
    const format = formatFor(mode, class) orelse return null;
    return if (eligible(n, k)) format else null;
}

/// Bytes a [n, k] projection holds on the device as the lane's BF16 tiles.
pub fn bf16Bytes(n: usize, k: usize) usize {
    return cuda.nvfp4.padded(n) * k * 2;
}

/// Bytes a [n, k] projection holds on the device in `format`: codes plus scale tiles, rows padded to 64.
pub fn residentBytes(format: Format, n: usize, k: usize) usize {
    const npad = cuda.nvfp4.padded(n);
    return switch (format) {
        .mxfp8 => npad * k + npad * k / 32,
        .nvfp4 => npad * k / 2 + npad * k / 16,
    };
}

const max_workers: usize = 8;
/// Elements a worker must have before a thread pays for itself.
const grain: usize = 1 << 18;

fn workersFor(n: usize, k: usize) usize {
    const cpus = @min(max_workers, std.Thread.getCpuCount() catch 1);
    return std.math.clamp(n * k / grain, 1, @max(1, @min(cpus, n)));
}

const Job = struct {
    raw: []const u8,
    r0: usize,
    r1: usize,
    k: usize,
    gs: f32 = 1.0,
    codes: []u8 = &.{},
    scales: []u8 = &.{},
    top: f32 = 0.0,
};

fn maxJob(j: *Job) void {
    dh.maxAbsSlice(j.raw, j.r0, j.r1, j.k, &j.top);
}

fn nvfp4Job(j: *Job) void {
    dh.encodeNvfp4Slice(j.raw, j.r0, j.r1, j.k, j.gs, j.codes, j.scales);
}

fn mxfp8Job(j: *Job) void {
    dh.encodeMxfp8Slice(j.raw, j.r0, j.r1, j.k, j.codes, j.scales);
}

/// Run every job once: the rest on threads (inline if a thread will not start), the first on the caller.
fn run(comptime f: fn (*Job) void, jobs: []Job) void {
    var threads: [max_workers]std.Thread = undefined;
    var spawned: usize = 0;
    for (jobs[1..]) |*j| {
        if (std.Thread.spawn(.{}, f, .{j})) |th| {
            threads[spawned] = th;
            spawned += 1;
        } else |_| f(j);
    }
    f(&jobs[0]);
    for (threads[0..spawned]) |th| th.join();
}

fn split(raw: []const u8, n: usize, k: usize, workers: usize, jobs: *[max_workers]Job) []Job {
    const w = std.math.clamp(workers, 1, @min(max_workers, n));
    const chunk = (n + w - 1) / w;
    var count: usize = 0;
    var r0: usize = 0;
    while (r0 < n) : (r0 += chunk) {
        jobs[count] = .{ .raw = raw, .r0 = r0, .r1 = @min(n, r0 + chunk), .k = k };
        count += 1;
    }
    return jobs[0..count];
}

/// Encode BF16 `[n, k]` to MXFP8 across `workers` threads (byte-identical to cuda_dflash_head.encodeMxfp8).
pub fn encodeMxfp8(gpa: std.mem.Allocator, raw_bf16: []const u8, n: usize, k: usize, workers: usize) !dh.Mxfp8Encoded {
    if (n == 0 or k == 0 or k % 64 != 0 or raw_bf16.len != n * k * 2) return error.UnexpectedTensor;
    const codes = try gpa.alloc(u8, n * k);
    errdefer gpa.free(codes);
    const scales = try gpa.alloc(u8, n * (k / 32));
    errdefer gpa.free(scales);
    var storage: [max_workers]Job = undefined;
    const jobs = split(raw_bf16, n, k, workers, &storage);
    // the slice encoders index by absolute row: each job gets the whole buffers and writes only its rows
    for (jobs) |*j| {
        j.codes = codes;
        j.scales = scales;
    }
    run(mxfp8Job, jobs);
    return .{ .codes = codes, .scales = scales };
}

/// Encode BF16 `[n, k]` to NVFP4 across `workers` threads (byte-identical to cuda_dflash_head.encodeNvfp4).
pub fn encodeNvfp4(gpa: std.mem.Allocator, raw_bf16: []const u8, n: usize, k: usize, workers: usize) !dh.Nvfp4Encoded {
    if (n == 0 or k == 0 or k % 64 != 0 or raw_bf16.len != n * k * 2) return error.UnexpectedTensor;
    const codes = try gpa.alloc(u8, n * (k / 2));
    errdefer gpa.free(codes);
    const scales = try gpa.alloc(u8, n * (k / 16));
    errdefer gpa.free(scales);
    var storage: [max_workers]Job = undefined;
    const jobs = split(raw_bf16, n, k, workers, &storage);
    run(maxJob, jobs);
    var top: f32 = 0.0;
    for (jobs) |j| top = @max(top, j.top);
    const gs: f32 = if (top > 0.0 and std.math.isFinite(top)) top / (448.0 * 6.0) else 1.0;
    for (jobs) |*j| {
        j.gs = gs;
        j.codes = codes;
        j.scales = scales;
    }
    run(nvfp4Job, jobs);
    return .{ .codes = codes, .scales = scales, .global_scale = gs };
}

/// What the load re-coded and what it left, for the one startup line.
pub const Tally = struct {
    tensors: u64 = 0,
    from_bytes: u64 = 0,
    to_bytes: u64 = 0,
    kept_tensors: u64 = 0,
    kept_bytes: u64 = 0,
};

var tensors_n = std.atomic.Value(u64).init(0);
var from_n = std.atomic.Value(u64).init(0);
var to_n = std.atomic.Value(u64).init(0);
var kept_n = std.atomic.Value(u64).init(0);
var kept_bytes_n = std.atomic.Value(u64).init(0);
var logged = std.atomic.Value(bool).init(false);

pub fn tally() Tally {
    return .{
        .tensors = tensors_n.load(.monotonic),
        .from_bytes = from_n.load(.monotonic),
        .to_bytes = to_n.load(.monotonic),
        .kept_tensors = kept_n.load(.monotonic),
        .kept_bytes = kept_bytes_n.load(.monotonic),
    };
}

/// Forget the counts and the logged flag (tests; a server reload).
pub fn reset() void {
    for ([_]*std.atomic.Value(u64){ &tensors_n, &from_n, &to_n, &kept_n, &kept_bytes_n }) |c| c.store(0, .monotonic);
    logged.store(false, .monotonic);
}

/// Log what the load re-coded, once; silent under `off` or when nothing matched.
pub fn logOnce() void {
    const mode = modeEnv() catch return;
    if (mode == .off) return;
    const t = tally();
    if (t.tensors + t.kept_tensors == 0) return;
    if (logged.swap(true, .acq_rel)) return;
    const saved = t.from_bytes -| t.to_bytes;
    std.log.info("flashnext: TF_FLASHNEXT_DENSE_QUANT={s} re-coded {d} dense projections: {d} MiB BF16 -> {d} MiB, saved {d} MiB of VRAM; {d} projections ({d} MiB) left BF16 (n < 64 or k not a multiple of 64)", .{ @tagName(mode), t.tensors, t.from_bytes >> 20, t.to_bytes >> 20, saved >> 20, t.kept_tensors, t.kept_bytes >> 20 });
}

const DriverUpload = struct {
    driver: *const cuda.Driver,

    pub fn mxfp8(self: DriverUpload, gpa: std.mem.Allocator, codes: core.safetensors.Tensor, scales: core.safetensors.Tensor) !projection.Projection {
        return projection.mxfp8(gpa, self.driver, codes, scales);
    }

    pub fn nvfp4(self: DriverUpload, gpa: std.mem.Allocator, codes: core.safetensors.Tensor, scales: core.safetensors.Tensor, global_scale: f32) !projection.Projection {
        return projection.nvfp4(gpa, self.driver, codes, scales, global_scale);
    }
};

/// Re-code and upload BF16 `[n, k]` projection `t` under `mode` and `upload`, tallying only after upload.
pub fn recodeWith(mode: Mode, gpa: std.mem.Allocator, prefix: []const u8, t: core.safetensors.Tensor, upload: anytype) !?projection.Projection {
    if (mode == .off or t.rank != 2 or t.dtype != .bf16) return null;
    const class = classify(prefix) orelse return null;
    const format = formatFor(mode, class) orelse return null;
    const n = t.dim(0);
    const k = t.dim(1);
    if (n == 0 or k == 0 or t.bytes.len != n * k * 2) return null;
    if (!eligible(n, k)) {
        _ = kept_n.fetchAdd(1, .monotonic);
        _ = kept_bytes_n.fetchAdd(bf16Bytes(n, k), .monotonic);
        return null;
    }
    const workers = workersFor(n, k);
    var p: projection.Projection = switch (format) {
        .mxfp8 => blk: {
            var enc = try encodeMxfp8(gpa, t.bytes, n, k, workers);
            defer enc.deinit(gpa);
            break :blk try upload.mxfp8(
                gpa,
                .{ .dtype = .f8_e4m3, .rank = 2, .shape = .{ n, k, 1, 1, 1 }, .bytes = enc.codes },
                .{ .dtype = .u8, .rank = 2, .shape = .{ n, k / 32, 1, 1, 1 }, .bytes = enc.scales },
            );
        },
        .nvfp4 => blk: {
            var enc = try encodeNvfp4(gpa, t.bytes, n, k, workers);
            defer enc.deinit(gpa);
            break :blk try upload.nvfp4(
                gpa,
                .{ .dtype = .u8, .rank = 2, .shape = .{ n, k / 2, 1, 1, 1 }, .bytes = enc.codes },
                .{ .dtype = .f8_e4m3, .rank = 2, .shape = .{ n, k / 16, 1, 1, 1 }, .bytes = enc.scales },
                enc.global_scale,
            );
        },
    };
    errdefer p.free();
    _ = tensors_n.fetchAdd(1, .monotonic);
    _ = from_n.fetchAdd(bf16Bytes(n, k), .monotonic);
    _ = to_n.fetchAdd(p.w.len + p.s.len, .monotonic);
    return p;
}

/// Re-code and upload BF16 `[n, k]` projection `t` per TF_FLASHNEXT_DENSE_QUANT, or null to keep as stored.
pub fn recode(gpa: std.mem.Allocator, driver: *const cuda.Driver, prefix: []const u8, t: core.safetensors.Tensor) !?projection.Projection {
    return recodeWith(try modeEnv(), gpa, prefix, t, DriverUpload{ .driver = driver });
}

test {
    _ = @import("cuda_dense_quant_test.zig");
    _ = @import("cuda_dflash_head_test.zig");
}
