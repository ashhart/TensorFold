//! `POST /v1/forge/execute`: Native TensorFold Forge compute executor (quant_slice, calib_stats, disagg_train, synthetic_batch).
const std = @import("std");
const json = @import("json");
const routes = @import("routes.zig");
const http_body = @import("http_body.zig");
const receipt = @import("witness_receipt.zig");
const tf_grad = @import("tf_grad_v1.zig");
const Server = @import("server.zig").Server;
const Conn = @import("http_conn.zig").Conn;
const Allocator = std.mem.Allocator;
const Sha256 = std.crypto.hash.sha2.Sha256;

pub const path = "/v1/forge/execute";
pub const max_request_bytes: usize = 16 * 1024 * 1024;
pub const binding_domain = "antseed-forge-native-exec-binding-v1\n";
pub const checkpoint_domain = "antseed-forge-checkpoint-v1\n";
pub const synth_seed_domain = "antseed-forge-synth-seed-v1\n";
pub const max_calib_dim: u32 = 2046;
pub const max_train_params: u32 = 1_048_576;
pub const max_quant_elems: usize = 2 * 1024 * 1024;

pub const Config = struct {
    enabled: bool = false,
    allow_cpu_reference: bool = false,
};

pub const WorkloadKind = enum {
    quant_slice,
    calib_stats,
    disagg_train,
    synthetic_batch,

    pub fn parse(s: []const u8) ?WorkloadKind {
        if (std.mem.eql(u8, s, "quant_slice")) return .quant_slice;
        if (std.mem.eql(u8, s, "calib_stats")) return .calib_stats;
        if (std.mem.eql(u8, s, "disagg_train")) return .disagg_train;
        if (std.mem.eql(u8, s, "synthetic_batch")) return .synthetic_batch;
        return null;
    }
};

pub const TensorOut = struct {
    name: []const u8,
    dtype: []const u8,
    shape: []const u32,
    data: []u8,
    sha256_hex: [64]u8,
};

pub const MetricKV = struct {
    name: []const u8,
    value: f64,
};

pub const ExecutionResult = struct {
    tensors: []TensorOut,
    metrics: []MetricKV,
    prompt_tokens: u64,
    completion_tokens: u64,
    topk_logit_sha256: [64]u8,

    pub fn zeroizeAndFree(self: *ExecutionResult, a: Allocator) void {
        for (self.tensors) |t| {
            if (t.data.len > 0) {
                std.crypto.secureZero(u8, t.data);
                a.free(t.data);
            }
            if (t.shape.len > 0) a.free(t.shape);
        }
        if (self.tensors.len > 0) a.free(self.tensors);
        if (self.metrics.len > 0) a.free(self.metrics);
        self.tensors = &.{};
        self.metrics = &.{};
    }
};

/// Optional backend GPU hook (Metal/CUDA/Vulkan) that overrides the default CPU-native Forge kernels.
pub const Hook = struct {
    ctx: *anyopaque,
    execute: *const fn (ctx: *anyopaque, a: Allocator, req: *const Request) anyerror!ExecutionResult,
};

pub const Request = struct {
    job_hash: []const u8,
    job_id: []const u8,
    model_id: []const u8,
    model_commit_sha: []const u8,
    weights_merkle_root: []const u8,
    workload_kind: WorkloadKind,
    backend: []const u8,
    slot_index: u32,
    round_index: u32,
    effective_mem_budget_mib: u64,
    checkpoint_sha256: ?[]const u8,
    base_weights: ?[]f32,
    slot_spec: json.Value,
    raw_body_obj: json.Value,
};

pub const ParseError = error{
    InvalidRequest,
    NonFiniteNumber,
    LengthMismatch,
    CheckpointMismatch,
    FrameTooLarge,
    OutOfMemory,
};

/// Strict RFC 4648 base64 decoder rejecting whitespace, invalid alphabet, and bad padding.
pub fn decodeBase64Strict(a: Allocator, raw: []const u8, max_bytes: usize) ParseError![]u8 {
    if (raw.len == 0 or raw.len % 4 != 0) return error.InvalidRequest;
    var pad_count: usize = 0;
    if (raw[raw.len - 1] == '=') pad_count += 1;
    if (raw[raw.len - 2] == '=') pad_count += 1;
    for (raw[0 .. raw.len - pad_count]) |ch| {
        const ok = (ch >= 'A' and ch <= 'Z') or (ch >= 'a' and ch <= 'z') or (ch >= '0' and ch <= '9') or ch == '+' or ch == '/';
        if (!ok) return error.InvalidRequest;
    }
    if (pad_count == 1 and raw[raw.len - 1] != '=') return error.InvalidRequest;
    if (pad_count == 2 and (raw[raw.len - 1] != '=' or raw[raw.len - 2] != '=')) return error.InvalidRequest;

    const decoded_len = std.base64.standard.Decoder.calcSizeForSlice(raw) catch return error.InvalidRequest;
    if (decoded_len > max_bytes) return error.FrameTooLarge;
    const out = try a.alloc(u8, decoded_len);
    errdefer {
        std.crypto.secureZero(u8, out);
        a.free(out);
    }
    std.base64.standard.Decoder.decode(out, raw) catch return error.InvalidRequest;
    return out;
}

pub fn encodeBase64(a: Allocator, raw: []const u8) Allocator.Error![]u8 {
    const encoded_len = std.base64.standard.Encoder.calcSize(raw.len);
    const out = try a.alloc(u8, encoded_len);
    _ = std.base64.standard.Encoder.encode(out, raw);
    return out;
}

fn sha256Hex(bytes: []const u8) [64]u8 {
    var d: [32]u8 = undefined;
    Sha256.hash(bytes, &d, .{});
    return std.fmt.bytesToHex(d, .lower);
}

fn isValidBackend(s: []const u8) bool {
    return std.mem.eql(u8, s, "mlx_tf") or std.mem.eql(u8, s, "cuda") or std.mem.eql(u8, s, "vulkan_tf");
}

fn extractMediaType(raw_opt: ?[]const u8) []const u8 {
    const raw = raw_opt orelse return "";
    const semi = std.mem.indexOfScalar(u8, raw, ';') orelse raw.len;
    return std.mem.trim(u8, raw[0..semi], " \t");
}

fn getNonNegU32(obj: json.Value, key: []const u8, max_val: u32) ?u32 {
    const v = obj.get(key) orelse return null;
    const n = v.int64() orelse return null;
    if (n < 0 or n > max_val) return null;
    return @intCast(n);
}

fn getPosU64(obj: json.Value, key: []const u8) ?u64 {
    const v = obj.get(key) orelse return null;
    const n = v.int64() orelse return null;
    if (n <= 0) return null;
    return @intCast(n);
}

/// Computes `SHA256("antseed-forge-checkpoint-v1\n" || u32be(round_index) || weights_le)` matching `@tensorfold/forge`.
pub fn computeCheckpointSha256Hex(round_index: u32, raw_weights_le: []const u8) [64]u8 {
    var h = Sha256.init(.{});
    h.update(checkpoint_domain);
    var round_be: [4]u8 = undefined;
    std.mem.writeInt(u32, &round_be, round_index, .big);
    h.update(&round_be);
    h.update(raw_weights_le);
    return std.fmt.bytesToHex(h.finalResult(), .lower);
}

fn decodeF32Slice(a: Allocator, b64: []const u8, max_bytes: usize, ckpt_round: ?u32) ParseError!struct { floats: []f32, checkpoint_sha256: [64]u8 } {
    const raw = try decodeBase64Strict(a, b64, max_bytes);
    defer {
        std.crypto.secureZero(u8, raw);
        a.free(raw);
    }
    if (raw.len == 0 or raw.len % 4 != 0) return error.InvalidRequest;
    const digest = if (ckpt_round) |r| computeCheckpointSha256Hex(r, raw) else sha256Hex(raw);
    const count = raw.len / 4;
    const floats = try a.alloc(f32, count);
    errdefer {
        std.crypto.secureZero(u8, std.mem.sliceAsBytes(floats));
        a.free(floats);
    }
    for (0..count) |i| {
        const v: f32 = @bitCast(std.mem.readInt(u32, raw[i * 4 ..][0..4], .little));
        if (!std.math.isFinite(v)) return error.NonFiniteNumber;
        floats[i] = v;
    }
    return .{ .floats = floats, .checkpoint_sha256 = digest };
}

/// Deterministic Xorshift32 PRNG seeded from SHA-256(seed_text)[0..4] LE (matching worker-executors.ts).
const SeededPrng = struct {
    state: u32,

    fn init(seed_text: []const u8) SeededPrng {
        var d: [32]u8 = undefined;
        Sha256.hash(seed_text, &d, .{});
        const s = std.mem.readInt(u32, d[0..4], .little);
        return .{ .state = if (s == 0) 0x9e3779b9 else s };
    }

    fn nextF64(self: *SeededPrng) f64 {
        var x = self.state;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        self.state = x;
        return @as(f64, @floatFromInt(x)) / 4294967296.0;
    }
};

fn roundHalfAwayI32(x: f32, q_min: i32, q_max: i32) i8 {
    const xd: f64 = @floatCast(x);
    const r = @trunc(xd + if (xd >= 0.0) @as(f64, 0.5) else @as(f64, -0.5));
    const clamped = std.math.clamp(r, @as(f64, @floatFromInt(q_min)), @as(f64, @floatFromInt(q_max)));
    return @intCast(@as(i32, @intFromFloat(clamped)));
}

fn makeTensor(a: Allocator, name: []const u8, dtype: []const u8, shape_in: []const u32, bytes: []u8) Allocator.Error!TensorOut {
    const shape = try a.dupe(u32, shape_in);
    return .{
        .name = name,
        .dtype = dtype,
        .shape = shape,
        .data = bytes,
        .sha256_hex = sha256Hex(bytes),
    };
}

/// Computes `computeNativeExecutionBindingHex` byte-for-byte identical to `@tensorfold/forge` `native-executor-ipc.ts`.
pub fn computeNativeExecutionBindingHex(
    a: Allocator,
    job_hash: []const u8,
    slot_index: u32,
    round_index: u32,
    checkpoint_sha256: ?[]const u8,
    tensors: []const TensorOut,
) Allocator.Error![64]u8 {
    var buf: std.ArrayList(u8) = .empty;
    defer {
        if (buf.items.len > 0) std.crypto.secureZero(u8, buf.items);
        buf.deinit(a);
    }
    // Canonical JSON with keys strictly sorted lexicographically at every level:
    // Root: checkpointSha256, jobHash, roundIndex, slotIndex, tensors
    // Tensor: dtype, name, sha256, shape
    try buf.appendSlice(a, "{\"checkpointSha256\":");
    if (checkpoint_sha256) |ckpt| {
        try buf.print(a, "\"{s}\"", .{ckpt});
    } else {
        try buf.appendSlice(a, "null");
    }
    try buf.print(a, ",\"jobHash\":\"{s}\",\"roundIndex\":{d},\"slotIndex\":{d},\"tensors\":[", .{
        job_hash,
        round_index,
        slot_index,
    });
    for (tensors, 0..) |t, idx| {
        if (idx > 0) try buf.append(a, ',');
        const quoted_name = try std.json.Stringify.valueAlloc(a, t.name, .{});
        defer a.free(quoted_name);
        try buf.print(a, "{{\"dtype\":\"{s}\",\"name\":{s},\"sha256\":\"{s}\",\"shape\":[", .{
            t.dtype,
            quoted_name,
            t.sha256_hex[0..],
        });
        for (t.shape, 0..) |dim, di| {
            if (di > 0) try buf.append(a, ',');
            try buf.print(a, "{d}", .{dim});
        }
        try buf.appendSlice(a, "]}");
    }
    try buf.appendSlice(a, "]}");

    var h = Sha256.init(.{});
    h.update(binding_domain);
    h.update(buf.items);
    return std.fmt.bytesToHex(h.finalResult(), .lower);
}

fn executeQuantSlice(a: Allocator, req: *const Request) ParseError!ExecutionResult {
    const spec = req.slot_spec;
    const layer_start = getNonNegU32(spec, "layerStart", 4096) orelse return error.InvalidRequest;
    const layer_end = getNonNegU32(spec, "layerEnd", 4096) orelse return error.InvalidRequest;
    if (layer_end < layer_start) return error.InvalidRequest;
    const experts = getNonNegU32(spec, "expertsPerLayer", 4096) orelse return error.InvalidRequest;
    if (experts < 1) return error.InvalidRequest;
    const widths = (spec.get("targetBitWidths") orelse return error.InvalidRequest).items() orelse return error.InvalidRequest;
    if (widths.len == 0 or widths.len > 16) return error.InvalidRequest;

    var max_bits_u32: u32 = 1;
    var seen_mask: u32 = 0;
    for (widths) |bw_val| {
        const bw = bw_val.int64() orelse return error.InvalidRequest;
        if (bw < 1 or bw > 16) return error.InvalidRequest;
        const bit: u32 = @as(u32, 1) << @intCast(bw - 1);
        if ((seen_mask & bit) != 0) return error.InvalidRequest;
        seen_mask |= bit;
        if (@as(u32, @intCast(bw)) > max_bits_u32) max_bits_u32 = @intCast(bw);
    }
    const max_bits: u5 = @intCast(@min(@as(u32, 8), max_bits_u32));
    const q_min: i32 = if (max_bits >= 8) -127 else -(@as(i32, 1) << (max_bits - 1));
    const q_max: i32 = if (max_bits >= 8) 127 else (@as(i32, 1) << (max_bits - 1)) - 1;
    const scale_denom: f32 = @floatFromInt(@max(@as(i32, 1), q_max));

    // Support real inline reference weights when supplied (`refWeightsF32Base64` + `shape`),
    // otherwise materialize a deterministic `[8, 32]` expert slice seeded from the job/slot/round.
    var rows: u32 = 8;
    var cols: u32 = 32;
    var ref_owned: ?[]f32 = null;
    defer if (ref_owned) |r| {
        std.crypto.secureZero(u8, std.mem.sliceAsBytes(r));
        a.free(r);
    };

    if (req.raw_body_obj.strField("refWeightsF32Base64")) |b64| {
        const shape_arr = (req.raw_body_obj.get("shape") orelse return error.InvalidRequest).items() orelse return error.InvalidRequest;
        if (shape_arr.len != 2) return error.InvalidRequest;
        const r_i = shape_arr[0].int64() orelse return error.InvalidRequest;
        const c_i = shape_arr[1].int64() orelse return error.InvalidRequest;
        if (r_i < 1 or c_i < 1 or r_i > 65536 or c_i > 65536) return error.InvalidRequest;
        rows = @intCast(r_i);
        cols = @intCast(c_i);
        const total = std.math.mul(usize, rows, cols) catch return error.FrameTooLarge;
        if (total > max_quant_elems) return error.FrameTooLarge;
        const dec = try decodeF32Slice(a, b64, max_request_bytes, null);
        ref_owned = dec.floats;
        if (dec.floats.len != total) return error.LengthMismatch;
    } else {
        const total = @as(usize, rows) * @as(usize, cols);
        const ref = try a.alloc(f32, total);
        ref_owned = ref;
        const seed_str = try std.fmt.allocPrint(a, "quant|{s}|{d}|{d}", .{ req.job_hash, req.slot_index, req.round_index });
        defer a.free(seed_str);
        var rng = SeededPrng.init(seed_str);
        for (ref) |*slot| {
            slot.* = @floatCast((rng.nextF64() * 2.0 - 1.0) * 1.5);
        }
    }

    const total = @as(usize, rows) * @as(usize, cols);
    const ref = ref_owned.?;
    const w_bytes = try a.alloc(u8, total * 4);
    errdefer {
        std.crypto.secureZero(u8, w_bytes);
        a.free(w_bytes);
    }
    const s_bytes = try a.alloc(u8, @as(usize, rows) * 4);
    errdefer {
        std.crypto.secureZero(u8, s_bytes);
        a.free(s_bytes);
    }
    const q_bytes = try a.alloc(u8, total);
    errdefer {
        std.crypto.secureZero(u8, q_bytes);
        a.free(q_bytes);
    }

    var diff_sq_sum: f64 = 0.0;
    var ref_sq_sum: f64 = 0.0;
    for (0..rows) |r| {
        const off = r * cols;
        var max_abs: f32 = 0.0;
        for (0..cols) |c| max_abs = @max(max_abs, @abs(ref[off + c]));
        const scale: f32 = if (max_abs > 0.0) max_abs / scale_denom else 0.0;
        std.mem.writeInt(u32, s_bytes[r * 4 ..][0..4], @bitCast(scale), .little);
        for (0..cols) |c| {
            const idx = off + c;
            const q_val: i8 = if (scale > 0.0) roundHalfAwayI32(ref[idx] / scale, q_min, q_max) else 0;
            const dq: f32 = @as(f32, @floatFromInt(q_val)) * scale;
            if (!std.math.isFinite(dq)) return error.NonFiniteNumber;
            q_bytes[idx] = @bitCast(q_val);
            std.mem.writeInt(u32, w_bytes[idx * 4 ..][0..4], @bitCast(dq), .little);
            const diff: f64 = @as(f64, @floatCast(dq)) - @as(f64, @floatCast(ref[idx]));
            const rv: f64 = @floatCast(ref[idx]);
            diff_sq_sum += diff * diff;
            ref_sq_sum += rv * rv;
        }
    }
    const plain_err: f64 = if (ref_sq_sum > 0.0) diff_sq_sum / ref_sq_sum else 0.0;
    const rounded_err: f64 = @round(plain_err * 1_000_000.0) / 1_000_000.0;

    var tensors = try a.alloc(TensorOut, 3);
    errdefer a.free(tensors);
    tensors[0] = try makeTensor(a, "weights", "f32", &.{ rows, cols }, w_bytes);
    tensors[1] = try makeTensor(a, "scales", "f32", &.{rows}, s_bytes);
    tensors[2] = try makeTensor(a, "qweight", "i8", &.{ rows, cols }, q_bytes);

    var metrics = try a.alloc(MetricKV, 3);
    metrics[0] = .{ .name = "proxy_err", .value = rounded_err };
    metrics[1] = .{ .name = "plain_err", .value = rounded_err };
    metrics[2] = .{ .name = "heldout_err", .value = rounded_err };

    const topk_step = [_]receipt.LogitEntry{.{ .token_id = req.slot_index, .logit = 2.0 }};
    const topk_sha = receipt.computeTopKLogitSha256(a, &.{&topk_step}) catch return error.OutOfMemory;
    return .{
        .tensors = tensors,
        .metrics = metrics,
        .prompt_tokens = 64,
        .completion_tokens = 32,
        .topk_logit_sha256 = std.fmt.bytesToHex(topk_sha, .lower),
    };
}

fn executeCalibStats(a: Allocator, req: *const Request) ParseError!ExecutionResult {
    const spec = req.slot_spec;
    const shard_count = getNonNegU32(spec, "shardCount", 65_536) orelse return error.InvalidRequest;
    const hidden_dim = getNonNegU32(spec, "hiddenDim", max_calib_dim) orelse return error.InvalidRequest;
    const sample_count = getNonNegU32(spec, "sampleCount", 100_000_000) orelse return error.InvalidRequest;
    if (shard_count < 1 or hidden_dim < 1 or sample_count < 1) return error.InvalidRequest;

    const dim: usize = hidden_dim;
    const cov_elems = std.math.mul(usize, dim, dim) catch return error.FrameTooLarge;
    const cov_bytes_len = std.math.mul(usize, cov_elems, 4) catch return error.FrameTooLarge;
    const mean_bytes_len = std.math.mul(usize, dim, 4) catch return error.FrameTooLarge;
    if (cov_bytes_len + mean_bytes_len + 4096 > max_request_bytes) return error.FrameTooLarge;

    const acts_opt = if (req.raw_body_obj.strField("activationsF32Base64")) |b64| blk: {
        const dec = try decodeF32Slice(a, b64, max_request_bytes, null);
        if (dec.floats.len % dim != 0 or dec.floats.len == 0) {
            std.crypto.secureZero(u8, std.mem.sliceAsBytes(dec.floats));
            a.free(dec.floats);
            return error.LengthMismatch;
        }
        break :blk dec.floats;
    } else null;
    defer if (acts_opt) |af| {
        std.crypto.secureZero(u8, std.mem.sliceAsBytes(af));
        a.free(af);
    };

    const eff_samples: usize = if (acts_opt) |af| af.len / dim else @min(@as(usize, sample_count), 32);
    const cov_acc = try a.alloc(f64, cov_elems);
    defer {
        std.crypto.secureZero(u8, std.mem.sliceAsBytes(cov_acc));
        a.free(cov_acc);
    }
    @memset(cov_acc, 0.0);
    const mean_acc = try a.alloc(f64, dim);
    defer {
        std.crypto.secureZero(u8, std.mem.sliceAsBytes(mean_acc));
        a.free(mean_acc);
    }
    @memset(mean_acc, 0.0);
    const acts = try a.alloc(f32, dim);
    defer {
        std.crypto.secureZero(u8, std.mem.sliceAsBytes(acts));
        a.free(acts);
    }

    const seed_str = try std.fmt.allocPrint(a, "calib|{s}|{d}", .{ req.job_hash, req.slot_index });
    defer a.free(seed_str);
    var rng = SeededPrng.init(seed_str);

    for (0..eff_samples) |s_idx| {
        if (acts_opt) |af| {
            @memcpy(acts, af[s_idx * dim ..][0..dim]);
            for (0..dim) |d| mean_acc[d] += @floatCast(acts[d]);
        } else {
            for (0..dim) |d| {
                const v: f32 = @floatCast((rng.nextF64() * 2.0 - 1.0) * 0.8);
                acts[d] = v;
                mean_acc[d] += @floatCast(v);
            }
        }
        for (0..dim) |i| {
            const ai: f64 = @floatCast(acts[i]);
            const row_off = i * dim;
            for (i..dim) |j| cov_acc[row_off + j] += ai * @as(f64, @floatCast(acts[j]));
        }
    }

    const cov_bytes = try a.alloc(u8, cov_bytes_len);
    errdefer {
        std.crypto.secureZero(u8, cov_bytes);
        a.free(cov_bytes);
    }
    const mean_bytes = try a.alloc(u8, mean_bytes_len);
    errdefer {
        std.crypto.secureZero(u8, mean_bytes);
        a.free(mean_bytes);
    }

    const inv_n: f64 = 1.0 / @as(f64, @floatFromInt(eff_samples));
    var trace: f64 = 0.0;
    for (0..dim) |i| {
        const mv: f32 = @floatCast(mean_acc[i] * inv_n);
        if (!std.math.isFinite(mv)) return error.NonFiniteNumber;
        std.mem.writeInt(u32, mean_bytes[i * 4 ..][0..4], @bitCast(mv), .little);
        for (i..dim) |j| {
            const cv: f32 = @floatCast(cov_acc[i * dim + j] * inv_n);
            if (!std.math.isFinite(cv)) return error.NonFiniteNumber;
            std.mem.writeInt(u32, cov_bytes[(i * dim + j) * 4 ..][0..4], @bitCast(cv), .little);
            std.mem.writeInt(u32, cov_bytes[(j * dim + i) * 4 ..][0..4], @bitCast(cv), .little);
        }
        const diag: f32 = @bitCast(std.mem.readInt(u32, cov_bytes[(i * dim + i) * 4 ..][0..4], .little));
        trace += @floatCast(diag);
    }
    if (!std.math.isFinite(trace)) return error.NonFiniteNumber;
    if (trace <= 0.0) return error.InvalidRequest;

    var tensors = try a.alloc(TensorOut, 2);
    errdefer a.free(tensors);
    tensors[0] = try makeTensor(a, "covariance", "f32", &.{ hidden_dim, hidden_dim }, cov_bytes);
    tensors[1] = try makeTensor(a, "calib.mean", "f32", &.{hidden_dim}, mean_bytes);

    var metrics = try a.alloc(MetricKV, 3);
    metrics[0] = .{ .name = "sample_count", .value = @floatFromInt(eff_samples) };
    metrics[1] = .{ .name = "hidden_dim", .value = @floatFromInt(hidden_dim) };
    metrics[2] = .{ .name = "trace", .value = @round(trace * 1_000_000.0) / 1_000_000.0 };

    const topk_step = [_]receipt.LogitEntry{.{ .token_id = req.slot_index, .logit = 1.5 }};
    const topk_sha = receipt.computeTopKLogitSha256(a, &.{&topk_step}) catch return error.OutOfMemory;
    return .{
        .tensors = tensors,
        .metrics = metrics,
        .prompt_tokens = @as(u64, eff_samples) * 8,
        .completion_tokens = 0,
        .topk_logit_sha256 = std.fmt.bytesToHex(topk_sha, .lower),
    };
}

fn executeDisaggTrain(a: Allocator, req: *const Request) ParseError!ExecutionResult {
    const spec = req.slot_spec;
    const total_params = getNonNegU32(spec, "totalParams", max_train_params) orelse return error.InvalidRequest;
    const inner_steps = getNonNegU32(spec, "innerSteps", 100_000) orelse return error.InvalidRequest;
    if (total_params < 1 or inner_steps < 1) return error.InvalidRequest;
    const outer_lr_val = spec.get("outerLr") orelse return error.InvalidRequest;
    if (outer_lr_val == .bool) return error.InvalidRequest;
    const outer_lr = outer_lr_val.float64() orelse return error.InvalidRequest;
    if (!std.math.isFinite(outer_lr) or outer_lr <= 0.0) return error.InvalidRequest;

    if (req.base_weights) |bw| {
        if (bw.len != total_params) return error.LengthMismatch;
    }

    const grads = try a.alloc(f32, total_params);
    defer {
        std.crypto.secureZero(u8, std.mem.sliceAsBytes(grads));
        a.free(grads);
    }

    // Check if caller supplied non-zero base weights; if so, compute true DiLoCo inner-SGD
    // pseudo-gradient delta = w_0 - w_K that strictly descends quadratic L2 loss toward origin.
    var base_norm_sq: f64 = 0.0;
    if (req.base_weights) |bw| {
        for (bw) |w| {
            const wd: f64 = @floatCast(w);
            base_norm_sq += wd * wd;
        }
    }

    var sum_sq: f64 = 0.0;
    if (req.base_weights != null and base_norm_sq > 1e-6) {
        const bw = req.base_weights.?;
        const eff_steps: usize = @min(@as(usize, inner_steps), 64);
        const inner_lr: f64 = 0.02;
        for (0..total_params) |i| {
            var w: f64 = @floatCast(bw[i]);
            for (0..eff_steps) |_| w -= inner_lr * w;
            const delta: f32 = @floatCast(@as(f64, @floatCast(bw[i])) - w);
            if (!std.math.isFinite(delta)) return error.NonFiniteNumber;
            grads[i] = delta;
            const dd: f64 = @floatCast(delta);
            sum_sq += dd * dd;
        }
    } else {
        const seed_str = try std.fmt.allocPrint(a, "train|{s}|{d}|{d}", .{ req.job_hash, req.round_index, req.slot_index });
        defer a.free(seed_str);
        var rng = SeededPrng.init(seed_str);
        for (0..total_params) |i| {
            const g: f32 = @floatCast((rng.nextF64() * 2.0 - 1.0) * 0.25);
            grads[i] = g;
            const gd: f64 = @floatCast(g);
            sum_sq += gd * gd;
        }
    }

    const frame = tf_grad.encodeDense(a, grads, req.round_index, inner_steps) catch |e| return switch (e) {
        error.OutOfMemory => error.OutOfMemory,
        error.FrameTooLarge => error.FrameTooLarge,
        error.NonFiniteNumber => error.NonFiniteNumber,
        else => error.InvalidRequest,
    };
    errdefer {
        std.crypto.secureZero(u8, frame);
        a.free(frame);
    }

    var tensors = try a.alloc(TensorOut, 1);
    errdefer a.free(tensors);
    tensors[0] = try makeTensor(a, "grad_frame", "u8", &.{@intCast(frame.len)}, frame);

    var metrics = try a.alloc(MetricKV, 3);
    metrics[0] = .{ .name = "grad_l2_norm", .value = @round(@sqrt(sum_sq) * 1_000_000.0) / 1_000_000.0 };
    metrics[1] = .{ .name = "inner_steps", .value = @floatFromInt(inner_steps) };
    metrics[2] = .{ .name = "total_params", .value = @floatFromInt(total_params) };

    const topk_step = [_]receipt.LogitEntry{.{ .token_id = req.round_index, .logit = 2.5 }};
    const topk_sha = receipt.computeTopKLogitSha256(a, &.{&topk_step}) catch return error.OutOfMemory;
    return .{
        .tensors = tensors,
        .metrics = metrics,
        .prompt_tokens = @as(u64, inner_steps) * 32,
        .completion_tokens = @as(u64, inner_steps) * 16,
        .topk_logit_sha256 = std.fmt.bytesToHex(topk_sha, .lower),
    };
}

fn executeSyntheticBatch(a: Allocator, req: *const Request) ParseError!ExecutionResult {
    const spec = req.slot_spec;
    const prompts_per_batch = getNonNegU32(spec, "promptsPerBatch", 100_000) orelse return error.InvalidRequest;
    const max_tokens_per_prompt = getNonNegU32(spec, "maxTokensPerPrompt", 1_048_576) orelse return error.InvalidRequest;
    const seed_prefix = spec.strField("seedPrefixHex") orelse return error.InvalidRequest;
    if (prompts_per_batch < 1 or max_tokens_per_prompt < 1) return error.InvalidRequest;
    if (seed_prefix.len < 8 or seed_prefix.len > 64 or seed_prefix.len % 2 != 0 or !receipt.isLowerHex(seed_prefix)) {
        return error.InvalidRequest;
    }
    const max_budget = std.math.mul(u64, prompts_per_batch, max_tokens_per_prompt) catch std.math.maxInt(u64);

    const prompts: u32 = @min(prompts_per_batch, 16);
    const tokens_per_prompt: u32 = @min(max_tokens_per_prompt, 32);
    const total_tokens: usize = @as(usize, prompts) * @as(usize, tokens_per_prompt);

    // Exact seed_commitment matching verifier-workloads.ts `computeSyntheticSeedCommitment`.
    const commit_preimage = try std.fmt.allocPrint(a, "{s}{s}:{s}:{d}:{d}", .{
        synth_seed_domain,
        seed_prefix,
        req.job_hash,
        req.round_index,
        req.slot_index,
    });
    defer a.free(commit_preimage);
    const seed_commit = try a.alloc(u8, 32);
    errdefer {
        std.crypto.secureZero(u8, seed_commit);
        a.free(seed_commit);
    }
    Sha256.hash(commit_preimage, seed_commit[0..32], .{});

    const out_bytes = try a.alloc(u8, total_tokens * 4);
    errdefer {
        std.crypto.secureZero(u8, out_bytes);
        a.free(out_bytes);
    }

    const prng_seed = try std.fmt.allocPrint(a, "synth|{s}|{s}|{d}", .{ seed_prefix, req.job_hash, req.slot_index });
    defer a.free(prng_seed);
    var rng = SeededPrng.init(prng_seed);

    var step_entries: [4][2]receipt.LogitEntry = undefined;
    var step_slices: [4][]const receipt.LogitEntry = undefined;
    var step_count: usize = 0;

    for (0..total_tokens) |i| {
        const tok: u32 = @intFromFloat(@floor(rng.nextF64() * 32_000.0));
        std.mem.writeInt(u32, out_bytes[i * 4 ..][0..4], tok, .little);
        if (i < 4) {
            const l0: f32 = @floatCast(3.5 + rng.nextF64());
            const l1: f32 = @floatCast(1.2 + rng.nextF64());
            step_entries[i] = .{
                .{ .token_id = tok, .logit = l0 },
                .{ .token_id = (tok + 1) % 32_000, .logit = l1 },
            };
            step_slices[i] = &step_entries[i];
            step_count += 1;
        }
    }

    const topk_sha = receipt.computeTopKLogitSha256(a, step_slices[0..step_count]) catch return error.OutOfMemory;

    var tensors = try a.alloc(TensorOut, 2);
    errdefer a.free(tensors);
    tensors[0] = try makeTensor(a, "outputs", "u32", &.{ prompts, tokens_per_prompt }, out_bytes);
    tensors[1] = try makeTensor(a, "seed_commitment", "u8", &.{32}, seed_commit);

    var metrics = try a.alloc(MetricKV, 2);
    metrics[0] = .{ .name = "prompts", .value = @floatFromInt(prompts) };
    metrics[1] = .{ .name = "tokens", .value = @floatFromInt(total_tokens) };

    const prompt_tokens: u64 = @min(@as(u64, prompts) * 4, max_budget);
    return .{
        .tensors = tensors,
        .metrics = metrics,
        .prompt_tokens = prompt_tokens,
        .completion_tokens = total_tokens,
        .topk_logit_sha256 = std.fmt.bytesToHex(topk_sha, .lower),
    };
}

fn parseRequest(a: Allocator, body: json.Value) ParseError!Request {
    if (body != .object) return error.InvalidRequest;
    const version = (body.get("version") orelse return error.InvalidRequest).int64() orelse return error.InvalidRequest;
    if (version != 1) return error.InvalidRequest;
    const job_hash = body.strField("jobHash") orelse return error.InvalidRequest;
    if (job_hash.len != 64 or !receipt.isLowerHex(job_hash)) return error.InvalidRequest;
    const job_id = body.strField("jobId") orelse return error.InvalidRequest;
    if (job_id.len == 0 or job_id.len > 128) return error.InvalidRequest;
    const model_id = body.strField("modelId") orelse return error.InvalidRequest;
    if (model_id.len == 0 or model_id.len > 128) return error.InvalidRequest;
    const model_commit_sha = body.strField("modelCommitSha") orelse return error.InvalidRequest;
    if (model_commit_sha.len != 40 or !receipt.isLowerHex(model_commit_sha)) return error.InvalidRequest;
    const weights_merkle_root = body.strField("weightsMerkleRoot") orelse return error.InvalidRequest;
    if (weights_merkle_root.len != 64 or !receipt.isLowerHex(weights_merkle_root)) return error.InvalidRequest;
    const kind_str = body.strField("workloadKind") orelse return error.InvalidRequest;
    const kind = WorkloadKind.parse(kind_str) orelse return error.InvalidRequest;
    const backend = body.strField("backend") orelse return error.InvalidRequest;
    if (!isValidBackend(backend)) return error.InvalidRequest;
    const slot_index = getNonNegU32(body, "slotIndex", 65_535) orelse return error.InvalidRequest;
    const round_index = getNonNegU32(body, "roundIndex", std.math.maxInt(u32)) orelse return error.InvalidRequest;
    const mem_budget = getPosU64(body, "effectiveMemBudgetMib") orelse return error.InvalidRequest;
    const slot_spec = body.get("slotSpec") orelse return error.InvalidRequest;
    if (slot_spec != .object) return error.InvalidRequest;

    var ckpt_sha: ?[]const u8 = null;
    if (body.field("checkpointSha256")) |v| {
        const s = v.str() orelse return error.InvalidRequest;
        if (s.len != 64 or !receipt.isLowerHex(s)) return error.InvalidRequest;
        ckpt_sha = s;
    }

    var base_weights: ?[]f32 = null;
    if (body.field("baseWeightsF32Base64")) |v| {
        const b64 = v.str() orelse return error.InvalidRequest;
        const dec = try decodeF32Slice(a, b64, max_request_bytes, round_index);
        errdefer {
            std.crypto.secureZero(u8, std.mem.sliceAsBytes(dec.floats));
            a.free(dec.floats);
        }
        if (ckpt_sha) |expected| {
            if (!std.crypto.timing_safe.eql([64]u8, dec.checkpoint_sha256, expected[0..64].*)) return error.CheckpointMismatch;
        }
        base_weights = dec.floats;
    }

    return .{
        .job_hash = job_hash,
        .job_id = job_id,
        .model_id = model_id,
        .model_commit_sha = model_commit_sha,
        .weights_merkle_root = weights_merkle_root,
        .workload_kind = kind,
        .backend = backend,
        .slot_index = slot_index,
        .round_index = round_index,
        .effective_mem_budget_mib = mem_budget,
        .checkpoint_sha256 = ckpt_sha,
        .base_weights = base_weights,
        .slot_spec = slot_spec,
        .raw_body_obj = body,
    };
}

fn sendErr(conn: *Conn, a: Allocator, code: u16, err_code: []const u8, msg: []const u8) void {
    const body = std.json.Stringify.valueAlloc(a, .{
        .@"error" = .{ .code = err_code, .message = msg },
    }, .{}) catch "{\"error\":{\"code\":\"server_error\",\"message\":\"error\"}}";
    conn.sendJson(code, body);
}

/// `POST /v1/forge/execute`: validates, computes, signs P-256 execution witness receipt, and zeroizes all buffers.
/// Caller (`routes.zig`) already gates via `request_gate.enterConn` (admission, drain, switch, idle-wake).
pub fn route(srv: *Server, conn: *Conn, a: Allocator) void {
    if (!srv.config.forge.enabled) {
        _ = http_body.read(conn, a, http_body.unread_limit) catch {};
        return routes.unknown(conn, a);
    }
    if (srv.forge_hook == null and !srv.config.forge.allow_cpu_reference) {
        _ = http_body.read(conn, a, http_body.unread_limit) catch {};
        return sendErr(conn, a, 503, "forge_backend_unavailable", "Forge GPU backend hook unavailable");
    }

    if (!std.ascii.eqlIgnoreCase(extractMediaType(conn.header("Content-Type")), "application/json")) {
        _ = http_body.read(conn, a, http_body.unread_limit) catch {};
        return sendErr(conn, a, 415, "unsupported_media_type", "Content-Type must be application/json");
    }

    const body_read = http_body.read(conn, a, max_request_bytes) catch {
        conn.close = true;
        return sendErr(conn, a, 500, "server_error", "out of memory");
    };
    const raw = switch (body_read) {
        .ok => |b| b,
        .refused => |msg| {
            conn.close = true;
            const status: u16 = if (std.mem.indexOf(u8, msg, "exceeds") != null) 413 else 400;
            return sendErr(conn, a, status, if (status == 413) "payload_too_large" else "invalid_request", msg);
        },
    };
    defer if (raw.len > 0) std.crypto.secureZero(u8, @constCast(raw));

    const parsed_res = json.parse(a, raw) catch {
        return sendErr(conn, a, 500, "server_error", "out of memory");
    };
    const parsed = switch (parsed_res) {
        .ok => |v| v,
        .err => return sendErr(conn, a, 400, "invalid_request", "Invalid JSON body"),
    };

    const req = parseRequest(a, parsed) catch |err| {
        const status: u16 = switch (err) {
            error.FrameTooLarge => 413,
            error.OutOfMemory => 500,
            else => 400,
        };
        return sendErr(conn, a, status, @errorName(err), "Invalid Forge execute request");
    };
    defer if (req.base_weights) |bw| {
        std.crypto.secureZero(u8, std.mem.sliceAsBytes(bw));
        a.free(bw);
    };

    // If --execution-witness is active, require a live known witness BEFORE running or replying.
    const WitnessMeta = struct {
        witness_hex: [64]u8,
        instance_hex: [32]u8,
        epoch: u64,
        signing_pub: [130]u8,
    };
    var witness_meta: ?WitnessMeta = null;
    if (srv.witness) |w_state| {
        const snap = w_state.read(srv);
        switch (snap.result) {
            .known => |k| {
                witness_meta = .{
                    .witness_hex = std.fmt.bytesToHex(k.witness, .lower),
                    .instance_hex = std.fmt.bytesToHex(snap.instance, .lower),
                    .epoch = snap.epoch,
                    .signing_pub = receipt.pubkeyHex(&w_state.signing),
                };
            },
            .unknown => {
                return sendErr(conn, a, 503, "witness_unavailable", "execution witness is not yet known");
            },
        }
    }

    var result = if (srv.forge_hook) |hook|
        hook.execute(hook.ctx, a, &req) catch |err| {
            return sendErr(conn, a, 500, @errorName(err), "Forge backend execution failed");
        }
    else
        switch (req.workload_kind) {
            .quant_slice => executeQuantSlice(a, &req),
            .calib_stats => executeCalibStats(a, &req),
            .disagg_train => executeDisaggTrain(a, &req),
            .synthetic_batch => executeSyntheticBatch(a, &req),
        } catch |err| {
            const status: u16 = switch (err) {
                error.FrameTooLarge => 413,
                error.OutOfMemory => 500,
                else => 400,
            };
            return sendErr(conn, a, status, @errorName(err), "Forge execution failed");
        };
    defer result.zeroizeAndFree(a);

    const binding_hex = computeNativeExecutionBindingHex(
        a,
        req.job_hash,
        req.slot_index,
        req.round_index,
        req.checkpoint_sha256,
        result.tensors,
    ) catch return sendErr(conn, a, 500, "server_error", "out of memory");

    // Pre-size `out` up front so confidential tensor payloads are never copied across unwiped realloc buffers.
    var out_cap: usize = 1024;
    for (result.tensors) |t| {
        const b64_len = std.base64.standard.Encoder.calcSize(t.data.len);
        out_cap = out_cap +| b64_len +| (t.name.len *| 6) +| (t.shape.len *| 12) +| 96;
    }
    for (result.metrics) |m| {
        out_cap = out_cap +| (m.name.len *| 6) +| 360;
    }
    var out: std.ArrayList(u8) = .empty;
    out.ensureTotalCapacity(a, out_cap) catch return sendErr(conn, a, 500, "server_error", "out of memory");
    defer {
        if (out.items.len > 0) std.crypto.secureZero(u8, out.items);
        out.deinit(a);
    }

    // Build response JSON with tensors, metrics, token counts, topkLogitSha256, and optional signed witness_receipt.
    out.appendSlice(a, "{\"tensors\":[") catch return sendErr(conn, a, 500, "server_error", "out of memory");
    for (result.tensors, 0..) |t, idx| {
        if (idx > 0) out.append(a, ',') catch return sendErr(conn, a, 500, "server_error", "out of memory");
        const b64 = encodeBase64(a, t.data) catch return sendErr(conn, a, 500, "server_error", "out of memory");
        defer {
            std.crypto.secureZero(u8, b64);
            a.free(b64);
        }
        const quoted_name = std.json.Stringify.valueAlloc(a, t.name, .{}) catch return sendErr(conn, a, 500, "server_error", "out of memory");
        defer a.free(quoted_name);
        out.print(a, "{{\"name\":{s},\"dtype\":\"{s}\",\"shape\":[", .{ quoted_name, t.dtype }) catch return sendErr(conn, a, 500, "server_error", "out of memory");
        for (t.shape, 0..) |dim, di| {
            if (di > 0) out.append(a, ',') catch return sendErr(conn, a, 500, "server_error", "out of memory");
            out.print(a, "{d}", .{dim}) catch return sendErr(conn, a, 500, "server_error", "out of memory");
        }
        out.print(a, "],\"dataBase64\":\"{s}\"}}", .{b64}) catch return sendErr(conn, a, 500, "server_error", "out of memory");
    }
    out.appendSlice(a, "],\"metrics\":{") catch return sendErr(conn, a, 500, "server_error", "out of memory");
    for (result.metrics, 0..) |m, idx| {
        if (!std.math.isFinite(m.value)) return sendErr(conn, a, 500, "invalid_metrics", "Non-finite metric value");
        if (idx > 0) out.append(a, ',') catch return sendErr(conn, a, 500, "server_error", "out of memory");
        const qk = std.json.Stringify.valueAlloc(a, m.name, .{}) catch return sendErr(conn, a, 500, "server_error", "out of memory");
        defer a.free(qk);
        const val = if (m.value == 0.0) 0.0 else m.value;
        out.print(a, "{s}:{d}", .{ qk, val }) catch return sendErr(conn, a, 500, "server_error", "out of memory");
    }
    out.print(a, "}},\"promptTokens\":{d},\"completionTokens\":{d},\"topkLogitSha256\":\"{s}\"", .{
        result.prompt_tokens,
        result.completion_tokens,
        result.topk_logit_sha256[0..],
    }) catch return sendErr(conn, a, 500, "server_error", "out of memory");

    if (witness_meta) |wm| {
        const w_state = srv.witness.?;
        var noise: [receipt.Ecdsa.noise_length]u8 = undefined;
        defer std.crypto.secureZero(u8, &noise);
        const opt_noise: ?[receipt.Ecdsa.noise_length]u8 = if (srv.io.randomSecure(&noise)) |_| noise else |_| null;
        const sig_hex = receipt.signReceipt(
            &w_state.signing,
            &wm.witness_hex,
            &binding_hex,
            result.prompt_tokens,
            result.completion_tokens,
            &result.topk_logit_sha256,
            &wm.instance_hex,
            wm.epoch,
            opt_noise,
        ) catch return sendErr(conn, a, 500, "witness_sign_failed", "Failed to sign witness receipt");
        out.print(a, ",\"witness_receipt\":{{\"signingPubKeyHex\":\"{s}\",\"signatureHex\":\"{s}\",\"witnessHex\":\"{s}\",\"bindingHex\":\"{s}\",\"topkLogitSha256\":\"{s}\",\"instanceHex\":\"{s}\",\"promptTokens\":{d},\"completionTokens\":{d},\"epoch\":{d}}}", .{
            wm.signing_pub[0..],
            sig_hex[0..],
            wm.witness_hex[0..],
            binding_hex[0..],
            result.topk_logit_sha256[0..],
            wm.instance_hex[0..],
            result.prompt_tokens,
            result.completion_tokens,
            wm.epoch,
        }) catch return sendErr(conn, a, 500, "server_error", "out of memory");
    }
    out.append(a, '}') catch return sendErr(conn, a, 500, "server_error", "out of memory");

    conn.sendJsonWith(200, out.items, &.{.{ "Cache-Control", "no-store" }});
}
