//! Owned recording Metal objects execute only the common scalar or wide test body, never a Metal API.
const std = @import("std");
const real = @import("real_metal");
const Params = extern struct { rows: c_int, n: c_int, k: c_int, format: c_int, group: c_int, scale_kind: c_int, reserved0: c_int, reserved1: c_int, global_scale: f32 };
const ArgmaxMeta = extern struct { cols_per_tg: c_int, num_parts: c_int, aligned16: c_int, reserved: c_int };
pub const Size = real.Size;
extern fn tf_weight_only_cpu([*]const u16, [*]const u8, [*]const u8, [*]const u8, [*]u16, Params, c_int, c_int) void;
extern fn tf_weight_only_fast_cpu([*]const u16, [*]const u8, [*]const u8, [*]const u8, [*]u16, Params, c_int, c_int, c_int) void;
extern fn tf_weight_only_argmax_metal_fused_cpu([*]const u16, [*]const u8, [*]u32, Params, c_int) void;
extern fn tf_weight_only_wide_cpu([*]const u16, [*]const u8, [*]const u8, [*]const u8, [*]u16, Params, c_int, c_int) void;
pub var live: usize = 0;
pub var fail_pipe: ?usize = null;
pub var calls: usize = 0;
pub var groups: Size = undefined;
pub var threads: Size = undefined;
pub var bindings: [5]View = undefined;
pub var params: Params = undefined;
pub var repetition: c_int = 0;
pub var selected: c_int = 0;
/// Every pipeline name a constructor asked for, in order, and the name each launch used.
pub var attempts: [64][]const u8 = undefined;
pub var attempt_count: usize = 0;
pub var picked: []const u8 = "";
/// A TF_WO_* name to report missing, and one to report with too few threads.
pub var refuse: ?[]const u8 = null;
pub var narrow: ?[]const u8 = null;
var argmax_x: View = undefined;
var argmax_w: View = undefined;
var argmax_params: Params = undefined;
var argmax_meta: ArgmaxMeta = undefined;
const HcParams = extern struct { rows: c_int, cols: c_int, streams: c_int, injection: c_int, repeat: c_int };
extern fn tf_hc_activation_cpu([*]const u16, [*]u16, c_int, c_int, c_int, c_int, c_int) void;
var hc_params: HcParams = undefined;
pub const Op = enum { projection, hc, fast_projection, argmax_part, argmax_join, wide, wo_opt };
pub var selected_op: Op = .projection;
pub const View = struct { b: Buffer, off: usize };
pub const Buffer = struct {
    bytes: []u8,
    owner: usize = 1,
    pub fn deviceId(b: Buffer) usize {
        return b.owner;
    }
    pub fn gpuAddress(b: Buffer) u64 {
        return @intFromPtr(b.bytes.ptr);
    }
    pub fn length(b: Buffer) usize {
        return b.bytes.len;
    }
    pub fn deinit(_: Buffer) void {}
};
pub const ResourceOptions = struct {
    pub const private: ResourceOptions = .{};
};
pub const Device = struct {
    id: usize = 1,
    /// Recording devices own no memory: the split kernels' scratch is refused.
    pub fn buffer(_: Device, _: usize, _: ResourceOptions) !Buffer {
        return error.RecordingBuffer;
    }
};
pub const CompileOptions = struct {
    pub fn mlx() @This() {
        return .{};
    }
};
pub const Library = struct {
    text: []const u8 = "",
    pub fn fromSource(_: Device, text: []const u8, _: CompileOptions) !Library {
        if (std.mem.indexOf(u8, text, "TF_WEIGHT_ONLY_BODY") == null) return error.BadOwnedSource;
        return .{ .text = text };
    }
    pub fn deinit(_: Library) void {}
};
pub const Pipeline = struct {
    variant: usize,
    op: Op,
    name: []const u8 = "",
    pub fn init(_: Device, lib: Library, name: []const u8, _: bool) !Pipeline {
        if (attempt_count < attempts.len) attempts[attempt_count] = name;
        attempt_count += 1;
        const suffixes = [_][]const u8{ "", "_bad_nan", "_bad_repeat", "_bad_tail", "_bad_sums" };
        if (std.mem.startsWith(u8, name, "tf_wo_fast_")) {
            for (suffixes[1..], 1..) |suffix, i| {
                if (std.mem.endsWith(u8, name, suffix)) {
                    const base = name[0 .. name.len - suffix.len];
                    if (std.mem.indexOf(u8, lib.text, base) == null) return error.BadOwnedSymbol;
                    live += 1;
                    return .{ .variant = i, .op = .fast_projection, .name = name };
                }
            }
            if (std.mem.indexOf(u8, lib.text, name) == null) return error.BadOwnedSymbol;
            live += 1;
            return .{ .variant = 0, .op = .fast_projection, .name = name };
        }
        if (std.mem.startsWith(u8, name, "tf_wo_bf16_argmax_part_m")) {
            if (std.mem.indexOf(u8, lib.text, name) == null) return error.BadOwnedSymbol;
            live += 1;
            return .{ .variant = 0, .op = .argmax_part, .name = name };
        }
        if (std.mem.eql(u8, name, "tf_wo_bf16_argmax_join")) {
            if (std.mem.indexOf(u8, lib.text, name) == null) return error.BadOwnedSymbol;
            live += 1;
            return .{ .variant = 0, .op = .argmax_join, .name = name };
        }
        if (std.mem.startsWith(u8, name, "tf_wo_")) {
            if (std.mem.indexOf(u8, lib.text, name) == null) return error.BadOwnedSymbol;
            if (refuse) |r| if (std.mem.eql(u8, r, name)) return error.BadOwnedSymbol;
            live += 1;
            return .{ .variant = 0, .op = .wo_opt, .name = name };
        }
        const prefix = if (std.mem.startsWith(u8, name, "qwen4_hc_activation")) "qwen4_hc_activation" else if (std.mem.startsWith(u8, name, "tf_weight_only_wide")) "tf_weight_only_wide" else "tf_weight_only_projection";
        if (!std.mem.startsWith(u8, name, prefix)) return error.BadOwnedSymbol;
        for (suffixes, 0..) |suffix, i| {
            if (!std.mem.eql(u8, name[prefix.len..], suffix)) continue;
            if (fail_pipe == i) return error.PlantedPipelineFailure;
            live += 1;
            return .{ .variant = i, .op = if (std.mem.eql(u8, prefix, "qwen4_hc_activation")) .hc else if (std.mem.eql(u8, prefix, "tf_weight_only_wide")) .wide else .projection, .name = name };
        }
        return error.BadOwnedSymbol;
    }
    pub fn maxThreads(p: Pipeline) usize {
        if (narrow) |n| if (std.mem.eql(u8, n, p.name)) return 64;
        return if (p.op == .hc or p.op == .wo_opt) 256 else 128;
    }
    pub fn simdWidth(_: Pipeline) usize {
        return 32;
    }
    pub fn deinit(_: Pipeline) void {
        std.debug.assert(live > 0);
        live -= 1;
    }
};
pub const ComputeEncoder = struct {
    owner: usize = 1,
    pub fn deviceId(e: ComputeEncoder) usize {
        return e.owner;
    }
    pub fn setPipeline(_: ComputeEncoder, p: Pipeline) void {
        calls += 1;
        selected = @intCast(p.variant);
        selected_op = p.op;
        picked = p.name;
    }
    pub fn setBuffer(_: ComputeEncoder, b: Buffer, off: usize, i: usize) void {
        bindings[i] = .{ .b = b, .off = off };
        calls += 1;
    }
    pub fn setBytes(_: ComputeEncoder, bytes: []const u8, i: usize) void {
        if (selected_op == .hc and i == 2) hc_params = std.mem.bytesToValue(HcParams, bytes[0..@sizeOf(HcParams)]);
        if (selected_op == .argmax_part and i == 3) argmax_params = std.mem.bytesToValue(Params, bytes[0..@sizeOf(Params)]);
        if (selected_op == .argmax_part and i == 4) argmax_meta = std.mem.bytesToValue(ArgmaxMeta, bytes[0..@sizeOf(ArgmaxMeta)]);
        if ((selected_op == .projection or selected_op == .fast_projection or selected_op == .wide) and i == 5) params = std.mem.bytesToValue(Params, bytes[0..@sizeOf(Params)]);
        if ((selected_op == .projection or selected_op == .fast_projection or selected_op == .wide) and i == 6) repetition = std.mem.bytesToValue(c_int, bytes[0..@sizeOf(c_int)]);
        calls += 1;
    }
    pub fn dispatchGroups(_: ComputeEncoder, g: Size, t: Size) void {
        groups = g;
        threads = t;
        calls += 1;
        if (selected_op == .hc) {
            tf_hc_activation_cpu(@ptrCast(@alignCast(bindings[0].b.bytes[bindings[0].off..].ptr)), @ptrCast(@alignCast(bindings[1].b.bytes[bindings[1].off..].ptr)), hc_params.rows * hc_params.cols, hc_params.streams, hc_params.injection, selected, hc_params.repeat);
            return;
        }
        // The opt-in kernels have no CPU body: only their symbol and grid are recorded.
        if (selected_op == .wo_opt) return;
        if (selected_op == .fast_projection) {
            tf_weight_only_fast_cpu(@ptrCast(@alignCast(bindings[0].b.bytes[bindings[0].off..].ptr)), bindings[1].b.bytes[bindings[1].off..].ptr, bindings[2].b.bytes[bindings[2].off..].ptr, bindings[3].b.bytes[bindings[3].off..].ptr, @ptrCast(@alignCast(bindings[4].b.bytes[bindings[4].off..].ptr)), params, selected, repetition, 0);
            return;
        }
        if (selected_op == .argmax_part) {
            argmax_x = bindings[0];
            argmax_w = bindings[1];
            return;
        }
        if (selected_op == .argmax_join) {
            tf_weight_only_argmax_metal_fused_cpu(@ptrCast(@alignCast(argmax_x.b.bytes[argmax_x.off..].ptr)), argmax_w.b.bytes[argmax_w.off..].ptr, @ptrCast(@alignCast(bindings[1].b.bytes[bindings[1].off..].ptr)), argmax_params, argmax_meta.cols_per_tg);
            return;
        }
        const body = if (selected_op == .wide) &tf_weight_only_wide_cpu else &tf_weight_only_cpu;
        body(@ptrCast(@alignCast(bindings[0].b.bytes[bindings[0].off..].ptr)), bindings[1].b.bytes[bindings[1].off..].ptr, bindings[2].b.bytes[bindings[2].off..].ptr, bindings[3].b.bytes[bindings[3].off..].ptr, @ptrCast(@alignCast(bindings[4].b.bytes[bindings[4].off..].ptr)), params, selected, repetition);
    }
    pub fn barrier(_: ComputeEncoder) void {
        calls += 1;
    }
};

pub const CommandSessionFor = real.CommandSessionFor;
