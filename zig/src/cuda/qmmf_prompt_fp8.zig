//! Blackwell sm_120a W8A8 FP8 (m16n8k32 mxf8f6f4) dense prefill GEMM launcher (TF_QMMF_PROMPT_FP8_TC=1).
const std = @import("std");
const q = @import("qmmf.zig");
const launch_ = @import("launch.zig");
const kernels = @import("kernels.zig");
const Driver = @import("driver.zig").Driver;
const Module = @import("module.zig").Module;
const Function = @import("module.zig").Function;
const Stream = @import("stream.zig").Stream;
const DeviceBuffer = @import("memory.zig").DeviceBuffer;

pub const min_rows: usize = 256;
pub const mxfp8_smem_bytes: u32 = 3 * (128 * 64 + 128 * 64); // 49152 B (48 KiB)
pub const bf16_smem_bytes: u32 = 3 * 128 * 64 + 2 * (128 * 64 + 256); // 41472 B (< 48 KiB)
/// Covers up to M=8192, K=4096 (33.0 MiB) or M=4096, K=8192 without runtime allocation.
pub const default_scratch_bytes: usize = 40 * 1024 * 1024;

pub const quant_x_symbol: [:0]const u8 = "tf_qmmf_quant_x_fp8_rowwise";
pub const mxfp8_symbols = [_][:0]const u8{
    "tf_qmmf_prompt_fp8_mxfp8_bf16_sm120",
    "tf_qmmf_prompt_fp8_mxfp8_f32_sm120",
};
pub const bf16_symbols = [_][:0]const u8{
    "tf_qmmf_prompt_fp8_bf16_bf16_sm120",
    "tf_qmmf_prompt_fp8_bf16_f32_sm120",
};

pub const ScratchLayout = struct {
    x_fp8_bytes: usize,
    scales_offset: usize,
    scales_bytes: usize,
    total_bytes: usize,
};

pub const Set = struct {
    mod: ?Module = null,
    quant_x: Function,
    mxfp8: [2]Function, // [Out.bf16, Out.f32]
    bf16: [2]Function, // [Out.bf16, Out.f32]
    scratch: ?DeviceBuffer = null,
    scratch_ptr: u64 = 0,
    scratch_bytes: usize = 0,

    pub fn unload(self: *Set) void {
        if (self.scratch) |*b| b.free();
        if (self.mod) |*m| m.unload();
        self.* = undefined;
    }
};

pub fn enabled() !bool {
    return @import("sys").environment.read(bool, "TF_QMMF_PROMPT_FP8_TC", false);
}

pub fn supported(sm: u32) bool {
    return sm == 120 or sm == 121;
}

pub fn apply(l: *q.Lane, d: *const Driver) !void {
    if (!try enabled()) return;
    const sm = try d.currentCapability();
    if (!supported(sm)) return;
    if (kernels.qmmf_prompt_fp8_sm120.len == 0) return;

    var mod = try Module.load(d, kernels.qmmf_prompt_fp8_sm120);
    errdefer mod.unload();

    const quant_x = try mod.function(quant_x_symbol);
    var mxfp8: [2]Function = undefined;
    for (&mxfp8, mxfp8_symbols) |*f, name| {
        const fn_ = try mod.function(name);
        try fn_.allowDynamicShared(mxfp8_smem_bytes);
        try fn_.setAttribute(.preferred_shared_memory_carveout, 100);
        f.* = fn_;
    }
    var bf16: [2]Function = undefined;
    for (&bf16, bf16_symbols) |*f, name| {
        const fn_ = try mod.function(name);
        try fn_.allowDynamicShared(bf16_smem_bytes);
        try fn_.setAttribute(.preferred_shared_memory_carveout, 100);
        f.* = fn_;
    }
    var scratch = try DeviceBuffer.alloc(d, default_scratch_bytes);
    errdefer scratch.free();

    l.prompt_fp8 = .{
        .mod = mod,
        .quant_x = quant_x,
        .mxfp8 = mxfp8,
        .bf16 = bf16,
        .scratch = scratch,
        .scratch_ptr = scratch.ptr,
        .scratch_bytes = scratch.len,
    };
}

pub fn eligible(m: usize, w: q.Weight, ldx_eff: usize, x: u64, y: u64, out: q.Out) bool {
    if (m < min_rows) return false;
    if (w.mode != .mxfp8 and w.mode != .bf16) return false;
    if (w.n < 64 or w.k < 64 or w.n % 64 != 0 or w.k % 64 != 0) return false;
    if (w.npad < w.n or w.npad % 64 != 0) return false;
    if (x % 16 != 0 or ldx_eff < w.k or ldx_eff % 8 != 0) return false;
    if (w.codes % 16 != 0) return false;
    if (w.mode == .mxfp8 and w.scales % 2 != 0) return false;
    const y_align: u64 = if (out == .f32) 4 else 2;
    if (y % y_align != 0) return false;
    return true;
}

pub fn scratchLayout(m: usize, k: usize) ?ScratchLayout {
    if (m == 0 or k == 0 or k % 64 != 0) return null;
    const x_fp8_bytes = std.math.mul(usize, m, k) catch return null;
    const scales_offset = std.mem.alignForward(usize, x_fp8_bytes, 256);
    const scales_bytes = std.math.mul(usize, m, k / 32) catch return null;
    const total_bytes = std.math.add(usize, scales_offset, scales_bytes) catch return null;
    return .{
        .x_fp8_bytes = x_fp8_bytes,
        .scales_offset = scales_offset,
        .scales_bytes = scales_bytes,
        .total_bytes = total_bytes,
    };
}

pub fn tryLaunch(l: q.Lane, s: Stream, x: u64, ldx: usize, m: usize, w: q.Weight, y: u64, out: q.Out) !bool {
    const pf = l.prompt_fp8 orelse return false;
    const ldx_eff: usize = if (m == 1) w.k else ldx;
    if (!eligible(m, w, ldx_eff, x, y, out)) return false;
    const layout = scratchLayout(m, w.k) orelse return false;
    if (pf.scratch_ptr == 0 or layout.total_bytes > pf.scratch_bytes) return false;

    const x_fp8_ptr = pf.scratch_ptr;
    const x_scales_ptr = pf.scratch_ptr + layout.scales_offset;

    const total_blocks = m * (w.k / 32);
    var q_args: launch_.Args = .{};
    q_args.add(x);
    q_args.add(x_fp8_ptr);
    q_args.add(x_scales_ptr);
    q_args.add(@as(i32, @intCast(m)));
    q_args.add(@as(i32, @intCast(w.k)));
    q_args.add(@as(i32, @intCast(ldx_eff)));
    try launch_.launch(pf.quant_x, .{
        .grid = .{ .x = @intCast((total_blocks + 63) / 64), .y = 1, .z = 1 },
        .block = .{ .x = 256, .y = 1, .z = 1 },
        .pdl = false,
    }, s, &q_args);

    const rows_t = (m + 127) / 128;
    const cols_t = (w.n + 127) / 128;
    const band = @max(1, @min(rows_t, (12 << 20) / (128 * w.k)));
    var g_args: launch_.Args = .{};
    g_args.add(x_fp8_ptr);
    g_args.add(x_scales_ptr);
    g_args.add(w.codes);
    if (w.mode == .mxfp8) g_args.add(w.scales);
    g_args.add(w.scale);
    g_args.add(y);
    g_args.add(@as(i32, @intCast(m)));
    g_args.add(@as(i32, @intCast(w.n)));
    g_args.add(@as(i32, @intCast(w.k)));
    g_args.add(@as(i32, @intCast(w.npad)));
    g_args.add(@as(i32, @intCast(band)));

    const f = if (w.mode == .mxfp8) pf.mxfp8[@backingInt(out)] else pf.bf16[@backingInt(out)];
    const smem = if (w.mode == .mxfp8) mxfp8_smem_bytes else bf16_smem_bytes;
    try launch_.launch(f, .{
        .grid = .{ .x = @intCast(rows_t * cols_t), .y = 1, .z = 1 },
        .block = .{ .x = 256, .y = 1, .z = 1 },
        .shared = smem,
        .pdl = false,
    }, s, &g_args);

    return true;
}

test {
    _ = @import("qmmf_prompt_fp8_test.zig");
}
