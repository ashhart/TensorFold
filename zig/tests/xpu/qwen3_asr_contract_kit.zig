//! What Qwen3-ASR's XPU contract tests share: the card, its images and each control's, buffers, bf16 values.
const std = @import("std");
const xpu = @import("xpu");
const core = @import("core");
const images = @import("qwen3_asr_contract_images");
const guarded = @import("contract_guarded.zig");

const contract = core.contract;
const c = contract.spec;
const g = contract.gates;
const records = contract.qwen3_asr_xpu_records;

/// The binding's image a kernel lives in.
pub const Image = enum { qwen3_asr, qwen3_asr_mv, lfm3_gq2 };

/// The image a test builds: the binding's, or a control's (an edit of the same source, xpu_qwen3_asr_contract.zig).
pub const Mutation = enum {
    none,
    gemm_no_residual,
    gemm_bf16_sums,
    gemv_steps_reversed,
    conv_taps_transposed,
    flatten_f_major,
    layernorm_no_bias,
    gelu_is_silu,
    attn_causal,
    rope_turns_back,
    rms_no_weight,
    attn_reads_ahead,
    swiglu_swapped,

    pub fn name(m: Mutation) []const u8 {
        return switch (m) {
            .none => "",
            .gemm_no_residual => "control: xpu qwen3-asr asr_gemm, the residual is not added",
            .gemm_bf16_sums => "control: xpu qwen3-asr asr_gemm, each 16-k step added in bf16",
            .gemv_steps_reversed => "control: xpu qwen3-asr asr_gemv, each 16 steps added last first",
            .conv_taps_transposed => "control: xpu qwen3-asr asr_conv, kh and kw swapped",
            .flatten_f_major => "control: xpu qwen3-asr asr_flatten, rows written f-major",
            .layernorm_no_bias => "control: xpu qwen3-asr asr_layernorm, the bias is dropped",
            .gelu_is_silu => "control: xpu qwen3-asr asr_gelu, SiLU in place of GELU",
            .attn_causal => "control: xpu qwen3-asr asr_attn_full, a causal mask",
            .rope_turns_back => "control: xpu qwen3-asr asr_qk_rope, the rotation turns the other way",
            .rms_no_weight => "control: xpu qwen3-asr lfm3_gq2 lfm3_rmsnorm, the weight is dropped",
            .attn_reads_ahead => "control: xpu qwen3-asr lfm3_gq2 lfm3_attn_partial, keys past the row's position",
            .swiglu_swapped => "control: xpu qwen3-asr lfm3_gq2 lfm3_swiglu, gate and up swapped",
        };
    }

    /// The gate a control must fail.
    pub fn gate(m: Mutation) c.Gate {
        return if (m == .gemm_bf16_sums) .sums else .shapes;
    }
};

fn blob(m: Mutation) []const u8 {
    return switch (m) {
        .none => unreachable,
        inline else => |t| &@field(images, @tagName(t)),
    };
}

/// One card, its context and stream, the binding's two images and each control's, built from SPIR-V by the driver.
pub const Dev = struct {
    drv: xpu.Driver,
    ctx: xpu.Context,
    s: xpu.Stream,
    asr: xpu.Module,
    mv: xpu.Module,
    lf: xpu.Module,
    controls: [std.enums.values(Mutation).len]?xpu.Module = @splat(null),

    /// Opens the card `ordinal` names (else the first), loads the binding's images; `self` stays where it is.
    pub fn init(self: *Dev, ordinal: ?u32) !void {
        if (!xpu.kernels.available) return error.BuiltWithoutKernels;
        self.drv = try xpu.Driver.open();
        self.ctx = try xpu.Context.init(&self.drv, ordinal);
        self.s = try xpu.Stream.init(&self.ctx);
        self.asr = try xpu.Module.load(&self.ctx, xpu.kernels.qwen3_asr);
        self.mv = try xpu.Module.load(&self.ctx, xpu.kernels.qwen3_asr_mv);
        self.lf = try xpu.Module.load(&self.ctx, xpu.kernels.lfm3_gq2);
        self.controls = @splat(null);
    }

    pub fn deinit(self: *Dev) void {
        for (&self.controls) |*m| if (m.*) |*x| x.unload();
        self.lf.unload();
        self.mv.unload();
        self.asr.unload();
        self.s.deinit();
        self.ctx.deinit();
        self.drv.close();
    }

    /// The image `m` builds for `img`: the binding's for none, else the control's (loaded once).
    pub fn module(self: *Dev, img: Image, m: Mutation) !*xpu.Module {
        if (m == .none) return switch (img) {
            .qwen3_asr => &self.asr,
            .qwen3_asr_mv => &self.mv,
            .lfm3_gq2 => &self.lf,
        };
        const slot = &self.controls[@backingInt(m)];
        if (slot.* == null) slot.* = try xpu.Module.load(&self.ctx, blob(m));
        return &slot.*.?;
    }

    /// `symbol` at the work-group its record holds, from the binding's image or the control's (one image each).
    pub fn kernel(self: *Dev, img: Image, m: Mutation, symbol: [:0]const u8) !xpu.Kernel {
        const rec = recordOf(symbol) orelse return error.NoRecord;
        return (try self.module(img, m)).kernel(symbol, rec.launch.threads);
    }
};

pub const Rig = guarded.Rig(Dev);

pub fn recordOf(symbol: []const u8) ?records.Record {
    for (records.records) |r| if (std.mem.eql(u8, r.launch.symbol, symbol)) return r;
    return null;
}

/// A test's kernel under its control's name and gate.
pub fn mark(k: g.Kernel, m: Mutation) g.Kernel {
    var out = k;
    if (m != .none) {
        out.spec.name = m.name();
        out.control = m.gate();
    }
    return out;
}

const shared = @import("contract_bf16_kit.zig");
pub const noSums = shared.noSums;
pub const u = shared.u;
pub const bf = shared.bf;
pub const val = shared.val;
pub const planted = shared.planted;
pub const fill = shared.fill;
pub const plant = shared.plant;
pub const u32r = shared.u32r;
pub const ubf = shared.ubf;
pub const floor_bf = shared.floor_bf;
pub const attention = shared.attention;
