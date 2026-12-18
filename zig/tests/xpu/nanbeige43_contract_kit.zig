//! What Nanbeige4.3-3B's XPU contract tests share: the card, its images and each control's, bf16 values.
const std = @import("std");
const xpu = @import("xpu");
const core = @import("core");
const images = @import("nanbeige43_contract_images");
const guarded = @import("contract_guarded.zig");
const shared = @import("contract_bf16_kit.zig");

const contract = core.contract;
const c = contract.spec;
const g = contract.gates;
const records = contract.nanbeige43_xpu_records;

/// The binding's image a kernel lives in.
pub const Image = enum { nanbeige43, lfm3_gq6 };

/// The image a test builds: the binding's, or a control's (an edit of the same source, xpu_nanbeige43_contract.zig).
pub const Mutation = enum {
    none,
    w4_zero_nibble,
    w4_code_offset,
    w8_unsigned,
    mv_blocks_reversed,
    head_pairs_swapped,
    rope_turns_back,
    rope_k_angle_row,
    attn_reads_ahead,
    attn_wrong_group,
    rms_no_weight,
    swiglu_swapped,

    pub fn name(m: Mutation) []const u8 {
        return switch (m) {
            .none => "",
            .w4_zero_nibble => "control: xpu nanbeige43 nb_gemm_w4, each zero point read from the other end of its word",
            .w4_code_offset => "control: xpu nanbeige43 nb_gemm_w4, the first code of a step read signed (raw - 8)",
            .w8_unsigned => "control: xpu nanbeige43 nb_gemm_w8, the first code of a word read without its 128 offset",
            .mv_blocks_reversed => "control: xpu nanbeige43 nb_mv_*, each 16 blocks added last first",
            .head_pairs_swapped => "control: xpu nanbeige43 nb_gemm_head, each pair of head weights read swapped",
            .rope_turns_back => "control: xpu nanbeige43 nb_rope_store, the rotation turns the other way",
            .rope_k_angle_row => "control: xpu nanbeige43 nb_rope_store, k rotated at the row's index, not its position",
            .attn_reads_ahead => "control: xpu nanbeige43 lfm3_gq6 lfm3_attn_partial, keys past the row's position",
            .attn_wrong_group => "control: xpu nanbeige43 lfm3_gq6 lfm3_attn_partial, query heads on the next KV head",
            .rms_no_weight => "control: xpu nanbeige43 lfm3_gq6 lfm3_rmsnorm, the weight is dropped",
            .swiglu_swapped => "control: xpu nanbeige43 lfm3_gq6 lfm3_swiglu, gate and up swapped",
        };
    }

    /// The gate a control must fail.
    pub fn gate(_: Mutation) c.Gate {
        return .shapes;
    }
};

fn blob(m: Mutation) []const u8 {
    return switch (m) {
        .none => unreachable,
        inline else => |t| &@field(images, @tagName(t)),
    };
}

/// One card, its context and stream, the binding's images and each control's, built from SPIR-V by the driver.
pub const Dev = struct {
    drv: xpu.Driver,
    ctx: xpu.Context,
    s: xpu.Stream,
    nb: xpu.Module,
    lf: xpu.Module,
    controls: [std.enums.values(Mutation).len]?xpu.Module = @splat(null),

    /// Opens the card `ordinal` names (else the first), loads the binding's images; `self` stays where it is.
    pub fn init(self: *Dev, ordinal: ?u32) !void {
        if (!xpu.kernels.available) return error.BuiltWithoutKernels;
        self.drv = try xpu.Driver.open();
        self.ctx = try xpu.Context.init(&self.drv, ordinal);
        self.s = try xpu.Stream.init(&self.ctx);
        self.nb = try xpu.Module.load(&self.ctx, xpu.kernels.nanbeige43);
        self.lf = try xpu.Module.load(&self.ctx, xpu.kernels.lfm3_gq6);
        self.controls = @splat(null);
    }

    pub fn deinit(self: *Dev) void {
        for (&self.controls) |*m| if (m.*) |*x| x.unload();
        self.lf.unload();
        self.nb.unload();
        self.s.deinit();
        self.ctx.deinit();
        self.drv.close();
    }

    /// The image `m` builds for `img`: the binding's for none, else the control's (loaded once).
    pub fn module(self: *Dev, img: Image, m: Mutation) !*xpu.Module {
        if (m == .none) return switch (img) {
            .nanbeige43 => &self.nb,
            .lfm3_gq6 => &self.lf,
        };
        const slot = &self.controls[@backingInt(m)];
        if (slot.* == null) slot.* = try xpu.Module.load(&self.ctx, blob(m));
        return &slot.*.?;
    }

    /// `symbol` at the work-group its record holds, from the binding's image or the control's.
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
