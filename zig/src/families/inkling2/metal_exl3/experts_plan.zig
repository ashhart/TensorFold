//! Pure M3 layout, decode and activation math shared by the host and its scalar tests.
const std = @import("std");
const base = @import("../metal/experts_plan.zig");

pub const hidden = base.hidden;
pub const intermediate = base.intermediate;
pub const expert_count = base.expert_count;
pub const top_k = base.top_k;
pub const Format = base.Format;
pub const Call = base.Call;
pub const check = base.check;
pub const formatForLayer = base.formatForLayer;
pub const roundBf16 = base.roundBf16;
pub const e2m1 = base.e2m1;
pub const e4m3 = base.e4m3;
pub const phi = base.phi;
pub const nvWeight = base.nvWeight;
pub const mxWeight = base.mxWeight;
pub const softcap = base.softcap;
pub const swiglu = base.swiglu;
pub const MatrixArgs = base.MatrixArgs;
pub const DecodeArgs = base.DecodeArgs;
pub const groupReference = base.groupReference;
pub const e4m3Bits = base.e4m3Bits;

pub const Geometry = struct {
    outputs: u32,
    pairs: u32,
    threads: u32 = 256,
};

/// A product's grid: eight outputs a threadgroup (one simdgroup each) by one route pair.
pub fn geometry(c: Call) Geometry {
    return .{ .outputs = (c.n + 7) / 8, .pairs = c.rows * c.topk };
}

/// The combine's grid: 256 outputs a threadgroup (one thread each) by one token.
pub fn combineGeometry(c: Call) Geometry {
    return .{ .outputs = (c.n + 255) / 256, .pairs = c.rows };
}

pub const GroupArgs = extern struct { pairs: u32, experts: u32, cap: u32 };
pub const GroupedArgs = extern struct { k: u32, n: u32, topk: u32, cap: u32 };

pub const max_group_experts: u32 = 256;
pub const max_group_pairs: u32 = 32768;
pub const group_cap: u32 = 4096;

pub fn groupCheck(c: Call) !void {
    try check(c);
    if (c.experts > max_group_experts) return error.BadExpertShape;
    const pairs = std.math.mul(u32, c.rows, c.topk) catch return error.BadExpertShape;
    if (pairs > max_group_pairs) return error.BadExpertShape;
}

pub const w3_gu_arg_word: u32 = 0;
pub const w3_down_arg_word: u32 = 4;
pub const w3_work_word: u32 = 8;
pub const w3_meta_words: u32 = 512;

/// Build the Metal source header for TF_INK_EXL3_PREFILL_W6 (8KB-TG trellis-prefetched unrolled 0-ULP kernel).
pub fn prefillW6Source(gpa: std.mem.Allocator, halves: u8, const_cb: bool, source: []const u8) ![]u8 {
    var hbuf: [48]u8 = undefined;
    const hdef = if (halves != 0) try std.fmt.bufPrint(&hbuf, "#define TF_INK_UNITS_HALVES {d}u\n", .{halves}) else "";
    return std.fmt.allocPrint(gpa, "#define TF_INK_EXL3_PREFILL_W6 1\n{s}{s}{s}", .{
        if (const_cb) "#define TF_INK_UNITS_CONST_CB 1\n" else "",
        hdef,
        source,
    });
}
