//! Planted controls for LFM2's shared-round kernels: lfm2.metal's text with one fault, which one gate must report.
const std = @import("std");
const contract = @import("contract");
const sources = @import("kernel_sources");

pub const Mutation = enum {
    none,
    argmax_last_tie,
    argmax_no_flag,
    argmax_flush_subnormal,
    conv_first_state,
    attention_first_cache,
    tap_packed_rows,
    tap_clobbers_column,

    pub fn name(m: Mutation) []const u8 {
        return switch (m) {
            .none => "",
            .argmax_last_tie => "control: metal lfm2 argmax, a tie goes to the highest id",
            .argmax_no_flag => "control: metal lfm2 argmax, a nonfinite logit is not flagged",
            .argmax_flush_subnormal => "control: metal lfm2 argmax, subnormal logits flush to zero",
            .conv_first_state => "control: metal lfm2 stream conv, every stream reads the first stream's state",
            .attention_first_cache => "control: metal lfm2 stream attention, every stream writes the first stream's cache",
            .tap_packed_rows => "control: metal lfm2 tap copy, rows packed at the hidden size, not the taps' row",
            .tap_clobbers_column => "control: metal lfm2 tap copy, a column of another tap is overwritten",
        };
    }

    /// The gate that must go red.
    pub fn gate(m: Mutation) ?contract.gates.Gate {
        return switch (m) {
            .none => null,
            .argmax_no_flag => .nonfinite,
            else => .shapes,
        };
    }

    const Edit = struct { from: []const u8, to: []const u8 };

    fn edit(m: Mutation) Edit {
        return switch (m) {
            .none => unreachable,
            .argmax_last_tie => .{ .from = "(ov == bv && oi < bi)", .to = "(ov == bv && oi > bi)" },
            .argmax_no_flag => .{ .from = "if ((u & 0x7f80u) == 0x7f80u) bad = 1u;", .to = "if (false) bad = 1u;" },
            .argmax_flush_subnormal => .{
                .from = "const uint ord = (u & 0x8000u) ? (0x10000u - u) : (u ^ 0x8000u);",
                .to = "const uint ord = ((u & 0x7f80u) == 0u) ? 0x8000u : ((u & 0x8000u) ? (0x10000u - u) : (u ^ 0x8000u));",
            },
            .conv_first_state => .{ .from = "lfm2_conv_row(bcx + size_t(s.base) * 3 * D, s.conv,", .to = "lfm2_conv_row(bcx + size_t(s.base) * 3 * D, segs[0].conv," },
            .attention_first_cache => .{ .from = "queries + b * QH * HD, s.keys, s.values,", .to = "queries + b * QH * HD, segs[0].keys, segs[0].values," },
            .tap_packed_rows => .{ .from = "(taps + size_t(i.y) * at.x + at.y))[i.x]", .to = "(taps + size_t(i.y) * D + at.y))[i.x]" },
            .tap_clobbers_column => .{ .from = "[i.x] = from[i.x];\n}\n", .to = "[i.x] = from[i.x];\n  *(device bfloat*)(taps + size_t(i.y) * at.x) = 0;\n}\n" },
        };
    }
};

/// lfm2.metal's text as built for the kernel under test; a control's one edit must change it, or it proves nothing.
pub fn source(a: std.mem.Allocator, m: Mutation) ![]const u8 {
    return edited(a, m, sources.lfm2);
}

/// `text` with the control's one edit: LFM3's ops.metal carries lfm2_argmax's body as lfm3_argmax, and its controls.
pub fn edited(a: std.mem.Allocator, m: Mutation, text: []const u8) ![]const u8 {
    if (m == .none) return text;
    const e = m.edit();
    if (std.mem.indexOf(u8, text, e.from) == null) return error.ControlEditMissing;
    return std.mem.replaceOwned(u8, a, text, e.from, e.to);
}
