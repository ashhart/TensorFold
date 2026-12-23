//! NemoChonk DSA's planted controls: the served source with one fault edited into one kernel's body.
const std = @import("std");
const contract = @import("contract");
const sources = @import("nemochonk_metal");
const g = contract.gates;
const Kind = contract.nemochonk_dsa_ref.Kind;

pub const Ctl = enum { none, nan_dropped, inf_dropped, last_dropped, index_ignored, fp16_sums, write_past };

/// The gate a control must turn red.
pub fn gate(ctl: Ctl) ?g.Gate {
    return switch (ctl) {
        .none => null,
        .nan_dropped, .inf_dropped => .nonfinite,
        .last_dropped, .index_ignored => .shapes,
        .fp16_sums => .sums,
        .write_past => .repeat,
    };
}

/// The merge reads no key index.
pub fn applies(kind: Kind, ctl: Ctl) bool {
    return kind != .merge or ctl != .index_ignored;
}

pub fn symbol(kind: Kind) []const u8 {
    return switch (kind) {
        .direct => "nc_dsa_mqa_direct",
        .attend => "nc_dsa_mqa_attend",
        .merge => "nc_dsa_mqa_merge",
    };
}

pub fn label(kind: Kind, ctl: Ctl) []const u8 {
    return switch (kind) {
        inline else => |k| switch (ctl) {
            inline else => |x| "metal nemochonk dsa " ++ @tagName(k) ++ " " ++ comptime switch (x) {
                .none => symbol(k),
                .nan_dropped => "control: NaN dropped",
                .inf_dropped => "control: infinities dropped",
                .last_dropped => if (k == .merge) "control: the last split dropped" else "control: the last key dropped",
                .index_ignored => "control: the key index ignored",
                .fp16_sums => if (k == .merge) "control: merge sums in fp16" else "control: QK dots in fp16",
                .write_past => "control: writes past its output",
            },
        },
    };
}

/// The line a control replaces in its kernel, and what it puts there.
fn edit(kind: Kind, ctl: Ctl) [2][]const u8 {
    const query = "q0[i] = float(q_base[h0 * HEAD_DIM + d]) * MQA_SCALE;";
    const value = "acc = fma(base[s * p_stride + t], w, acc);";
    const stored = "* HEAD_DIM + t] = bfloat(acc * (ltot > 0.0f ? (1.0f / ltot) : 0.0f));";
    if (kind == .merge) return switch (ctl) {
        .nan_dropped => .{ value, "const float x = base[s * p_stride + t]; acc = fma(isnan(x) ? 0.0f : x, w, acc);" },
        .inf_dropped => .{ value, "const float x = base[s * p_stride + t]; acc = fma(isinf(x) ? 0.0f : x, w, acc);" },
        .last_dropped => .{ "if (ls > 0.0f) {", "if (ls > 0.0f && s + 1u < a.splits) {" },
        .fp16_sums => .{ value, "acc = float(half(base[s * p_stride + t] * w) + half(acc));" },
        .write_past => .{ stored, stored ++ " if (r == 0 && h == 0 && t == 0) out[ulong(a.rows) * a.n_heads * HEAD_DIM] = bfloat(0);" },
        .none, .index_ignored => unreachable,
    };
    return switch (ctl) {
        .nan_dropped => .{ query, query ++ " if (isnan(q0[i])) q0[i] = 0.0f;" },
        .inf_dropped => .{ query, query ++ " if (isinf(q0[i])) q0[i] = 0.0f;" },
        .last_dropped => .{ "const uint n_keys = sparse ? a.topk : c_end;", "const uint n_keys = (sparse ? a.topk : c_end) - 1u;" },
        .index_ignored => .{ "const uint key_pos = sparse ? idx_row[idx] : idx;", "const uint key_pos = idx;" },
        .fp16_sums => .{ "s0 = fma(q0[i], kd, s0);", "s0 = float(half(q0[i]) * half(kd) + half(s0));" },
        .write_past => if (kind == .direct)
            .{ "y0[i] = bfloat(acc0[i] * inv0);", "y0[i] = bfloat(acc0[i] * inv0); if (r == 0 && t == 0 && i == 0) out[ulong(a.rows) * a.n_heads * HEAD_DIM] = bfloat(0);" }
        else
            .{ "p0[lane * 8 + i] = acc0[i];", "p0[lane * 8 + i] = acc0[i]; if (r == 0 && split == 0 && t == 0 && i == 0) partial[ulong(a.rows) * a.n_heads * a.splits * p_stride] = 0.0f;" },
        .none => unreachable,
    };
}

/// The served source, or it with the control's fault in its own kernel and every other kernel as served.
pub fn source(a: std.mem.Allocator, kind: Kind, ctl: Ctl) ![]u8 {
    const text = sources.dsa;
    if (ctl == .none) return a.dupe(u8, text);
    const e = edit(kind, ctl);
    var name: [32]u8 = undefined;
    const from = std.mem.indexOf(u8, text, try std.fmt.bufPrint(&name, "void {s}(", .{symbol(kind)})) orelse return error.ControlNotPlanted;
    const to = std.mem.indexOfPos(u8, text, from, "\n}\n") orelse return error.ControlNotPlanted;
    if (std.mem.count(u8, text[from..to], e[0]) != 1) return error.ControlNotPlanted;
    const at = std.mem.indexOfPos(u8, text, from, e[0]).?;
    return std.mem.concat(a, u8, &.{ text[0..at], e[1], text[at + e[0].len ..] });
}
