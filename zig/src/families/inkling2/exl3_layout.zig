//! Which of the two validated EXL3 pack layouts a checkpoint holds, read from its header before any tensor is.
const std = @import("std");
const st = @import("core").safetensors;
const config = @import("config.zig");
const Codebook = @import("cuda").exl3.Codebook;

const prefix = "model.llm.";
const dense_names = [_][]const u8{ "wq_du", "wk_dv", "wv_dv", "wr_du", "wo_ud", "gate_attn" };

/// A whole mul1 pack (attention and head EXL3 too), or mcg routed experts beside the source's BF16 attention and head.
pub const Layout = enum { mul1, mcg_bf16 };

/// The language model's EXL3 groups, their codebook markers, and how its attention projections and head are stored.
pub const Census = struct {
    groups: usize = 0,
    marks: [2]usize = .{ 0, 0 },
    dense_exl3: usize = 0,
    dense_bf16: usize = 0,

    /// Counts one header entry; names outside the language model (drafter, vision tower) do not count.
    pub fn add(c: *Census, name: []const u8, dtype: st.DType) void {
        if (!std.mem.startsWith(u8, name, prefix)) return;
        const expert = std.mem.indexOf(u8, name, ".mlp.experts.") != null;
        if (std.mem.endsWith(u8, name, ".trellis")) {
            c.groups += 1;
            c.dense_exl3 += @intFromBool(!expert);
        } else if (dtype == .i32 and std.mem.endsWith(u8, name, ".mul1")) {
            c.marks[0] += 1;
        } else if (dtype == .i32 and std.mem.endsWith(u8, name, ".mcg")) {
            c.marks[1] += 1;
        } else if (dtype == .bf16 and dense(name)) {
            c.dense_bf16 += 1;
        }
    }

    /// Every tensor of an opened checkpoint, by its header's name and dtype.
    pub fn of(files: []const st.File) Census {
        var c: Census = .{};
        for (files) |*f| {
            var it = f.names.iterator();
            while (it.next()) |kv| c.add(kv.key_ptr.*, kv.value_ptr.dtype);
        }
        return c;
    }
};

fn dense(name: []const u8) bool {
    if (std.mem.eql(u8, name, prefix ++ "unembed.weight")) return true;
    if (!std.mem.startsWith(u8, name, prefix ++ "layers.")) return false;
    inline for (dense_names) |n| if (std.mem.endsWith(u8, name, ".attn." ++ n ++ ".weight")) return true;
    return false;
}

/// The layout the header holds for the codebook config.json declares; a refusal in `why` names what differs.
pub fn decide(book: Codebook, c: Census, why: *config.Why) !Layout {
    const mcg = switch (book) {
        .mul1 => false,
        .mcg => true,
        .inst3 => {
            why.set("config.json declares the 3inst codebook, which this family does not load", .{});
            return error.UnsupportedExl3;
        },
    };
    const names = [2][]const u8{ "mul1", "mcg" };
    const own = names[@intFromBool(mcg)];
    const other = c.marks[@intFromBool(!mcg)];
    if (other != 0) {
        why.set("config.json declares {s}, but {d} EXL3 groups carry {s} markers", .{ own, other, names[@intFromBool(!mcg)] });
        return error.UnsupportedExl3;
    }
    if (c.groups == 0 or c.marks[@intFromBool(mcg)] != c.groups) {
        why.set("{d} of {d} EXL3 groups carry the declared {s} marker", .{ c.marks[@intFromBool(mcg)], c.groups, own });
        return error.UnsupportedExl3;
    }
    const fits = if (mcg) c.dense_exl3 == 0 and c.dense_bf16 > 0 else c.dense_bf16 == 0 and c.dense_exl3 > 0;
    if (!fits) {
        const want = if (mcg) "keep their attention projections and head BF16" else "store their attention projections and head EXL3";
        why.set("{s} packs {s}; this one has {d} of them EXL3 and {d} BF16", .{ own, want, c.dense_exl3, c.dense_bf16 });
        return error.UnsupportedExl3;
    }
    return if (mcg) .mcg_bf16 else .mul1;
}
