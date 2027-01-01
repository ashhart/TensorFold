//! Row-concatenated FP8/BF16 linear weight fusion for Ling CUDA (KDA q+k+v, f+g, MLP gate+up).
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const config = @import("config.zig");
const proj = @import("weights_proj.zig");
const cuts = @import("weights_cut.zig");

const Reader = proj.Reader;
const Proj = proj.Proj;
const Span = cuts.Span;
const Tensor = core.checkpoint.Tensor;

pub const Kind = enum { none, fp8, bf16 };

/// Detect whether every module in `modules` shares an FP8 block-128 or BF16/FP16 layout fusible along rows.
pub fn fuseKind(ck: *core.Checkpoint, c: *const config.Config, modules: []const []const u8, n: usize, k: usize, cut: ?Span) !Kind {
    if (modules.len < 2 or k % cuda.qmmf.group != 0) return .none;
    const w = if (cut) |s| s.len() else n;
    if (w == 0) return .none;
    var kind: ?Kind = null;
    var b: [256]u8 = undefined;
    for (modules) |m| {
        if (c.format(m) == .nvfp4) return .none;
        const has_t = c.quant == .exl3 and ck.has(try std.fmt.bufPrint(&b, "{s}.trellis", .{m}));
        if (has_t) return .none;
        const cur: Kind = if (ck.has(try std.fmt.bufPrint(&b, "{s}.weight_scale_inv", .{m}))) .fp8 else .bf16;
        if (kind) |prev| {
            if (prev != cur) return .none;
        } else kind = cur;
    }
    const chosen = kind orelse return .none;
    if (chosen == .fp8) {
        if (w % cuda.fp8.block != 0 or k % cuda.fp8.block != 0 or n % cuda.fp8.block != 0) return .none;
        if (cut) |s| if (s.lo % cuda.fp8.block != 0 or s.hi % cuda.fp8.block != 0 or s.hi > n) return .none;
    }
    return chosen;
}

/// Concatenate `modules` (each [n, k] optionally row-sliced to `cut`) into one [modules.len * w, k] Proj.
pub fn loadFused(r: *Reader, label: []const u8, modules: []const []const u8, n: usize, k: usize, cut: ?Span) !?Proj {
    const kind = try fuseKind(r.ck, r.c, modules, n, k, cut);
    return switch (kind) {
        .none => null,
        .fp8 => try loadFp8Fused(r, label, modules, n, k, cut),
        .bf16 => try loadBf16Fused(r, label, modules, n, k, cut),
    };
}

fn loadFp8Fused(r: *Reader, label: []const u8, modules: []const []const u8, n: usize, k: usize, cut: ?Span) !Proj {
    const w = if (cut) |s| s.len() else n;
    const row0 = if (cut) |s| s.lo else 0;
    const total = modules.len * w;
    const nb_src = n / cuda.fp8.block;
    const nb_w = w / cuda.fp8.block;
    const kb = k / cuda.fp8.block;
    const sc_lo = row0 / cuda.fp8.block;

    const joined_w = try r.gpa.alloc(u8, total * k);
    defer r.gpa.free(joined_w);
    const joined_sc = try r.gpa.alloc(f32, modules.len * nb_w * kb);
    defer r.gpa.free(joined_sc);

    var b: [256]u8 = undefined;
    for (modules, 0..) |m, idx| {
        const wt = try r.ck.get(try std.fmt.bufPrint(&b, "{s}.weight", .{m}));
        if (!wt.is(.f8_e4m3, &.{ n, k })) return error.UnexpectedTensor;
        const st = try r.ck.get(try std.fmt.bufPrint(&b, "{s}.weight_scale_inv", .{m}));
        if (!st.is(.f32, &.{ nb_src, kb })) return error.UnexpectedTensor;
        @memcpy(joined_w[idx * w * k ..][0 .. w * k], wt.bytes[row0 * k ..][0 .. w * k]);
        const sc_bytes = nb_w * kb * 4;
        @memcpy(std.mem.sliceAsBytes(joined_sc[idx * nb_w * kb ..][0 .. nb_w * kb]), st.bytes[sc_lo * kb * 4 ..][0..sc_bytes]);
    }
    return r.fp8Of(label, joined_w, joined_sc, total, k, 0, 0, total, k);
}

fn loadBf16Fused(r: *Reader, label: []const u8, modules: []const []const u8, n: usize, k: usize, cut: ?Span) !Proj {
    const w = if (cut) |s| s.len() else n;
    const row0 = if (cut) |s| s.lo else 0;
    const total = modules.len * w;
    var host: std.ArrayList(u8) = .empty;
    defer host.deinit(r.gpa);
    try host.ensureTotalCapacity(r.gpa, total * k * 2);

    var b: [256]u8 = undefined;
    for (modules) |m| {
        const t = try r.ck.get(try std.fmt.bufPrint(&b, "{s}.weight", .{m}));
        if (!(t.is(.bf16, &.{ n, k }) or (r.c.quant == .exl3 and t.is(.f16, &.{ n, k })))) return error.UnexpectedTensor;
        var u = t;
        const row_bytes = t.bytes.len / n;
        u.bytes = t.bytes[row0 * row_bytes ..][0 .. w * row_bytes];
        u.shape[0] = w;
        try proj.append(r.gpa, &host, u, .bf16);
    }
    var u: Tensor = undefined;
    u.dtype = .bf16;
    u.rank = 2;
    u.shape = .{ total, k, 0, 0, 0 };
    u.bytes = host.items;
    return r.bf16Of(label, u, total, k);
}

test "weights_fuse: fuseKind rejects unaligned FP8 cuts and mismatched formats" {
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    // Minimal two-tensor FP8 checkpoint with 128x128 matrices.
    const head =
        \\{"a.weight":{"dtype":"F8_E4M3","shape":[128,128],"data_offsets":[0,16384]},
        \\"a.weight_scale_inv":{"dtype":"F32","shape":[1,1],"data_offsets":[16384,16388]},
        \\"b.weight":{"dtype":"F8_E4M3","shape":[128,128],"data_offsets":[16388,32772]},
        \\"b.weight_scale_inv":{"dtype":"F32","shape":[1,1],"data_offsets":[32772,32776]}}
    ;
    var len: [8]u8 = undefined;
    std.mem.writeInt(u64, &len, head.len, .little);
    const payload = try std.testing.allocator.alloc(u8, 32776);
    defer std.testing.allocator.free(payload);
    @memset(payload, 0);
    const file = try std.mem.concat(std.testing.allocator, u8, &.{ &len, head, payload });
    defer std.testing.allocator.free(file);
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = file });
    const dir = try tmp.dir.realPathFileAlloc(io, ".", std.testing.allocator);
    defer std.testing.allocator.free(dir);
    var ck = try core.Checkpoint.openModel(std.testing.allocator, io, dir);
    defer ck.close();
    var why: config.Why = .{};
    var c = try config.parse(std.testing.allocator, @embedFile("fixtures/config.json"), &why);
    c.quant = .fp8_block128;
    try std.testing.expectEqual(Kind.fp8, try fuseKind(&ck, &c, &.{ "a", "b" }, 128, 128, null));
    try std.testing.expectEqual(Kind.none, try fuseKind(&ck, &c, &.{ "a", "b" }, 128, 128, .{ .lo = 0, .hi = 64 }));
}
