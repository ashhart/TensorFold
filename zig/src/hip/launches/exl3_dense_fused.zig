//! Fused EXL3 dense prefill epilogues (HC write + part_sq, residual add, gated add; exl3_dense_fused.hip).

const std = @import("std");
const Launcher = @import("../launches.zig").Launcher;
const Module = @import("../module.zig").Module;
const Function = @import("../module.zig").Function;
const exl3 = @import("exl3.zig");
const pre = @import("exl3_prefill.zig");
const util = @import("util.zig");

const S = util.S;
const Args = util.Args;
const Error = util.Error;
const dim = util.dim;
const cdiv = util.cdiv;
const invalid = util.invalid;

pub const widths = exl3.widths;
pub const dense_bm: usize = 256;

pub const Fns = struct {
    dense_fused: [widths.len]Function,
    dense_fused_wide: Function,

    pub fn load(mod: Module) Error!Fns {
        var f: Fns = .{
            .dense_fused = undefined,
            .dense_fused_wide = try mod.function("tf_exl3_dense_fused_wide"),
        };
        inline for (widths, 0..) |k2, i| {
            f.dense_fused[i] = try mod.function(std.fmt.comptimePrint("tf_exl3_dense_fused_k{d}", .{k2}));
        }
        return f;
    }
};

pub const EpiMode = enum(c_int) {
    residual_add = 0,
    hc_write = 1,
    gated_add = 2,
};

pub const DenseFusedArgs = extern struct {
    xh: u64,
    t: u64,
    stride_k: i64,
    stride_nb: i64,
    svh: u64,
    rinv: u64,
    out: u64,
    aux: u64,
    row_gate: u64,
    part_sq: u64,
    kind: c_int,
    epi_mode: c_int,
    streams: c_int,
    gate_stride: c_int,
    gate_off: c_int,
    m: c_int,
    k: c_int,
    n: c_int,
    m0: c_int,
    m_count: c_int,
    nb0: c_int,
    h_row_stride: c_int = 0,
    h_stream_stride: c_int = 0,
};

pub fn validateDenseFused(args: DenseFusedArgs) Error!void {
    if (!exl3.fits(@intCast(args.m), @intCast(args.k), @intCast(args.n)) or args.m_count <= 0)
        return invalid("exl3 dense_fused shape");
    if (args.epi_mode < 0 or args.epi_mode > 2 or args.kind < 0 or args.kind > 2)
        return invalid("exl3 dense_fused mode");
    if (args.epi_mode == @backingInt(EpiMode.hc_write) and (args.streams <= 0 or args.streams > 8 or args.kind == 0))
        return invalid("exl3 dense_fused hc");
}

/// Fused EXL3 dense prefill GEMM with HC write, residual add, or row-gated add epilogue and optional rinv scaling.
pub fn denseFused(l: *const Launcher, halves: u32, args: DenseFusedArgs, nb_count: usize, s: S) Error!void {
    const wi = exl3.widthIndex(halves) orelse return invalid("exl3 dense_fused width");
    if (nb_count == 0) return invalid("exl3 dense_fused shape");
    try validateDenseFused(args);
    var a: Args = .{};
    try a.add(args);
    const m_blocks = cdiv(@as(usize, @intCast(args.m_count)), dense_bm);
    try l.go(l.exl3_fused.dense_fused[wi], dim(nb_count, m_blocks, 1), dim(256, 1, 1), 0, s, &a);
}

/// `denseFused` sliced along M first (preserving full N grid to avoid MES cliff on K=4096 out_proj).
pub fn denseFusedSubMs(l: *const Launcher, halves: u32, args: DenseFusedArgs, s: S) Error!usize {
    const m_total: usize = @intCast(args.m_count);
    const n: usize = @intCast(args.n);
    const n_blocks: usize = n / 128;
    const k: usize = @intCast(args.k);
    const out_b: usize = if (args.epi_mode == @backingInt(EpiMode.hc_write))
        @as(usize, @intCast(args.streams)) * 4
    else if (args.kind == 0) 4 else 2;
    const m_slice = pre.subMsRowSlice(m_total, n, k, halves, out_b, dense_bm, pre.sub_ms_target);
    var launches: usize = 0;
    var r: usize = @intCast(args.m0);
    const r_end = r + m_total;
    while (r < r_end) : (r += m_slice) {
        var cur = args;
        cur.m0 = @intCast(r);
        cur.m_count = @intCast(@min(m_slice, r_end - r));
        try denseFused(l, halves, cur, n_blocks, s);
        launches += 1;
    }
    return launches;
}

test "exl3 dense_fused: ABI size fits launch args" {
    try std.testing.expect(@sizeOf(DenseFusedArgs) <= Args.max_bytes);
}
