//! AGX Thor's (sm_110) prompt DeltaNet block on tcgen05 (thor_gdn.cu): the chunked delta rule (64-row chunks, the state's
//! GEMMs on tcgen05 with fp16 hi + lo state, the rest fp16 operands with fp32 sums), the front and the gated norm fused,
//! one CTA a value head, after tf_thor_gdn_qk (a pre-pass: q and k of every key head once, into the q rows' scratch the
//! fused path leaves unused). It takes fn_gdn_fused's launches (a lone stream's pass of 64 rows or more) with the same
//! inputs and outputs, so nothing else changes. The default on compute capability 11.0 (gated: G-A on real activations and the
//! served quality rule); TF_THOR_GDN=0, any other GPU or build keeps fn_gdn_fused. It changes bits (fp16 operands, the
//! chunked sums).
const std = @import("std");
const cuda = @import("cuda");
const gdn = @import("cuda_gdn.zig");
const fused = @import("cuda_gdn_fused.zig");
const eps = @import("cuda_prompt_wt.zig").eps;

pub const env = "TF_THOR_GDN";
pub const capability = 110;
/// Four chain warps (a thread a state row) and eight prep warps.
pub const threads = 384;
/// thor_gdn.cu's shared bytes: two 80 KiB operand stages, the prep's scratch, the read-outs, gates and barriers.
pub const smem: u32 = 222320;

/// On unless TF_THOR_GDN=0 (the kill switch: fn_gdn_fused).
pub fn wanted(v: ?[]const u8) bool {
    return if (v) |s| !std.mem.eql(u8, s, "0") else true;
}

/// tf_thor_gdn_qk's bytes for `rows` rows: q and k bf16 of every key head ([q | k][nk][rows][dk]); fits the scratch's
/// fp32 q rows (rows x nk x dk x 4 bytes).
pub fn qkBytes(rows: usize) usize {
    return 2 * gdn.nk * rows * gdn.dk * 2;
}

pub const ThorGdn = struct {
    mod: cuda.Module,
    f: cuda.Function,
    qk: cuda.Function,

    /// The kernel on compute capability 11.0 unless TF_THOR_GDN=0; null otherwise.
    pub fn load(d: *const cuda.Driver) !?ThorGdn {
        if (!wanted(if (std.c.getenv(env)) |v| std.mem.span(v) else null)) return null;
        if (!cuda.kernels.available or cuda.kernels.thor_gdn.len == 0) return null;
        if ((try d.capability(0)) != capability) return null;
        if (gdn.nk != 16 or (gdn.nv != 48 and gdn.nv != 32)) return null;
        const sfx: [:0]const u8 = if (gdn.nv == 32) "_v32" else "";
        var mod = try cuda.Module.load(d, cuda.kernels.thor_gdn);
        errdefer mod.unload();
        const f = try mod.function("tf_thor_gdn" ++ sfx);
        try f.allowDynamicShared(smem);
        return .{ .mod = mod, .f = f, .qk = try mod.function("tf_thor_gdn_qk" ++ sfx) };
    }

    pub fn unload(t: *ThorGdn) void {
        t.mod.unload();
    }

    /// fn_gdn_fused's launch (cuda_gdn_fused.launch) on tcgen05: out and xs, the state from in.state to in.state_out;
    /// qk = qkBytes(rows) of device scratch for the pre-pass (the scratch's fp32 q rows: unused on the fused path).
    pub fn launch(t: ThorGdn, stream: cuda.Stream, in: fused.In, rows: usize, out: u64, xs: u64, qk: u64) !void {
        const r: c_int = @intCast(rows);
        var p: cuda.Args = .{};
        for ([_]u64{ in.proj, in.conv, in.cw }) |v| p.add(v);
        p.add(r);
        p.add(qk);
        const halves: u32 = @intCast(2 * ((rows + 63) / 64));
        try cuda.launch.launch(t.qk, .{ .grid = .{ .x = halves, .y = gdn.nk }, .block = .{ .x = 128 } }, stream, &p);
        var a: cuda.Args = .{};
        for ([_]u64{ in.proj, in.conv, in.cw, in.a_log, in.dt, in.state, in.state_out }) |v| a.add(v);
        a.add(r);
        a.add(in.norm);
        a.add(eps);
        for ([_]u64{ out, xs, qk }) |v| a.add(v);
        try cuda.launch.launch(t.f, .{ .grid = .{ .x = gdn.nv }, .block = .{ .x = threads }, .shared = smem }, stream, &a);
    }
};

test "the pre-pass's q and k fit the scratch's fp32 q rows" {
    for ([_]usize{ 64, 7680, 16384 }) |rows| try std.testing.expect(qkBytes(rows) <= rows * gdn.nk * gdn.dk * 4);
}

test "TF_THOR_GDN: on by default, only 0 turns it off" {
    try std.testing.expect(wanted(null));
    try std.testing.expect(wanted("1"));
    try std.testing.expect(!wanted("0"));
}
