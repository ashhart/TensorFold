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
pub const cuts_env = "TF_THOR_GDN_CUTS";
pub const two_head_env = "TF_THOR_GDN_2H";
pub const fast_u_env = "TF_THOR_GDN_FAST_U";
pub const capability = 110;
/// Four chain warps (a thread a state row) and eight prep warps.
pub const threads = 384;
/// thor_gdn.cu's shared bytes: two 80 KiB operand stages, the prep's scratch, the read-outs, gates and barriers.
pub const smem: u32 = 222320;
/// Two-value-head-per-CTA (16 CTAs = 1 wave on 20 SMs) shared bytes: smem + 768 B for head 1's lam/cum/bet.
pub const smem_2h: u32 = smem + 3 * 64 * 4;

/// On unless TF_THOR_GDN=0 (the kill switch: fn_gdn_fused).
pub fn wanted(v: ?[]const u8) bool {
    return if (v) |s| !std.mem.eql(u8, s, "0") else true;
}

/// Split marked prompt passes across tcgen05 segments unless TF_THOR_GDN_CUTS=0.
pub fn cutsWanted(v: ?[]const u8) bool {
    return if (v) |s| !std.mem.eql(u8, s, "0") else true;
}

/// Use 2 value heads per key head (16 CTAs on 20 SMs = 1 wave, bit-exact) for nv == 32 unless TF_THOR_GDN_2H=0.
pub fn twoHeadWanted(v: ?[]const u8) bool {
    return if (v) |s| !std.mem.eql(u8, s, "0") else true;
}

/// Opt-in single-fp16 U^T Group-2 MMA path (TF_THOR_GDN_FAST_U=1, default off).
pub fn fastUWanted(v: ?[]const u8) bool {
    return if (v) |s| std.mem.eql(u8, s, "1") else false;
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
    cuts_on: bool = true,
    grid_x: u32 = gdn.nv,
    shared_bytes: u32 = smem,

    /// The kernel on compute capability 11.0 unless TF_THOR_GDN=0; null otherwise.
    pub fn load(d: *const cuda.Driver) !?ThorGdn {
        if (!wanted(if (std.c.getenv(env)) |v| std.mem.span(v) else null)) return null;
        if (!cuda.kernels.available or cuda.kernels.thor_gdn.len == 0) return null;
        if ((try d.capability(0)) != capability) return null;
        if (gdn.nk != 16 or (gdn.nv != 48 and gdn.nv != 32)) return null;
        const sfx: [:0]const u8 = if (gdn.nv == 32) "_v32" else "";
        var mod = try cuda.Module.load(d, cuda.kernels.thor_gdn);
        errdefer mod.unload();
        const use_2h = gdn.nv == 32 and twoHeadWanted(if (std.c.getenv(two_head_env)) |v| std.mem.span(v) else null);
        const fast_u = use_2h and fastUWanted(if (std.c.getenv(fast_u_env)) |v| std.mem.span(v) else null);
        var f: cuda.Function = undefined;
        var grid_x: u32 = gdn.nv;
        var shared_bytes: u32 = smem;
        if (use_2h) {
            const sym: [:0]const u8 = if (fast_u) "tf_thor_gdn_v32_2h_fastu" else "tf_thor_gdn_v32_2h";
            if (mod.function(sym)) |f2| {
                try f2.allowDynamicShared(smem_2h);
                f = f2;
                grid_x = gdn.nk;
                shared_bytes = smem_2h;
            } else |_| {
                f = try mod.function("tf_thor_gdn" ++ sfx);
                try f.allowDynamicShared(smem);
            }
        } else {
            f = try mod.function("tf_thor_gdn" ++ sfx);
            try f.allowDynamicShared(smem);
        }
        const cuts_on = cutsWanted(if (std.c.getenv(cuts_env)) |v| std.mem.span(v) else null);
        return .{
            .mod = mod,
            .f = f,
            .qk = try mod.function("tf_thor_gdn_qk" ++ sfx),
            .cuts_on = cuts_on,
            .grid_x = grid_x,
            .shared_bytes = shared_bytes,
        };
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
        try cuda.launch.launch(t.f, .{ .grid = .{ .x = t.grid_x }, .block = .{ .x = threads }, .shared = t.shared_bytes }, stream, &a);
    }

    /// Run a lone prompt pass (with 0, 1, or 2 prompt-cache marks in `in.cuts`) by splitting at marks across tcgen05
    /// segments (>= 64 rows) and fn_gdn_fused tails (< 64 rows). Each mark's shifted conv window is already at `c.conv`.
    pub fn launchCuts(t: ThorGdn, fallback: cuda.Function, stream: cuda.Stream, in: fused.In, rows: usize, out: u64, xs: u64, qk: u64) !void {
        var active: [2]fused.Cut = undefined;
        var nc: usize = 0;
        for (in.cuts) |c| {
            if (c.row == 0) continue;
            if (!t.cuts_on or c.conv == 0 or c.state == 0 or c.row > rows) return fused.launch(fallback, stream, in, rows, out, xs);
            active[nc] = c;
            nc += 1;
        }
        if (nc == 0) {
            if (rows >= 64) return t.launch(stream, in, rows, out, xs, qk);
            return fused.launch(fallback, stream, in, rows, out, xs);
        }
        if (nc == 2 and active[1].row < active[0].row) std.mem.swap(fused.Cut, &active[0], &active[1]);
        const state_bytes: usize = gdn.nv * gdn.dv * gdn.dk * 4;
        var start: usize = 0;
        var cur_state = in.state;
        var cur_conv = in.conv;
        for (active[0..nc]) |c| {
            const stop: usize = c.row;
            if (stop == start) {
                if (c.state != cur_state) try stream.d.check(stream.d.api.cuMemcpyDtoDAsync_v2(c.state, cur_state, state_bytes, stream.handle), "cuMemcpyDtoDAsync");
                cur_conv = c.conv;
                continue;
            }
            const len = stop - start;
            var seg = in;
            seg.proj = in.proj + start * gdn.proj_width * 2;
            seg.conv = cur_conv;
            seg.state = cur_state;
            seg.state_out = c.state;
            seg.cuts = .{ .{}, .{} };
            const o_off = out + start * gdn.value_dim * 2;
            const x_off = xs + start * (gdn.value_dim / 32) * 4;
            if (len >= 64) try t.launch(stream, seg, len, o_off, x_off, qk) else try fused.launch(fallback, stream, seg, len, o_off, x_off);
            start = stop;
            cur_state = c.state;
            cur_conv = c.conv;
        }
        if (start < rows) {
            const len = rows - start;
            var seg = in;
            seg.proj = in.proj + start * gdn.proj_width * 2;
            seg.conv = cur_conv;
            seg.state = cur_state;
            seg.state_out = in.state_out;
            seg.cuts = .{ .{}, .{} };
            const o_off = out + start * gdn.value_dim * 2;
            const x_off = xs + start * (gdn.value_dim / 32) * 4;
            if (len >= 64) try t.launch(stream, seg, len, o_off, x_off, qk) else try fused.launch(fallback, stream, seg, len, o_off, x_off);
        } else if (in.state_out != cur_state) {
            try stream.d.check(stream.d.api.cuMemcpyDtoDAsync_v2(in.state_out, cur_state, state_bytes, stream.handle), "cuMemcpyDtoDAsync");
        }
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

test "TF_THOR_GDN_2H and smem_2h fit within Thor 227 KiB dynamic shared limit" {
    try std.testing.expect(twoHeadWanted(null));
    try std.testing.expect(twoHeadWanted("1"));
    try std.testing.expect(!twoHeadWanted("0"));
    try std.testing.expect(!fastUWanted(null));
    try std.testing.expect(fastUWanted("1"));
    try std.testing.expect(!fastUWanted("0"));
    try std.testing.expectEqual(@as(u32, 223088), smem_2h);
    try std.testing.expect(smem_2h <= 227 * 1024);
}
