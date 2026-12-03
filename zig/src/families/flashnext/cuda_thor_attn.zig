//! AGX Thor's (sm_110) prompt attention rows (thor_attn.cu): the Thor Python recipe's _row_attn order (one online
//! softmax over a row's whole key list in 64-key tiles, no chunk merge) at _row_attn's resource shape (4 warps, 3 CTAs a
//! multiprocessor), one CTA a row and KV head, each warp loading its own key rows and value columns by cp.async into its
//! own two slots. It replaces fn_attn_fused (512-key chunks of 32-key tiles, merged), so the bits change: gated by G-A on
//! real rows and the served quality rule. On real rows its output equals _row_attn's (s18-r1..r3: G-A x1.020 of
//! fn_attn_fused's error, the same as _row_attn's) at 0.59-0.62x fn_attn_fused's time a 256-row call (1.11-1.16 ms at
//! 32k vs _row_attn 1.01-1.04). Served gate s18-r4 (A = TF_THOR_ATTN=1 on 724bf698 vs O = fn_attn_fused): quality rule
//! PASS (teacher-forced agreement and KL CIs span 0, free-run splits inside the band), +5.6% / +6.5% at 8k / 32k, KV
//! room 27.4 GiB. The default on compute capability 11.0 for attnRows' fused launches (prompt passes) on unpaged caches;
//! TF_THOR_ATTN=0 (the kill switch), paged caches, any other GPU or build keep fn_attn_fused.
const std = @import("std");
const cuda = @import("cuda");
const wt = @import("cuda_prompt_wt.zig");

pub const env = "TF_THOR_ATTN";
pub const capability = 110;
pub const symbol = "tf_thor_attn";
pub const threads: u32 = 128;

/// thor_attn::smem_bytes: 4 warps' key slots (16 rows of 528 bytes) and value slots (64 rows of 144 bytes), the 16 x 72
/// bf16 probability tile, 4 warps' 64 key ids. Three CTAs a multiprocessor with the 512 static bytes.
pub const smem: u32 = 4 * (16 * 528 + 64 * 144) + 16 * 72 * 2 + 4 * 64 * 4;

/// On unless TF_THOR_ATTN=0 (the kill switch: fn_attn_fused).
pub fn wanted(v: ?[]const u8) bool {
    return if (v) |s| !std.mem.eql(u8, s, "0") else true;
}

pub const ThorAttn = struct {
    mod: cuda.Module,
    f: cuda.Function,

    /// The kernel on compute capability 11.0 unless TF_THOR_ATTN=0; null otherwise.
    pub fn load(d: *const cuda.Driver) !?ThorAttn {
        if (!wanted(if (std.c.getenv(env)) |v| std.mem.span(v) else null)) return null;
        if (!cuda.kernels.available or cuda.kernels.thor_attn.len == 0) return null;
        if ((try d.capability(0)) != capability) return null;
        if (wt.head_dim != 256 or wt.q_heads / wt.kv_heads > 16 or wt.index_idw % 4 != 0) return null;
        var mod = try cuda.Module.load(d, cuda.kernels.thor_attn);
        errdefer mod.unload();
        const f = try mod.function(symbol);
        try f.allowDynamicShared(smem);
        return .{ .mod = mod, .f = f };
    }

    pub fn unload(t: *ThorAttn) void {
        t.mod.unload();
    }

    /// fn_attn_fused's launch (Glue.attnFused, unpaged) for `rows` rows from the positions at `pos`: OUT bf16 rows.
    pub fn run(t: ThorAttn, stream: cuda.Stream, q: u64, kc: u64, vc: u64, pos: u64, out: u64, ids: u64, nk: u64, sparse: u64, rows: usize, kv: usize) !void {
        if (rows == 0) return;
        var a: cuda.Args = .{};
        for ([_]u64{ q, kc, vc, pos, out, ids, nk, sparse }) |p| a.add(p);
        for ([_]usize{ wt.q_heads, kv, wt.q_heads / kv }) |v| a.add(@as(c_int, @intCast(v)));
        a.add(@as(f32, 0.0625));
        a.add(@as(c_int, @intCast(wt.index_idw)));
        a.add(@as(c_int, 1));
        const cfg: cuda.Config = .{ .grid = .{ .x = @intCast(rows), .y = @intCast(kv), .z = 1 }, .block = .{ .x = threads }, .shared = smem };
        try cuda.launch.launch(t.f, cfg, stream, &a);
    }
};

test "TF_THOR_ATTN: on by default, only 0 turns it off" {
    try std.testing.expect(wanted(null));
    try std.testing.expect(wanted("1"));
    try std.testing.expect(!wanted("0"));
}

test "the shared bytes fit three CTAs on an sm_110 multiprocessor (228 KiB, 1 KiB reserved a CTA, 512 static)" {
    try std.testing.expectEqual(@as(u32, 73984), smem);
    try std.testing.expect(3 * (smem + 512 + 1024) <= 228 * 1024);
}
