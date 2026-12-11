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
const Pg = @import("cuda_glue.zig").Pg;

pub const env = "TF_THOR_ATTN";
pub const tc_env = "TF_THOR_ATTN_TC";
pub const bf16_kv_env = "TF_THOR_ATTN_BF16_KV";
pub const default_bf16_kv_max_keys: usize = 36864;
pub const capability = 110;
pub const symbol = "tf_thor_attn";
pub const union_d8_symbol = "tf_thor_union_d8";
pub const tc_d8_symbol = "tf_thor_attn_tc_d8";
pub const tc_d8_kv4_symbol = "tf_thor_attn_tc_d8_kv4";
pub const tc_d8_kv4_paged_symbol = "tf_thor_attn_tc_d8_kv4_paged";
pub const kv4_dequant_symbol = "tf_thor_kv4_dequant_range";
pub const kv4_dequant_paged_symbol = "tf_thor_kv4_dequant_range_paged";
pub const threads: u32 = 128;

/// thor_attn::smem_bytes: 4 warps' key slots (16 rows of 528 bytes) and value slots (64 rows of 144 bytes), the 16 x 72
/// bf16 probability tile, 4 warps' 64 key ids. Three CTAs a multiprocessor with the 512 static bytes.
pub const smem: u32 = 4 * (16 * 528 + 64 * 144) + 16 * 72 * 2 + 4 * 64 * 4;

// Native sm_110a tcgen05 16-row union-paged QSA geometry (G = 8, HD = 256, full 1M = 1,048,576-key context).
pub const tc_gr: usize = 16;
pub const tc_max_rows: usize = 1024;
pub const tc_min_rows: usize = 16;
pub const tc_key_reach: usize = 1048576;
pub const tc_umax: usize = 8208;
pub const tc_bw: usize = 1028;
pub const tc_union_threads: u32 = 512;
pub const tc_union_smem: u32 = 8192 * 4 + 8192 * 4 + tc_gr * tc_bw * 4 + 16 * 4;
pub const tc_fwd_threads: u32 = 288;
pub const tc_fwd_smem: u32 = (3 + 2) * (64 * 256 * 2) + 2 * (128 * 64 * 2) + 19 * 8 + 16;
pub const tc_fwd_kv4_smem: u32 = ((tc_fwd_smem + 127) & ~@as(u32, 127)) + 2 * (64 * 144) + 4 * 16 * 8 + 4 * 16;

/// Max prompt keys for the reusable single-layer BF16 KV dequant scratch (`TF_THOR_ATTN_BF16_KV`).
/// Unset or "1": default_bf16_kv_max_keys (36,864 = 72 MiB shared across all 10 QSA layers). "0": disabled.
pub fn bf16KvMaxKeysFrom(v: ?[]const u8) usize {
    const s = v orelse return default_bf16_kv_max_keys;
    if (std.mem.eql(u8, s, "0")) return 0;
    if (std.mem.eql(u8, s, "1")) return default_bf16_kv_max_keys;
    const raw = std.fmt.parseInt(usize, s, 10) catch return default_bf16_kv_max_keys;
    return if (raw < tc_max_rows) 0 else @min(raw, tc_key_reach);
}

const KvState = struct {
    gpa: std.mem.Allocator,
    d: *const cuda.Driver,
    bf16_k: ?cuda.DeviceBuffer = null,
    bf16_v: ?cuda.DeviceBuffer = null,
    alloc_keys: usize = 0,
    alloc_kv: usize = 0,
    oom: bool = false,
    last_kc: u64 = 0,
    last_vc: u64 = 0,
    last_pg_pt: u64 = 0,
    last_kv: usize = 0,
    last_keys: usize = 0,
    last_pos: u64 = 0,

    fn deinit(st: *KvState) void {
        if (st.bf16_k) |*b| b.free();
        if (st.bf16_v) |*b| b.free();
        st.gpa.destroy(st);
    }

    fn ensure(st: *KvState, max_keys: usize, kv: usize) bool {
        if (st.oom) return false;
        if (st.bf16_k != null and st.bf16_v != null and st.alloc_keys >= max_keys and st.alloc_kv == kv) return true;
        if (st.bf16_k) |*b| b.free();
        if (st.bf16_v) |*b| b.free();
        st.bf16_k = null;
        st.bf16_v = null;
        st.last_kc = 0;
        const bytes = max_keys * kv * wt.head_dim * 2;
        const bk = cuda.DeviceBuffer.alloc(st.d, bytes) catch {
            st.oom = true;
            return false;
        };
        const bv = cuda.DeviceBuffer.alloc(st.d, bytes) catch {
            var tmp = bk;
            tmp.free();
            st.oom = true;
            return false;
        };
        st.bf16_k = bk;
        st.bf16_v = bv;
        st.alloc_keys = max_keys;
        st.alloc_kv = kv;
        return true;
    }
};

fn up256(n: usize) usize {
    return (n + 255) & ~@as(usize, 255);
}

const TcLayout = struct {
    pt: usize,
    bits: usize,
    seqk: usize,
    total: usize,

    fn of(rows: usize) TcLayout {
        const g = (rows + tc_gr - 1) / tc_gr;
        var o: usize = 0;
        const pt = o;
        o += up256(g * tc_umax * 4);
        const bits = o;
        o += up256(g * tc_gr * tc_bw * 4);
        const seqk = o;
        o += up256(g * 4);
        return .{ .pt = pt, .bits = bits, .seqk = seqk, .total = o };
    }
};

/// Upper bound on valid (written) key indices for a tcgen05 QSA prompt launch: never read unwritten tail slots past `keys`.
pub fn keyLimit(keys: usize, cap: usize) usize {
    return @min(keys, cap);
}

/// On unless TF_THOR_ATTN=0 (the kill switch: fn_attn_fused).
pub fn wanted(v: ?[]const u8) bool {
    return if (v) |s| !std.mem.eql(u8, s, "0") else true;
}

pub const ThorAttn = struct {
    mod: cuda.Module,
    f: cuda.Function,
    tc_union: ?cuda.Function = null,
    tc_fwd: ?cuda.Function = null,
    tc_fwd_kv4: ?cuda.Function = null,
    tc_fwd_kv4_paged: ?cuda.Function = null,
    kv4_dequant: ?cuda.Function = null,
    kv4_dequant_paged: ?cuda.Function = null,
    tc_scratch: ?cuda.DeviceBuffer = null,
    tc_lay: TcLayout = TcLayout.of(tc_max_rows),
    kv_state: ?*KvState = null,
    bf16_kv_max_keys: usize = default_bf16_kv_max_keys,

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
        var tc_union: ?cuda.Function = null;
        var tc_fwd: ?cuda.Function = null;
        var tc_fwd_kv4: ?cuda.Function = null;
        var tc_fwd_kv4_paged: ?cuda.Function = null;
        var kv4_dequant: ?cuda.Function = null;
        var kv4_dequant_paged: ?cuda.Function = null;
        var tc_scratch: ?cuda.DeviceBuffer = null;
        var kv_state: ?*KvState = null;
        const bf16_kv_max_keys = bf16KvMaxKeysFrom(if (std.c.getenv(bf16_kv_env)) |v| std.mem.span(v) else null);
        const tc_lay = TcLayout.of(tc_max_rows);
        if (wt.q_heads / wt.kv_heads == 8 and wanted(if (std.c.getenv(tc_env)) |v| std.mem.span(v) else null)) {
            if (mod.function(union_d8_symbol)) |uf| {
                if (mod.function(tc_d8_symbol)) |ff| {
                    try uf.allowDynamicShared(tc_union_smem);
                    try ff.allowDynamicShared(tc_fwd_smem);
                    tc_scratch = try cuda.DeviceBuffer.alloc(d, tc_lay.total);
                    tc_union = uf;
                    tc_fwd = ff;
                    if (mod.function(tc_d8_kv4_symbol)) |fk| {
                        fk.allowDynamicShared(tc_fwd_kv4_smem) catch {};
                        tc_fwd_kv4 = fk;
                    } else |_| {}
                    if (mod.function(tc_d8_kv4_paged_symbol)) |fkp| {
                        fkp.allowDynamicShared(tc_fwd_kv4_smem) catch {};
                        tc_fwd_kv4_paged = fkp;
                    } else |_| {}
                    kv4_dequant = mod.function(kv4_dequant_symbol) catch null;
                    kv4_dequant_paged = mod.function(kv4_dequant_paged_symbol) catch null;
                    if (bf16_kv_max_keys > 0 and kv4_dequant != null) {
                        const gpa = std.heap.c_allocator;
                        const st = try gpa.create(KvState);
                        st.* = .{ .gpa = gpa, .d = d };
                        kv_state = st;
                    }
                } else |_| {}
            } else |_| {}
        }
        return .{
            .mod = mod,
            .f = f,
            .tc_union = tc_union,
            .tc_fwd = tc_fwd,
            .tc_fwd_kv4 = tc_fwd_kv4,
            .tc_fwd_kv4_paged = tc_fwd_kv4_paged,
            .kv4_dequant = kv4_dequant,
            .kv4_dequant_paged = kv4_dequant_paged,
            .tc_scratch = tc_scratch,
            .tc_lay = tc_lay,
            .kv_state = kv_state,
            .bf16_kv_max_keys = bf16_kv_max_keys,
        };
    }

    pub fn unload(t: *ThorAttn) void {
        if (t.kv_state) |st| {
            st.deinit();
            t.kv_state = null;
        }
        if (t.tc_scratch) |*s| s.free();
        t.mod.unload();
    }

    /// Native sm_110a tcgen05 16-row union-paged QSA over NVFP4 KV cache (unpaged or paged, up to 1,048,576 keys).
    /// When keys <= bf16_kv_max_keys, incrementally dequantizes the current layer's NVFP4 KV once into a shared
    /// single-layer BF16 scratch (bit-exact with kv4_unpack8_bf16) so tf_thor_attn_tc_d8 runs at full BF16 speed
    /// instead of re-dequantizing each key ~125x across QSA union groups.
    pub fn runKv4(t: ThorAttn, stream: cuda.Stream, q: u64, kc: u64, vc: u64, pos: u64, out: u64, ids: u64, nk: u64, sparse: u64, rows: usize, kv: usize, keys: usize, cap: usize, pg: Pg) !bool {
        if (rows == 0) return true;
        const fwd_fn = if (pg.pt != 0) t.tc_fwd_kv4_paged else t.tc_fwd_kv4;
        if (t.tc_union == null or fwd_fn == null or t.tc_scratch == null or rows < tc_min_rows or rows > tc_max_rows or keys > tc_key_reach or wt.q_heads / kv != 8) return false;
        const g = (rows + tc_gr - 1) / tc_gr;
        const s = t.tc_scratch.?.ptr;
        const pt = s + t.tc_lay.pt;
        const bits = s + t.tc_lay.bits;
        const seqk = s + t.tc_lay.seqk;
        const lim = keyLimit(keys, cap);

        const dq_fn = if (pg.pt != 0) t.kv4_dequant_paged else t.kv4_dequant;
        if (t.bf16_kv_max_keys > 0 and lim <= t.bf16_kv_max_keys and t.tc_fwd != null and dq_fn != null) {
            if (t.kv_state) |st| {
                if (st.ensure(t.bf16_kv_max_keys, kv)) {
                    const bk = st.bf16_k.?.ptr;
                    const bv = st.bf16_v.?.ptr;
                    const reuse = st.last_kc == kc and st.last_vc == vc and st.last_pg_pt == pg.pt and
                        st.last_kv == kv and pos > st.last_pos and lim > st.last_keys;
                    const t0: usize = if (reuse) st.last_keys else 0;
                    if (lim > t0) {
                        var da: cuda.Args = .{};
                        for ([_]u64{ kc, vc, bk, bv }) |p| da.add(p);
                        da.add(@as(c_int, @intCast(t0)));
                        da.add(@as(c_int, @intCast(kv)));
                        if (pg.pt != 0) da.add(pg);
                        try cuda.launch.launch(dq_fn.?, .{
                            .grid = .{ .x = @intCast(lim - t0), .y = @intCast(kv), .z = 1 },
                            .block = .{ .x = 64 },
                        }, stream, &da);
                    }
                    st.last_kc = kc;
                    st.last_vc = vc;
                    st.last_pg_pt = pg.pt;
                    st.last_kv = kv;
                    st.last_keys = lim;
                    st.last_pos = pos;

                    var ua: cuda.Args = .{};
                    for ([_]u64{ ids, nk, sparse, pos }) |p| ua.add(p);
                    ua.add(@as(c_int, @intCast(rows)));
                    ua.add(@as(c_int, @intCast(wt.index_idw)));
                    for ([_]u64{ pt, seqk, bits }) |p| ua.add(p);
                    try cuda.launch.launch(t.tc_union.?, .{ .grid = .{ .x = @intCast(g), .y = 1, .z = 1 }, .block = .{ .x = tc_union_threads }, .shared = tc_union_smem }, stream, &ua);
                    var fa: cuda.Args = .{};
                    for ([_]u64{ q, bk, bv, pt, seqk, bits, out }) |p| fa.add(p);
                    fa.add(@as(c_int, @intCast(rows)));
                    fa.add(@as(c_int, @intCast(wt.q_heads)));
                    fa.add(@as(c_int, @intCast(kv)));
                    fa.add(@as(f32, 0.0625));
                    fa.add(@as(c_int, @intCast(lim)));
                    try cuda.launch.launch(t.tc_fwd.?, .{ .grid = .{ .x = @intCast(g), .y = @intCast(kv), .z = 1 }, .block = .{ .x = tc_fwd_threads }, .shared = tc_fwd_smem }, stream, &fa);
                    return true;
                }
            }
        }
        if (t.kv_state) |st| st.last_kc = 0;

        var ua: cuda.Args = .{};
        for ([_]u64{ ids, nk, sparse, pos }) |p| ua.add(p);
        ua.add(@as(c_int, @intCast(rows)));
        ua.add(@as(c_int, @intCast(wt.index_idw)));
        for ([_]u64{ pt, seqk, bits }) |p| ua.add(p);
        try cuda.launch.launch(t.tc_union.?, .{ .grid = .{ .x = @intCast(g), .y = 1, .z = 1 }, .block = .{ .x = tc_union_threads }, .shared = tc_union_smem }, stream, &ua);
        var fa: cuda.Args = .{};
        for ([_]u64{ q, kc, vc, pt, seqk, bits, out }) |p| fa.add(p);
        fa.add(@as(c_int, @intCast(rows)));
        fa.add(@as(c_int, @intCast(wt.q_heads)));
        fa.add(@as(c_int, @intCast(kv)));
        fa.add(@as(f32, 0.0625));
        fa.add(@as(c_int, @intCast(lim)));
        if (pg.pt != 0) fa.add(pg);
        try cuda.launch.launch(fwd_fn.?, .{ .grid = .{ .x = @intCast(g), .y = @intCast(kv), .z = 1 }, .block = .{ .x = tc_fwd_threads }, .shared = tc_fwd_kv4_smem }, stream, &fa);
        return true;
    }

    /// fn_attn_fused's launch (Glue.attnFused, unpaged) for `rows` rows from the positions at `pos`: OUT bf16 rows.
    /// Uses native sm_110a tcgen05 16-row union-paged QSA when G == 8, rows in [16..1024], keys <= 262144; else tf_thor_attn.
    pub fn run(t: ThorAttn, stream: cuda.Stream, q: u64, kc: u64, vc: u64, pos: u64, out: u64, ids: u64, nk: u64, sparse: u64, rows: usize, kv: usize, keys: usize, cap: usize) !void {
        if (rows == 0) return;
        if (t.tc_union != null and t.tc_fwd != null and t.tc_scratch != null and rows >= tc_min_rows and rows <= tc_max_rows and keys <= tc_key_reach and wt.q_heads / kv == 8) {
            const g = (rows + tc_gr - 1) / tc_gr;
            const s = t.tc_scratch.?.ptr;
            const pt = s + t.tc_lay.pt;
            const bits = s + t.tc_lay.bits;
            const seqk = s + t.tc_lay.seqk;
            var ua: cuda.Args = .{};
            for ([_]u64{ ids, nk, sparse, pos }) |p| ua.add(p);
            ua.add(@as(c_int, @intCast(rows)));
            ua.add(@as(c_int, @intCast(wt.index_idw)));
            for ([_]u64{ pt, seqk, bits }) |p| ua.add(p);
            try cuda.launch.launch(t.tc_union.?, .{ .grid = .{ .x = @intCast(g), .y = 1, .z = 1 }, .block = .{ .x = tc_union_threads }, .shared = tc_union_smem }, stream, &ua);
            var fa: cuda.Args = .{};
            for ([_]u64{ q, kc, vc, pt, seqk, bits, out }) |p| fa.add(p);
            fa.add(@as(c_int, @intCast(rows)));
            fa.add(@as(c_int, @intCast(wt.q_heads)));
            fa.add(@as(c_int, @intCast(kv)));
            fa.add(@as(f32, 0.0625));
            fa.add(@as(c_int, @intCast(keyLimit(keys, cap))));
            try cuda.launch.launch(t.tc_fwd.?, .{ .grid = .{ .x = @intCast(g), .y = @intCast(kv), .z = 1 }, .block = .{ .x = tc_fwd_threads }, .shared = tc_fwd_smem }, stream, &fa);
            return;
        }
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

test "tcgen05 QSA keyLimit clamps to written prompt keys instead of sequence cap" {
    try std.testing.expectEqual(@as(usize, 833), keyLimit(833, 897));
    try std.testing.expectEqual(@as(usize, 1547), keyLimit(1547, 1627));
    try std.testing.expectEqual(@as(usize, 1600), keyLimit(1640, 1600));
    try std.testing.expectEqual(@as(u32, 215872), tc_fwd_kv4_smem);
    try std.testing.expect(tc_fwd_kv4_smem + 1024 <= 227 * 1024);
    try std.testing.expectEqual(@as(usize, 36864), bf16KvMaxKeysFrom(null));
    try std.testing.expectEqual(@as(usize, 0), bf16KvMaxKeysFrom("0"));
    try std.testing.expectEqual(@as(usize, 36864), bf16KvMaxKeysFrom("1"));
    try std.testing.expectEqual(@as(usize, 65536), bf16KvMaxKeysFrom("65536"));
}
