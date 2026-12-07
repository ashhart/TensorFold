//! Fused EXL3 dense kernels for GLM-5.3-Flash: pfdense prefill GEMM and 5-way grouped decode.

const std = @import("std");
const cuda = @import("cuda");
const cuda_pdl = @import("cuda_pdl.zig");

/// Fused prefill dense EXL3 GEMM (glm_pfdense_k{8,10,12,16}: DeepSeek V4.1's source, LANES=false strips layout).
pub const Pfd = struct {
    pub const k2s = [_]u32{ 8, 10, 12, 16 };
    // Subset of DSV41_PFD_CFGS used by the heuristic: (BM, WM, WN, KS, NST).
    pub const cfg_specs = [_][5]u32{
        .{ 128, 2, 4, 2, 3 }, // id 0: BM=128, 256 threads, ~49 KB smem (2 blocks/SM)
        .{ 64, 2, 2, 2, 4 }, // id 3: BM=64, 128 threads, ~44 KB smem (2 blocks/SM)
        .{ 32, 1, 4, 2, 4 }, // id 6: BM=32, 128 threads, ~36 KB smem (2 blocks/SM)
    };

    pub const Args = extern struct {
        xh: u64 = 0,
        T: u64 = 0,
        stride_k: i64 = 0,
        stride_nb: i64 = 0,
        svh: u64 = 0,
        bias: u64 = 0,
        out: u64 = 0,
        o_stride: i64 = 0,
        M: c_int = 0,
        K: c_int = 0,
        N: c_int = 0,
        group: c_int = 0,
        out_type: c_int = 0,
    };

    comptime {
        std.debug.assert(@offsetOf(Args, "M") == 64 and @sizeOf(Args) == 88);
    }

    loaded: bool = false,
    sms: usize = 48,
    mods: [k2s.len]?cuda.Module = @splat(null),
    fns: [k2s.len][cfg_specs.len]?cuda.Function = @splat(@splat(null)),

    pub fn smem(ci: usize, k2: u32) u32 {
        const bm, const wm, _, const ks, const nst = cfg_specs[ci];
        const a_bytes = bm * (16 * ks) * 2;
        const w_bytes = ks * 8 * (4 * k2) * 4;
        const ring = nst * (a_bytes + w_bytes);
        const main = ring + 2 * (ks * 8 * 32 * 16);
        const epi = (bm / wm) * 128 * 2 * 2;
        return @max(main, epi);
    }

    pub fn threads(ci: usize) u32 {
        return cfg_specs[ci][1] * cfg_specs[ci][2] * 32;
    }

    pub fn symbol(comptime k2: u32, comptime ci: usize) [:0]const u8 {
        const c = cfg_specs[ci];
        return std.fmt.comptimePrint(
            "_ZN9dsv41_pfd10pfd_kernelILi{d}ELb0ENS_3CfgILi{d}ELi{d}ELi{d}ELi{d}ELi{d}EEEEEvNS_4ArgsE",
            .{ k2, c[0], c[1], c[2], c[3], c[4] },
        );
    }

    /// The image holding width `k2`'s kernels (records: core/contract/glm_pfdense_pending.zig).
    pub fn image(comptime k2: u32) [:0]const u8 {
        return std.fmt.comptimePrint("glm_pfdense_k{d}", .{k2});
    }

    pub fn widthIndex(halves: u32) ?usize {
        return std.mem.indexOfScalar(u32, &k2s, halves);
    }

    pub fn load(d: *const cuda.Driver) !Pfd {
        var p: Pfd = .{};
        if (!cuda.kernels.available) return p;

        var dev: cuda.abi.Device = 0;
        var sms: c_int = 0;
        if (d.api.cuCtxGetDevice(&dev) == cuda.abi.success and
            d.api.cuDeviceGetAttribute(&sms, .multiprocessor_count, dev) == cuda.abi.success and sms > 0)
        {
            p.sms = @intCast(sms);
        }

        errdefer p.unload();
        inline for (k2s, 0..) |k2, ki| {
            const blob: []const u8 = @field(cuda.kernels, image(k2));
            if (blob.len > 0) {
                const mod = try cuda.Module.load(d, blob);
                p.mods[ki] = mod;
                inline for (0..cfg_specs.len) |ci| {
                    const f = try mod.function(symbol(k2, ci));
                    try f.allowDynamicShared(smem(ci, k2));
                    p.fns[ki][ci] = f;
                }
            }
        }
        p.loaded = true;
        return p;
    }

    pub fn unload(p: *Pfd) void {
        for (&p.mods) |*m| {
            if (m.*) |*mod| mod.unload();
            m.* = null;
        }
        p.loaded = false;
    }

    pub fn pickCfg(p: *const Pfd, k: usize, n: usize, k2: u32, m: usize) usize {
        const nb = n / 128;
        var best: usize = 0;
        var best_eff: f64 = -1.0;
        for (0..cfg_specs.len) |ci| {
            if (k % (16 * cfg_specs[ci][3]) != 0) continue;
            const bm = cfg_specs[ci][0];
            const blocks: usize = if (2 * (smem(ci, k2) + 1024) <= 102400) 2 else 1;
            const ctas = ((m + bm - 1) / bm) * nb;
            const slots = p.sms * blocks;
            const eff = @as(f64, @floatFromInt(ctas)) / @as(f64, @floatFromInt(((ctas + slots - 1) / slots) * slots));
            if (eff > best_eff + 0.10) {
                best = ci;
                best_eff = eff;
            }
        }
        return best;
    }

    /// Launch rot_in -> pfd_kernel directly into `out` (stride `out_stride`), chunked by `max_xh_rows`.
    pub fn run(
        p: *const Pfd,
        lin: *const cuda.exl3.Linear,
        xh_buf: cuda.DeviceBuffer,
        max_xh_rows: usize,
        stream: cuda.Stream,
        w: cuda.exl3.Weight,
        ki: usize,
        x: u64,
        out: u64,
        out_stride: usize,
        rows: usize,
        wide: bool,
    ) !void {
        const elem: usize = if (wide) 4 else 2;
        const out_type: c_int = if (wide) 2 else 1;
        var at: usize = 0;
        while (at < rows) : (at += max_xh_rows) {
            const m = @min(rows - at, max_xh_rows);
            if (xh_buf.len < m * @as(usize, w.k) * 2) return error.Exl3Scratch;

            var rot_args: cuda.Args = .{};
            rot_args.add(x + @as(u64, at) * w.k * 2);
            rot_args.add(w.suh);
            rot_args.add(xh_buf.ptr);
            rot_args.add(@as(i32, @backingInt(cuda.exl3.DType.bf16)));
            rot_args.add(@as(i32, @intCast(m)));
            rot_args.add(@as(i32, @intCast(w.k)));
            try cuda.launch.launch(lin.rot_in, .{
                .grid = .{ .x = @intCast((w.k / 128 + 3) / 4), .y = @intCast(m), .z = 1 },
                .block = .{ .x = 128, .y = 1, .z = 1 },
                .shared = 0,
                .pdl = lin.pdl,
            }, stream, &rot_args);

            const ci = p.pickCfg(w.k, w.n, w.halves, m);
            const f = p.fns[ki][ci] orelse return error.UnsupportedExl3Width;
            const bm = cfg_specs[ci][0];
            const a: Args = .{
                .xh = xh_buf.ptr,
                .T = w.trellis,
                .stride_k = @intCast(w.stride_k),
                .stride_nb = @intCast(w.stride_nb),
                .svh = w.svh,
                .bias = w.bias,
                .out = out + @as(u64, at) * out_stride * elem,
                .o_stride = @intCast(out_stride),
                .M = @intCast(m),
                .K = @intCast(w.k),
                .N = @intCast(w.n),
                .group = 8,
                .out_type = out_type,
            };
            var pa: cuda.Args = .{};
            pa.add(a);
            try cuda.launch.launch(f, .{
                .grid = .{ .x = @intCast(((m + bm - 1) / bm) * (w.n / 128)), .y = 1, .z = 1 },
                .block = .{ .x = threads(ci), .y = 1, .z = 1 },
                .shared = smem(ci, w.halves),
            }, stream, &pa);
        }
    }
};

/// EXL3 5-way grouped decode (tf_exl3_rot_group5 + tf_exl3_group5_{8,10,12}_2_{4,8}).
pub const Group5 = struct {
    pub const k2s = [_]u32{ 8, 10, 12 };
    pub const LinearArgsC = extern struct {
        xh: u64,
        t: u64,
        stride_k: i64,
        stride_nb: i64,
        svh: u64,
        bias: u64,
        y: u64,
        z: u64,
        counters: u64,
        y_dtype: i32,
        n: i32,
        sk: i32,
        m: i32,
        k: i32,
    };
    pub const GroupArgs5C = extern struct {
        l: [5]LinearArgsC,
        ends: [5]i32,
    };
    pub const RotGroup5C = extern struct {
        x: [5]u64,
        suh: [5]u64,
        xh: [5]u64,
        x_dtype: i32,
        m: i32,
        k: i32,
    };

    rot: ?cuda.Function = null,
    fns: [k2s.len][2]?cuda.Function = @splat(@splat(null)),

    pub fn widthIndex(halves: u32) ?usize {
        return std.mem.indexOfScalar(u32, &k2s, halves);
    }

    pub fn resolve(mod: cuda.Module) !Group5 {
        var g: Group5 = .{ .rot = try mod.function("tf_exl3_rot_group5") };
        inline for (k2s, 0..) |k2, ki| {
            inline for (.{ 4, 8 }, 0..) |wk, wi| {
                g.fns[ki][wi] = try mod.function(std.fmt.comptimePrint("tf_exl3_group5_{d}_2_{d}", .{ k2, wk }));
            }
        }
        return g;
    }

    pub fn groupable(ws: []const cuda.exl3.Weight, m: usize) bool {
        if (ws.len < 2 or ws.len > 5 or m < 1 or m > 16) return false;
        const h = ws[0].halves;
        if (widthIndex(h) == null or ws[0].codebook != .mul1) return false;
        const wk = cuda.exl3.planOf(ws[0]).wk;
        if (wk != 4 and wk != 8) return false;
        for (ws) |w| {
            const p = cuda.exl3.planOf(w);
            if (w.halves != h or w.codebook != .mul1 or w.k != ws[0].k or p.wk != wk) return false;
            if (w.k % 128 != 0 or w.n % 128 != 0 or (w.k / 16) % (p.sk * wk) != 0) return false;
        }
        return true;
    }

    /// Run 2..5 same-width mul1 projections in one rot_group5 + one group5 launch; returns false to fall back.
    pub fn tryRun(
        g5: *const Group5,
        pdl: bool,
        xh_opt: ?cuda.DeviceBuffer,
        z_opt: ?cuda.DeviceBuffer,
        counters_opt: ?cuda.DeviceBuffer,
        out_tmp_opt: ?cuda.DeviceBuffer,
        stream: cuda.Stream,
        ws: []const cuda.exl3.Weight,
        x: u64,
        x_stride: usize,
        out: u64,
        col_offsets: []const usize,
        out_stride: usize,
        rows: usize,
        wide: bool,
        copy_rows: ?cuda.Function,
    ) !bool {
        if (ws.len != col_offsets.len or x_stride != ws[0].k or !groupable(ws, rows) or g5.rot == null) return false;
        const xh_buf = xh_opt orelse return false;
        const counters_buf = counters_opt orelse return false;
        const elem: usize = if (wide) 4 else 2;
        const k: usize = ws[0].k;
        const need_xh = ws.len * rows * k * 2;
        var need_z: usize = 0;
        var need_c: usize = 0;
        var need_tmp: usize = 0;
        for (ws) |w| {
            need_z += cuda.exl3.Linear.zBytes(w, rows);
            need_c += cuda.exl3.Linear.counterBytes(w);
            need_tmp += rows * @as(usize, w.n) * elem;
        }
        if (xh_buf.len < need_xh or counters_buf.len < need_c) return false;
        if (need_z > 0 and (z_opt == null or z_opt.?.len < need_z)) return false;
        const direct = (rows == 1);
        if (!direct and (out_tmp_opt == null or out_tmp_opt.?.len < need_tmp or copy_rows == null)) return false;

        const ki = widthIndex(ws[0].halves) orelse return false;
        const wk = cuda.exl3.planOf(ws[0]).wk;
        const gfn = g5.fns[ki][if (wk == 8) 1 else 0] orelse return false;
        const yd: cuda.exl3.DType = if (wide) .f32 else .bf16;

        var rot: RotGroup5C = .{ .x = @splat(0), .suh = @splat(0), .xh = @splat(0), .x_dtype = @backingInt(cuda.exl3.DType.bf16), .m = @intCast(rows), .k = @intCast(k) };
        var g: GroupArgs5C = .{ .l = undefined, .ends = @splat(0) };
        var zat: u64 = if (need_z > 0) z_opt.?.ptr else 0;
        var cat: u64 = counters_buf.ptr;
        var tat: u64 = if (!direct) out_tmp_opt.?.ptr else 0;
        var end: i32 = 0;
        var tmp_ptrs: [5]u64 = @splat(0);
        for (ws, col_offsets, 0..) |w, off, i| {
            const p = cuda.exl3.planOf(w);
            const xh_i = xh_buf.ptr + i * rows * k * 2;
            const y_i = if (direct) out + @as(u64, off) * elem else tat;
            tmp_ptrs[i] = y_i;
            rot.x[i] = x;
            rot.suh[i] = w.suh;
            rot.xh[i] = xh_i;
            g.l[i] = .{
                .xh = xh_i,
                .t = w.trellis,
                .stride_k = @intCast(w.stride_k),
                .stride_nb = @intCast(w.stride_nb),
                .svh = w.svh,
                .bias = w.bias,
                .y = y_i,
                .z = if (p.sk > 1) zat else 0,
                .counters = cat,
                .y_dtype = @backingInt(yd),
                .n = @intCast(w.n),
                .sk = @intCast(p.sk),
                .m = @intCast(rows),
                .k = @intCast(k),
            };
            zat += cuda.exl3.Linear.zBytes(w, rows);
            cat += cuda.exl3.Linear.counterBytes(w);
            tat += rows * @as(usize, w.n) * elem;
            end += @intCast((w.n / 128) * p.sk);
            g.ends[i] = end;
        }
        for (ws.len..5) |i| g.ends[i] = end;

        var ra: cuda.Args = .{};
        ra.add(rot);
        try cuda.launch.launch(g5.rot.?, .{
            .grid = .{ .x = @intCast((k / 128 + 3) / 4), .y = @intCast(rows), .z = @intCast(ws.len) },
            .block = .{ .x = 128, .y = 1, .z = 1 },
            .pdl = pdl,
        }, stream, &ra);
        var ga: cuda.Args = .{};
        ga.add(g);
        try cuda.launch.launch(gfn, .{
            .grid = .{ .x = @intCast(end), .y = 1, .z = 1 },
            .block = .{ .x = wk * 32, .y = 1, .z = 1 },
            .shared = cuda.exl3.Linear.sharedBytes(ws[0], rows),
            .pdl = pdl,
        }, stream, &ga);

        if (!direct) {
            const cf = copy_rows.?;
            for (ws, col_offsets, 0..) |w, off, i| {
                const row_bytes = @as(usize, w.n) * elem;
                var ca: cuda.Args = .{};
                ca.add(tmp_ptrs[i]);
                ca.add(@as(c_longlong, @intCast(row_bytes)));
                ca.add(out + @as(u64, off) * elem);
                ca.add(@as(c_longlong, @intCast(out_stride * elem)));
                ca.add(@as(c_int, @intCast(rows)));
                ca.add(@as(c_int, @intCast(row_bytes)));
                try cuda_pdl.launch(cf, .{ .grid = .{ .x = @intCast((rows * row_bytes + 255) / 256) }, .block = .{ .x = 256 } }, stream, &ca);
            }
        }
        return true;
    }
};
