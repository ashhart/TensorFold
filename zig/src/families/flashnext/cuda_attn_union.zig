const flashnext_geom = @import("cuda_shape.zig");

pub fn NS(comptime S: flashnext_geom.Shape) type {
    return struct {
        //! Multi-row (UQ=4) union sparse QSA prompt attention launcher (fn_attn_fused_g8_union4[_paged]).
        const std = @import("std");
        const cuda = @import("cuda");
        const Heads = @import("cuda_heads.zig").NS(S).Heads;

        pub const tile_head_dim: usize = 256;
        /// Dynamic SMEM bytes: qs[32][256] + b0/b1/b2[16][256] + ps[32][40] + ulist[1280] = 48,640 B.
        pub const union4_smem: u32 = (32 + 32 + 16) * tile_head_dim * 2 + 32 * (32 + 8) * 2 + 1280 * 4;

        /// Optional fused fn_attn_gate epilogue arguments (proj == 0 writes ungated BF16 attention output).
        pub const Gate = struct { proj: u64 = 0, xs: u64 = 0, pw: usize = 0 };

        fn int(x: usize) c_int {
            return @intCast(x);
        }

        fn cdiv(a: usize, b: usize) usize {
            return (a + b - 1) / b;
        }

        /// True when `rows`, head group `h.q / h.kv <= 8`, and block ratio 4 fit fn_attn_fused_g8_union4.
        pub fn eligible(rows: usize, h: Heads, ratio: usize) bool {
            return rows >= 4 and h.kv > 0 and h.q / h.kv <= 8 and ratio == 4;
        }

        /// True only when explicitly opted in via TF_FLASHNEXT_ATTN_UNION4=1 on an eligible lone fused prompt pass.
        pub fn dispatch(enabled: bool, rows: usize, att_rows: usize, h: Heads, ratio: usize, lanes_len: usize, lanes_attn: bool, fused_owned: bool) bool {
            return enabled and eligible(rows, h, ratio) and lanes_len == 0 and !lanes_attn and rows > att_rows and fused_owned;
        }

        /// Launches fn_attn_fused_g8_union4 (or its paged twin when pg.pt != 0), with optional fused gate epilogue.
        pub fn launch(
            f_plain: cuda.Function,
            f_paged: cuda.Function,
            pdl: bool,
            s: cuda.Stream,
            q: u64,
            kc: u64,
            vc: u64,
            pos: u64,
            out: u64,
            ids: u64,
            nk: u64,
            spr: u64,
            gate: Gate,
            rows: usize,
            h: Heads,
            idw: usize,
            pg: anytype,
        ) !void {
            const kv: usize = h.kv;
            const group = h.q / kv;
            if (rows == 0 or group > 8) return error.RowShape;
            var a: cuda.Args = .{};
            for ([_]u64{ q, kc, vc, pos, out, ids, nk, spr, gate.proj, gate.xs }) |v| a.add(v);
            for ([_]usize{ h.q, kv, group, rows, idw, gate.pw }) |v| a.add(int(v));
            a.add(@as(f32, 0.0625));
            if (pg.pt != 0) a.add(pg);
            const f = if (pg.pt != 0) f_paged else f_plain;
            const cfg: cuda.Config = .{
                .pdl = pdl,
                .grid = .{ .x = @intCast(cdiv(rows, 4)), .y = @intCast(kv), .z = 1 },
                .block = .{ .x = 256 },
                .shared = union4_smem,
            };
            try cuda.launch.launch(f, cfg, s, &a);
        }

        /// Runs QSA scoring, selection, and union4 sparse attention with fused gate epilogue over `n` prompt rows.
        pub fn runRows(self: anytype, lw: anytype, ai: usize, pa: u64, n: usize, at: @import("cuda_batch_cache.zig").NS(S).RowsAt, xs: u64) !void {
            const parts = @import("cuda_batch_state.zig").NS(S);
            const wt = @import("cuda_prompt_wt.zig").NS(S);
            try self.attnRowsCache(lw, ai, pa, n, at);
            const s = self.s;
            const h = lw.heads;
            const pn = h.projN();
            const qr = h.q * wt.head_dim * 2;
            const xsr = (h.q * wt.head_dim / 32) * 4;
            const kc = self.seq.kc[ai].ptr;
            const vc = self.seq.vc[ai].ptr;
            const pooled = self.seq.pooled[ai].ptr;
            const pg = self.seq.pg;
            const nb = parts.scoreStride(self.seq.cap);
            var g0: usize = 0;
            while (g0 < n) : (g0 += parts.fused_rows) {
                const gm = @min(parts.fused_rows, n - g0);
                var r0 = g0;
                while (r0 < g0 + gm) : (r0 += parts.att_rows) {
                    const m = @min(parts.att_rows, g0 + gm - r0);
                    const ends = self.pos0 + r0 + m;
                    if (ends > self.seq.cap) return error.UnexpectedTensor;
                    const pos = at.pos + (r0 / parts.att_rows) * 16;
                    const iq = at.iq + r0 * wt.index_heads * wt.index_dim * 2;
                    const sel = r0 - g0;
                    if (ends / wt.index_ratio > wt.index_top) try self.tri.qsaScores(iq, pooled, pos, self.seq.scores, nb, m, @min(nb, cdiv(ends, wt.index_ratio)), pg);
                    try @import("cuda_qsa_select.zig").NS(S).run(self, m, ends, pos, s.qids + sel * wt.index_idw * 4, s.qnk + sel * 4, s.qspr + sel * 4, nb);
                }
                try self.tri.attnFusedG8Union4(at.q + g0 * qr, kc, vc, at.pos + (g0 / parts.att_rows) * 16, at.ao + g0 * qr, s.qids, s.qnk, s.qspr, .{ .proj = pa + g0 * pn * 2, .xs = xs + g0 * xsr, .pw = pn }, gm, h, pg);
            }
        }

        const Capture = struct {
            var fn_id: usize = 0;
            var gx: u32 = 0;
            var gy: u32 = 0;
            var bx: u32 = 0;
            var shared: u32 = 0;
            var gate_proj: u64 = 0;
            var pg_pt: u64 = 0;

            fn onLaunch(
                f: cuda.abi.Function,
                gx_: u32,
                gy_: u32,
                _: u32,
                bx_: u32,
                _: u32,
                _: u32,
                shared_: u32,
                _: cuda.abi.Stream,
                args: ?[*]?*anyopaque,
                _: ?[*]?*anyopaque,
            ) callconv(.c) c_int {
                fn_id = @intFromPtr(f);
                gx = gx_;
                gy = gy_;
                bx = bx_;
                shared = shared_;
                gate_proj = @as(*const u64, @ptrCast(@alignCast(args.?[8].?))).*;
                pg_pt = if (fn_id == 2) @as(*const u64, @ptrCast(@alignCast(args.?[17].?))).* else 0;
                return cuda.abi.success;
            }
        };

        test "union4 sparse attention: default-off opt-in, exact fallback, 48,640 B SMEM, and plain/paged launch geometry" {
            const t = std.testing;
            const env = @import("sys").env;
            const kernels = @import("cuda_batch_kernels.zig").NS(S);
            try t.expectEqual(@as(u32, 48640), union4_smem);
            const g8: Heads = .{ .nk = 16, .nv = 32, .q = 16, .kv = 2 };
            const g12: Heads = .{ .nk = 16, .nv = 48, .q = 24, .kv = 2 };
            try t.expect(eligible(4, g8, 4));
            try t.expect(eligible(257, g8, 4));
            try t.expect(!eligible(3, g8, 4));
            try t.expect(!eligible(257, g12, 4));
            try t.expect(!eligible(257, g8, 8));

            // Default Forms and unset/0 env keep existing target attention selected; 1 opts into union4.
            try t.expect(!(kernels.Forms{}).attn_union4);
            try t.expect(!dispatch(false, 257, 16, g8, 4, 0, false, true));
            try t.expect(dispatch(true, 257, 16, g8, 4, 0, false, true));
            try t.expect(!dispatch(true, 16, 16, g8, 4, 0, false, true));
            try t.expect(!dispatch(true, 257, 16, g12, 4, 0, false, true));
            try t.expect(!dispatch(true, 257, 16, g8, 8, 0, false, true));
            try t.expect(!dispatch(true, 257, 16, g8, 4, 2, false, true));
            try t.expect(!dispatch(true, 257, 16, g8, 4, 0, true, true));
            try t.expect(!dispatch(true, 257, 16, g8, 4, 0, false, false));

            if (comptime @import("builtin").os.tag != .windows) {
                const name = "TF_FLASHNEXT_ATTN_UNION4";
                const prev = if (std.c.getenv(name)) |v| try t.allocator.dupeSentinel(u8, std.mem.span(v), 0) else null;
                defer {
                    if (prev) |v| {
                        _ = env.setenv(name, v, 1);
                        t.allocator.free(v);
                    } else _ = env.unsetenv(name);
                }
                _ = env.unsetenv(name);
                try t.expect(!kernels.Forms.resolve().attn_union4);
                try t.expectEqual(@as(c_int, 0), env.setenv(name, "0", 1));
                try t.expect(!kernels.Forms.resolve().attn_union4);
                try t.expectEqual(@as(c_int, 0), env.setenv(name, "1", 1));
                try t.expect(kernels.Forms.resolve().attn_union4);
            }

            var d: cuda.Driver = .{ .lib = undefined, .api = undefined };
            d.api.cuLaunchKernel = Capture.onLaunch;
            const stream: cuda.Stream = .{ .d = &d, .handle = null };
            const f1: cuda.Function = .{ .d = &d, .handle = @ptrFromInt(1) };
            const f2: cuda.Function = .{ .d = &d, .handle = @ptrFromInt(2) };
            const Pg = extern struct { pt: u64 = 0, ps: i64 = 0, ptok: c_int = 0 };

            try launch(f1, f2, false, stream, 1, 2, 3, 4, 5, 6, 7, 8, .{ .proj = 0x1234, .xs = 0x5678, .pw = 9856 }, 13, g8, 2052, Pg{});
            try t.expectEqual(@as(usize, 1), Capture.fn_id);
            try t.expectEqual(@as(u32, 4), Capture.gx);
            try t.expectEqual(@as(u32, 2), Capture.gy);
            try t.expectEqual(@as(u32, 256), Capture.bx);
            try t.expectEqual(union4_smem, Capture.shared);
            try t.expectEqual(@as(u64, 0x1234), Capture.gate_proj);

            try launch(f1, f2, false, stream, 1, 2, 3, 4, 5, 6, 7, 8, .{}, 16, g8, 2052, Pg{ .pt = 0x9000, .ps = 1024, .ptok = 48 });
            try t.expectEqual(@as(usize, 2), Capture.fn_id);
            try t.expectEqual(@as(u32, 4), Capture.gx);
            try t.expectEqual(@as(u64, 0), Capture.gate_proj);
            try t.expectEqual(@as(u64, 0x9000), Capture.pg_pt);
            try t.expectError(error.RowShape, launch(f1, f2, false, stream, 1, 2, 3, 4, 5, 6, 7, 8, .{}, 16, g12, 2052, Pg{}));
        }
    };
}
