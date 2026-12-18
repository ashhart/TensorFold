//! model: dispatchQk4Opt in their own module.
const owner_mod = @import("model.zig");
const BufferRef = owner_mod.BufferRef;
const Model = owner_mod.Model;
const Pipeline = owner_mod.Pipeline;
const QkMatrix = owner_mod.QkMatrix;
const QkParams = owner_mod.QkParams;
const mtl = owner_mod.mtl;

pub const Methods = struct {
    pub fn dispatchQk4Opt(self: *const Model, enc: *mtl.Encoder, x: BufferRef, w: QkMatrix, sums: BufferRef, y: BufferRef, rows: u32, parts: u32, add_residual: bool, use_qmv_1: bool) void {
        if (rows == 1 and use_qmv_1) {
            const tiles = w.tiles();
            const g_cnt = w.groups();
            const params = QkParams{
                .M = 1,
                .K = @intCast(w.k),
                .N = @intCast(w.n),
                .G = @intCast(g_cnt),
                .first_row = 0,
                .sums_stride = @intCast(self.sums_stride),
                .tile_first = if (add_residual) 1 else 0,
            };
            // 100% contiguous 32-col 128-bit uint4 streaming with empirically optimal K-splitting:
            //   - Wide projections (>=1024 tiles or >=256 tiles & G>=32: lm_head, 2B/27B/30B in_proj): SK=1 zero-barrier
            //   - Narrow projections (<=64 tiles, G>=32: 0.8B/1.5B/2B out_proj/o_proj/down_proj): SK=8 (256..512 SGs!)
            //   - All other projections (0.8B in_proj_all G=16, 1.5B qkv/o, 7B/27B): SK=4 (192..1028 SGs!)
            const is_sk1 = (tiles >= 1024) or (tiles >= 256 and g_cnt >= 32);
            const is_sk8 = (tiles <= 64 and g_cnt >= 32);
            const pso: Pipeline = if (is_sk1)
                self.p.qmv_1
            else if (is_sk8)
                self.p.qmv_1_8col
            else
                self.p.qmv_1_narrow;
            const threads: usize = if (is_sk1) 32 else if (is_sk8) 256 else 128;
            enc.setPipeline(pso);
            enc.setRef(x, 0);
            enc.setRef(w.ref, 1);
            enc.setRef(y, 2);
            enc.setValue(params, 3);
            enc.dispatchGroups(.{ .width = tiles, .height = 1, .depth = 1 }, .{ .width = threads, .height = 1, .depth = 1 });
            return;
        }
        const total_tiles = w.tiles();
        const n_parts = @max(1, parts);

        if (self.p.has_tensor_ops) {
            if (rows >= 64 and Model.use_nosplit) {
                if (self.p.qk_64_nosplit) |ns_pso| {
                    const m_tiles: u32 = (rows + 63) / 64;
                    enc.setPipeline(ns_pso);
                    enc.setRef(x, 0);
                    enc.setRef(w.ref, 1);
                    enc.setRef(sums, 2);
                    enc.setRef(y, 3);
                    var part: u32 = 0;
                    while (part < n_parts) : (part += 1) {
                        const t0 = total_tiles * part / n_parts;
                        const t1 = total_tiles * (part + 1) / n_parts;
                        if (t1 <= t0) continue;
                        const params = QkParams{
                            .M = @intCast(rows),
                            .K = @intCast(w.k),
                            .N = @intCast(w.n),
                            .G = @intCast(w.groups()),
                            .first_row = 0,
                            .sums_stride = @intCast(self.sums_stride),
                            .tile_first = t0,
                        };
                        enc.setValue(params, 4);
                        enc.dispatchGroups(.{ .width = m_tiles, .height = t1 - t0, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
                    }
                    return;
                }
            }
            // 2D L2-cached dispatch: grp.x = m_tile (inner), grp.y = n_tile (outer).
            // All M-tiles for each 32-col weight tile launch simultaneously and share the same weights in L2/SLC!
            const use_nosplit64 = (rows >= 48 and self.p.qk_64_nosplit != null);
            const pso: Pipeline = if (use_nosplit64)
                self.p.qk_64_nosplit.?
            else if (rows <= 16)
                self.p.qk_16.?
            else if (rows <= 32)
                self.p.qk_32.?
            else
                self.p.qk_48.?;
            const m_tiles: u32 = if (use_nosplit64) (rows + 63) / 64 else if (rows <= 48) 1 else (rows + 31) / 32;
            enc.setPipeline(pso);
            enc.setRef(x, 0);
            enc.setRef(w.ref, 1);
            enc.setRef(sums, 2);
            enc.setRef(y, 3);

            var part: u32 = 0;
            while (part < n_parts) : (part += 1) {
                const t0 = total_tiles * part / n_parts;
                const t1 = total_tiles * (part + 1) / n_parts;
                if (t1 <= t0) continue;
                const params = QkParams{
                    .M = @intCast(rows),
                    .K = @intCast(w.k),
                    .N = @intCast(w.n),
                    .G = @intCast(w.groups()),
                    .first_row = 0,
                    .sums_stride = @intCast(self.sums_stride),
                    .tile_first = t0,
                };
                enc.setValue(params, 4);
                enc.dispatchGroups(.{ .width = m_tiles, .height = t1 - t0, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
            }
            return;
        }

        var first_row: u32 = 0;
        while (first_row < rows) {
            const rem = rows - first_row;
            const step_rows: u32 = @min(rem, 16);
            const pso: Pipeline = if (step_rows <= 8) self.p.qmm_simd_8 else self.p.qmm_simd_16;
            enc.setPipeline(pso);
            enc.setRef(x, 0);
            enc.setRef(w.ref, 1);
            enc.setRef(sums, 2);
            enc.setRef(y, 3);

            var part: u32 = 0;
            while (part < n_parts) : (part += 1) {
                const t0 = total_tiles * part / n_parts;
                const t1 = total_tiles * (part + 1) / n_parts;
                if (t1 <= t0) continue;
                const params = QkParams{
                    .M = @intCast(step_rows),
                    .K = @intCast(w.k),
                    .N = @intCast(w.n),
                    .G = @intCast(w.groups()),
                    .first_row = @intCast(first_row),
                    .sums_stride = @intCast(self.sums_stride),
                    .tile_first = t0,
                };
                enc.setValue(params, 4);
                enc.dispatchGroups(.{ .width = t1 - t0, .height = 1, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
            }
            first_row += step_rows;
        }
    }
};
