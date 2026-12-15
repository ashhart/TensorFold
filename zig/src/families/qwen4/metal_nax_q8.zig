//! Qwen4 Metal 4 NAX u8 HC pair and fused o_proj + HC writeback: opt-in, unwired, lossless mlx8 repack only.
const std = @import("std");

pub const source: []const u8 = @embedFile("metal_nax_q8.metal");

/// TF_QWEN4_NAX_HC_PAIR=1 selects the NAX u8 HC down + inject and up-mix pair (default off; changes bits).
pub const hc_pair_env = "TF_QWEN4_NAX_HC_PAIR";
/// TF_QWEN4_NAX_OPROJ_HC=1 selects o_proj fused with the HC writeback; needs the pair (default off; changes bits).
pub const oproj_hc_env = "TF_QWEN4_NAX_OPROJ_HC";

/// Whether the HC pair is chosen; malformed values are refused rather than read as off.
pub fn hcPairChosen() !bool {
    return @import("sys").environment.read(bool, hc_pair_env, false);
}

/// Whether the fused o_proj + HC writeback is chosen; it runs only together with the pair.
pub fn oprojHcChosen() !bool {
    if (!try hcPairChosen()) return false;
    return @import("sys").environment.read(bool, oproj_hc_env, false);
}

pub const pipe_names = [_][:0]const u8{
    "tf_nax_u8_hc_down_n32_ks16_m8",
    "tf_nax_u8_hc_upmix_128_16sg_sum_m8",
    "tf_nax_u8_n16_m8_s16_hcwb",
};
pub const Pipe = enum(u8) { hc_down, hc_upmix, oproj_hcwb };

/// Metal 4.0 for the tensor ops and precise fp32 functions for the HC activation; loader and both inventories share it.
pub const metal_std = "metal4.0";
pub fn compileOptions(comptime M: type) M.CompileOptions {
    return .{ .language = M.types.languageVersion(4, 0), .math_functions = .precise };
}

/// The loader's device gate: Metal 4 tensor units.
pub fn available(device: anytype) bool {
    return device.tensorUnits();
}

/// Shapes the kernels are written for (Qwen4 hidden 2048, 4 streams, HC down K = 4 * 2048).
pub const hc_streams: usize = 4;
pub const hc_hidden: usize = 2048;
pub const hc_down_k: usize = 8192;
pub const hc_down_cols: usize = 256;
pub const hc_inject_cols: usize = 4;
/// Down columns, inject columns and zero padding to whole N32 tiles.
pub const hc_down_padded: usize = 288;
pub const max_rows: usize = 8;
/// Bytes of one SUM buffer (int per padded column per row) and one HC_SS buffer (int per stream per row).
pub const sum_bytes: usize = max_rows * hc_down_padded * 4;
pub const ss_bytes: usize = max_rows * hc_streams * 4;

pub const HcPairArgs = extern struct {
    m: u32,
    hidden: u32,
    streams: u32,
    k: u32,
    m_ext: u32,
    has_inj: u32,
    use_rv: u32,
    eps: f32,
};

pub const OProjHcWbArgs = extern struct {
    m: u32,
    n: u32,
    k: u32,
    m_ext: u32,
    round_mid: u32,
};

comptime {
    if (@sizeOf(HcPairArgs) != 32 or @sizeOf(OProjHcWbArgs) != 20) @compileError("NAX HC argument layout differs from metal_nax_q8.metal");
}

/// Rows the kernels may read past `rows`: whole 16-row tiles when the buffer holds them, else `rows`.
pub fn safeMExt(buffer_len: usize, x_off: usize, rows: usize, k: usize) u32 {
    const rows_pad = ((rows + 15) / 16) * 16;
    if (x_off + rows_pad * k * 2 <= buffer_len) return @intCast(rows_pad);
    return @intCast(rows);
}

/// Shape rule shared by both kernels' callers: 2..8 rows of the 4-stream, 2048-wide HC.
pub fn hcRowsFit(rows: usize, hidden: usize, streams: usize) bool {
    return rows >= 2 and rows <= max_rows and hidden == hc_hidden and streams == hc_streams;
}

pub fn Engine(comptime M: type) type {
    return struct {
        const Self = @This();

        pub const Weight = struct {
            words: M.Buffer,
            sb: M.Buffer,
            n: u32,
            k: u32,
            n_tile: u32,

            pub fn deinit(w: Weight) void {
                w.words.deinit();
                w.sb.deinit();
            }
        };

        /// One untouched mlx8 matrix: `n` rows of k/4 u32 words, and a bf16 scale and bias per row and group of 64.
        pub const Mlx8Src = struct {
            w: [*]const u32,
            s: [*]const u16,
            b: [*]const u16,
            n: usize,
        };

        pipes: [pipe_names.len]M.Pipeline,

        /// Compiles the three pipelines; refuses devices without Metal 4 tensor units.
        pub fn load(device: M.Device) !Self {
            if (!available(device)) return error.Unsupported;
            const lib = try M.Library.fromSource(device, source, compileOptions(M));
            defer lib.deinit();
            var pipes: [pipe_names.len]M.Pipeline = undefined;
            var made: usize = 0;
            errdefer for (pipes[0..made]) |p| p.deinit();
            for (pipe_names, 0..) |name, i| {
                pipes[i] = try M.Pipeline.init(device, lib, name, false);
                made = i + 1;
            }
            return .{ .pipes = pipes };
        }

        pub fn deinit(self: *Self) void {
            for (self.pipes) |p| p.deinit();
            self.* = undefined;
        }

        fn pipe(self: *const Self, p: Pipe) M.Pipeline {
            return self.pipes[@backingInt(p)];
        }

        fn buffers(device: M.Device, n: usize, k: usize) !struct { M.Buffer, M.Buffer } {
            const opts = M.ResourceOptions.shared | M.ResourceOptions.untracked;
            const words = try device.buffer(n * k, opts);
            errdefer words.deinit();
            const sb = try device.buffer((k / 64) * n * 4, opts);
            return .{ words, sb };
        }

        /// Copies source row `row` into output column `col` of tile `tile`: 16 words a group, scale and bias beside.
        fn copyRow(out_w: []u32, out_sb: []u16, n_out: usize, tile_n: usize, k: usize, tile: usize, col: usize, out_row: usize, src: Mlx8Src, row: usize) void {
            const ng = k / 64;
            const rw = k / 4;
            for (0..ng) |gi| {
                const dst = ((tile * ng + gi) * tile_n + col) * 16;
                @memcpy(out_w[dst..][0..16], src.w[row * rw + gi * 16 ..][0..16]);
                const sbi = (gi * n_out + out_row) * 2;
                out_sb[sbi] = src.s[row * ng + gi];
                out_sb[sbi + 1] = src.b[row * ng + gi];
            }
        }

        /// Lossless repack of 1..4 mlx8 matrices along N: [N/tile][K/64][tile][64] u8 + SB[K/64][N][2] bf16.
        pub fn packMlx8Concat(device: M.Device, srcs: []const Mlx8Src, k: usize, n_tile: u32) !Weight {
            if (srcs.len == 0 or srcs.len > 4) return error.InvalidNaxPack;
            if (k == 0 or (k & 63) != 0) return error.InvalidNaxPack;
            if (n_tile != 16 and n_tile != 32) return error.InvalidNaxPack;
            var n_tot: usize = 0;
            for (srcs) |s| {
                if (s.n == 0 or (s.n % n_tile) != 0) return error.InvalidNaxPack;
                n_tot += s.n;
            }
            const words_buf, const sb_buf = try buffers(device, n_tot, k);
            const out_w = words_buf.slice(u32, n_tot * k / 4);
            const out_sb = sb_buf.slice(u16, (k / 64) * n_tot * 2);
            const nt: usize = n_tile;
            var base: usize = 0;
            for (srcs) |src| {
                for (0..src.n) |row| {
                    const out_row = base + row;
                    copyRow(out_w, out_sb, n_tot, nt, k, out_row / nt, out_row % nt, out_row, src, row);
                }
                base += src.n;
            }
            return .{ .words = words_buf, .sb = sb_buf, .n = @intCast(n_tot), .k = @intCast(k), .n_tile = n_tile };
        }

        /// Packs HC down (256 rows) and the optional inject (4 rows) as 288 N32 columns for K = 8192; the rest is zero.
        pub fn packHcDownInjectN32(device: M.Device, down: Mlx8Src, inj_opt: ?Mlx8Src, k: usize) !Weight {
            if (down.n != hc_down_cols or k != hc_down_k) return error.InvalidNaxPack;
            if (inj_opt) |inj| if (inj.n != hc_inject_cols) return error.InvalidNaxPack;
            const n = hc_down_padded;
            const words_buf, const sb_buf = try buffers(device, n, k);
            const out_w = words_buf.slice(u32, n * k / 4);
            const out_sb = sb_buf.slice(u16, (k / 64) * n * 2);
            @memset(out_w, 0);
            @memset(out_sb, 0);
            for (0..hc_down_cols) |row| copyRow(out_w, out_sb, n, 32, k, row / 32, row % 32, row, down, row);
            if (inj_opt) |inj| {
                for (0..hc_inject_cols) |row| copyRow(out_w, out_sb, n, 32, k, hc_down_cols / 32, row, hc_down_cols + row, inj, row);
            }
            return .{ .words = words_buf, .sb = sb_buf, .n = @intCast(n), .k = @intCast(k), .n_tile = 32 };
        }

        /// HC down + inject (N32 storage) into `sum_cur`, then the up-mix (N16 storage); zeroes `sum_next`.
        pub fn encodeHcDownUpMixN32M8(
            self: *const Self,
            enc: M.ComputeEncoder,
            w_down_inj: Weight,
            w_up_n16: Weight,
            x_buf: M.Buffer,
            x_off: usize,
            sum_cur: M.Buffer,
            sum_next: M.Buffer,
            mixed_buf: M.Buffer,
            mixed_off: usize,
            inj_buf: M.Buffer,
            inj_off: usize,
            has_inj: bool,
            ss_opt: ?M.Buffer,
            eps: f32,
            rows: usize,
            hidden: usize,
            streams: usize,
        ) error{InvalidNaxPack}!void {
            if (w_down_inj.n_tile != 32 or w_up_n16.n_tile != 16) return error.InvalidNaxPack;
            const ss_buf = ss_opt orelse sum_cur;
            const args: HcPairArgs = .{
                .m = @intCast(rows),
                .hidden = @intCast(hidden),
                .streams = @intCast(streams),
                .k = w_down_inj.k,
                .m_ext = safeMExt(x_buf.length(), x_off, rows, w_down_inj.k),
                .has_inj = @intFromBool(has_inj),
                .use_rv = @intFromBool(ss_opt != null),
                .eps = eps,
            };
            enc.setPipeline(self.pipe(.hc_down));
            enc.setBuffer(x_buf, x_off, 0);
            enc.setBuffer(w_down_inj.words, 0, 1);
            enc.setBuffer(w_down_inj.sb, 0, 2);
            enc.setBuffer(sum_cur, 0, 3);
            enc.setBuffer(ss_buf, 0, 4);
            enc.setValue(args, 5);
            enc.dispatchGroups(M.Size.of(hc_down_padded / 32, 16, 1), M.Size.of(256, 1, 1));
            enc.barrier();

            enc.setPipeline(self.pipe(.hc_upmix));
            enc.setBuffer(sum_cur, 0, 0);
            enc.setBuffer(sum_next, 0, 1);
            enc.setBuffer(w_up_n16.words, 0, 2);
            enc.setBuffer(w_up_n16.sb, 0, 3);
            enc.setBuffer(x_buf, x_off, 4);
            enc.setBuffer(mixed_buf, mixed_off, 5);
            enc.setBuffer(inj_buf, inj_off, 6);
            enc.setBuffer(ss_buf, 0, 7);
            enc.setValue(args, 8);
            enc.dispatchGroups(M.Size.of(hidden / 16, 1, 1), M.Size.of(512, 1, 1));
            enc.barrier();
        }

        /// o_proj on N32-packed weights (16-column compute tiles) fused with HC writeback, norm and next HC_SS.
        pub fn encodeOProjHcWbM8(
            self: *const Self,
            enc: M.ComputeEncoder,
            w: Weight,
            x_buf: M.Buffer,
            x_off: usize,
            h_buf: M.Buffer,
            h_off: usize,
            inj_buf: M.Buffer,
            inj_off: usize,
            nw_buf: M.Buffer,
            out_buf: M.Buffer,
            out_off: usize,
            ss_cur: M.Buffer,
            ss_next: M.Buffer,
            rows: usize,
            round_mid: bool,
        ) error{InvalidNaxPack}!void {
            if (w.n_tile != 32 or w.n % 32 != 0) return error.InvalidNaxPack;
            const args: OProjHcWbArgs = .{
                .m = @intCast(rows),
                .n = w.n,
                .k = w.k,
                .m_ext = safeMExt(x_buf.length(), x_off, rows, w.k),
                .round_mid = @intFromBool(round_mid),
            };
            enc.setPipeline(self.pipe(.oproj_hcwb));
            enc.setBuffer(x_buf, x_off, 0);
            enc.setBuffer(w.words, 0, 1);
            enc.setBuffer(w.sb, 0, 2);
            enc.setBuffer(h_buf, h_off, 3);
            enc.setBuffer(inj_buf, inj_off, 4);
            enc.setBuffer(nw_buf, 0, 5);
            enc.setBuffer(out_buf, out_off, 6);
            enc.setBuffer(ss_cur, 0, 7);
            enc.setBuffer(ss_next, 0, 8);
            enc.setValue(args, 9);
            enc.dispatchGroups(M.Size.of((w.n + 15) / 16, 1, 1), M.Size.of(512, 1, 1));
            enc.barrier();
        }
    };
}
