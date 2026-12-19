//! Shared Core Metal LBF11: 100% bit-exact lossless 11.2-bit BF16 packer and roofline GEMV (memcmp == 0).
const std = @import("std");
const types = @import("types.zig");
const objc = @import("objc.zig");
const Device = @import("device.zig").Device;
const Buffer = @import("device.zig").Buffer;
const Library = @import("library.zig").Library;
const CompileOptions = @import("library.zig").CompileOptions;
const Pipeline = @import("library.zig").Pipeline;
const ComputeEncoder = @import("command.zig").ComputeEncoder;

pub const wave_bytes: usize = 352;

pub const Meta = extern struct {
    e_base: u32,
    base_pair: u32,
    total_esc: u32,
    n_waves: u32,
};

pub const Args = extern struct {
    K: u32,
    N: u32,
    rows: u32,
    x_stride: u32,
    y_stride: u32,
    col_off: u32,
    act_mode: u32,
    streams: u32,
    e_base: u32,
    base_pair: u32,
    flags: u32,
    pad0: u32 = 0,
};

pub const DualArgs = extern struct {
    K: u32,
    N: u32,
    rows: u32,
    x_stride: u32,
    y_stride: u32,
    e_base_g: u32,
    base_pair_g: u32,
    e_base_u: u32,
    base_pair_u: u32,
    pad0: u32 = 0,
};

pub const PackedWeight = struct {
    data: Buffer,
    esc: Buffer,
    row_esc: Buffer,
    n: u32,
    k: u32,
    e_base: u32,
    base_pair: u32,
    total_esc: u32,
    n_waves: u32,

    pub fn packedBytes(self: PackedWeight) usize {
        return self.data.length() + self.esc.length() + self.row_esc.length();
    }

    pub fn deinit(self: *PackedWeight) void {
        self.row_esc.deinit();
        self.esc.deinit();
        self.data.deinit();
    }
};

fn align16(v: usize) usize {
    return (v + 15) & ~@as(usize, 15);
}

pub const Packer = struct {
    hist: Pipeline,
    find_base: Pipeline,
    count_rows: Pipeline,
    scan_blk: Pipeline,
    scan_top: Pipeline,
    scan_add: Pipeline,
    pack_rows: Pipeline,
    unpack_bf16: Pipeline,

    pub fn load(device: Device, pack_source: []const u8) !Packer {
        const pool = objc.Pool.push();
        defer pool.pop();
        const lib = try Library.fromSourceNoLog(device, pack_source, CompileOptions.mlx());
        defer lib.deinit();
        const hist = try Pipeline.initOptional(device, lib, "tf_lbf11_hist", false);
        errdefer hist.deinit();
        const find_base = try Pipeline.initOptional(device, lib, "tf_lbf11_find_base", false);
        errdefer find_base.deinit();
        const count_rows = try Pipeline.initOptional(device, lib, "tf_lbf11_count_rows", false);
        errdefer count_rows.deinit();
        const scan_blk = try Pipeline.initOptional(device, lib, "tf_lbf11_scan_blk", false);
        errdefer scan_blk.deinit();
        const scan_top = try Pipeline.initOptional(device, lib, "tf_lbf11_scan_top", false);
        errdefer scan_top.deinit();
        const scan_add = try Pipeline.initOptional(device, lib, "tf_lbf11_scan_add", false);
        errdefer scan_add.deinit();
        const pack_rows = try Pipeline.initOptional(device, lib, "tf_lbf11_pack_rows", false);
        errdefer pack_rows.deinit();
        const unpack_bf16 = try Pipeline.initOptional(device, lib, "tf_lbf11_unpack_bf16", false);
        return .{
            .hist = hist,
            .find_base = find_base,
            .count_rows = count_rows,
            .scan_blk = scan_blk,
            .scan_top = scan_top,
            .scan_add = scan_add,
            .pack_rows = pack_rows,
            .unpack_bf16 = unpack_bf16,
        };
    }

    pub fn deinit(p: *Packer) void {
        p.unpack_bf16.deinit();
        p.pack_rows.deinit();
        p.scan_add.deinit();
        p.scan_top.deinit();
        p.scan_blk.deinit();
        p.count_rows.deinit();
        p.find_base.deinit();
        p.hist.deinit();
    }

    /// Packs a BF16 [n, k] GPU buffer (k % 8 == 0) into Private|untracked LBF11 via a transient Metal 3 queue.
    pub fn packBuffer(p: *const Packer, device: Device, src_buf: Buffer, src_off: usize, n: u32, k: u32) !PackedWeight {
        if (n == 0 or k == 0 or (k & 7) != 0) return error.BadLbf11Shape;
        const total_u4_64: u64 = (@as(u64, n) * @as(u64, k)) >> 3;
        if (total_u4_64 > std.math.maxInt(u32)) return error.BadLbf11Shape;
        const pool = objc.Pool.push();
        defer pool.pop();
        const load_q = try device.queue();
        defer load_q.deinit();

        const priv = types.ResourceOptions.private | types.ResourceOptions.untracked;
        const shared = types.ResourceOptions.shared | types.ResourceOptions.untracked;
        const hist = try device.buffer(256 * 4, priv);
        defer hist.deinit();
        const meta_buf = try device.buffer(@sizeOf(Meta), shared);
        defer meta_buf.deinit();
        const row_cnt = try device.buffer(align16(@as(usize, n) * 4), priv);
        defer row_cnt.deinit();
        const row_esc = try device.buffer(align16(@as(usize, n + 1) * 4), priv);
        defer row_esc.deinit();
        const nblks: u32 = (n + 511) / 512;
        const blk_sums = try device.buffer(align16(@max(@as(usize, nblks), 1) * 4), priv);
        defer blk_sums.deinit();

        const nk = [2]u32{ n, k };
        const total_u4: u32 = @intCast(total_u4_64);
        const nb_n = [2]u32{ nblks, n };

        const cb1 = load_q.commandBuffer();
        const bl = cb1.blit();
        bl.fill(hist, 0, 256 * 4, 0);
        bl.end();
        const e1 = cb1.compute(.serial);
        e1.setPipeline(p.hist);
        e1.setBuffer(src_buf, src_off, 0);
        e1.setBuffer(hist, 0, 1);
        e1.setValue(total_u4, 2);
        e1.dispatchGroups(types.Size.of(@min(@as(usize, 4096), (@as(usize, total_u4) + 255) / 256), 1, 1), types.Size.of(256, 1, 1));

        e1.setPipeline(p.find_base);
        e1.setBuffer(hist, 0, 0);
        e1.setBuffer(meta_buf, 0, 1);
        e1.setValue(nk, 2);
        e1.dispatchGroups(types.Size.of(1, 1, 1), types.Size.of(256, 1, 1));

        e1.setPipeline(p.count_rows);
        e1.setBuffer(src_buf, src_off, 0);
        e1.setBuffer(meta_buf, 0, 1);
        e1.setBuffer(row_cnt, 0, 2);
        e1.setValue(nk, 3);
        e1.dispatchGroups(types.Size.of((@as(usize, n) + 3) / 4, 1, 1), types.Size.of(128, 1, 1));

        e1.setPipeline(p.scan_blk);
        e1.setBuffer(row_cnt, 0, 0);
        e1.setBuffer(row_esc, 0, 1);
        e1.setBuffer(blk_sums, 0, 2);
        e1.setValue(n, 3);
        e1.dispatchGroups(types.Size.of(nblks, 1, 1), types.Size.of(512, 1, 1));

        e1.setPipeline(p.scan_top);
        e1.setBuffer(blk_sums, 0, 0);
        e1.setBuffer(row_esc, 0, 1);
        e1.setValue(nb_n, 2);
        e1.dispatchGroups(types.Size.of(1, 1, 1), types.Size.of(512, 1, 1));

        e1.setPipeline(p.scan_add);
        e1.setBuffer(row_esc, 0, 0);
        e1.setBuffer(blk_sums, 0, 1);
        e1.setValue(n, 2);
        e1.dispatchGroups(types.Size.of(nblks, 1, 1), types.Size.of(512, 1, 1));
        e1.end();
        cb1.commit();
        cb1.wait();
        if (cb1.failure() != null) return error.Lbf11GpuFailed;

        const meta = meta_buf.slice(Meta, 1)[0];
        const data_bytes = align16(@as(usize, n) * @as(usize, meta.n_waves) * wave_bytes);
        const esc_bytes = align16(@max(@as(usize, meta.total_esc), 16));
        const row_esc4_bytes = align16(@as(usize, n) * 16);

        const data_buf = try device.buffer(@max(data_bytes, 16), priv);
        errdefer data_buf.deinit();
        const esc_buf = try device.buffer(esc_bytes, priv);
        errdefer esc_buf.deinit();
        const row_esc4_buf = try device.buffer(@max(row_esc4_bytes, 16), priv);
        errdefer row_esc4_buf.deinit();

        const cb2 = load_q.commandBuffer();
        const e2 = cb2.compute(.serial);
        e2.setPipeline(p.pack_rows);
        e2.setBuffer(src_buf, src_off, 0);
        e2.setBuffer(meta_buf, 0, 1);
        e2.setBuffer(row_esc, 0, 2);
        e2.setBuffer(data_buf, 0, 3);
        e2.setBuffer(esc_buf, 0, 4);
        e2.setBuffer(row_esc4_buf, 0, 5);
        e2.setValue(nk, 6);
        e2.dispatchGroups(types.Size.of((@as(usize, n) + 3) / 4, 1, 1), types.Size.of(128, 1, 1));
        e2.end();
        cb2.commit();
        cb2.wait();
        if (cb2.failure() != null) return error.Lbf11GpuFailed;

        return .{
            .data = data_buf,
            .esc = esc_buf,
            .row_esc = row_esc4_buf,
            .n = n,
            .k = k,
            .e_base = meta.e_base,
            .base_pair = meta.base_pair,
            .total_esc = meta.total_esc,
            .n_waves = meta.n_waves,
        };
    }

    /// Unpacks a PackedWeight on GPU and returns true iff every single BF16 byte equals `raw_bf16` (memcmp == 0).
    pub fn verifyBitExact(p: *const Packer, device: Device, raw_bf16: []const u8, w: PackedWeight) !bool {
        const expected = @as(usize, w.n) * @as(usize, w.k) * 2;
        if (raw_bf16.len != expected) return false;
        const pool = objc.Pool.push();
        defer pool.pop();
        const load_q = try device.queue();
        defer load_q.deinit();
        const out_buf = try device.buffer(@max(expected, 16), types.ResourceOptions.shared | types.ResourceOptions.untracked);
        defer out_buf.deinit();
        const args: Args = .{
            .K = w.k,
            .N = w.n,
            .rows = 1,
            .x_stride = w.k,
            .y_stride = w.n,
            .col_off = 0,
            .act_mode = 0,
            .streams = 1,
            .e_base = w.e_base,
            .base_pair = w.base_pair,
            .flags = 0,
        };
        const cb = load_q.commandBuffer();
        const enc = cb.compute(.serial);
        enc.setPipeline(p.unpack_bf16);
        enc.setBuffer(w.data, 0, 0);
        enc.setBuffer(w.esc, 0, 1);
        enc.setBuffer(w.row_esc, 0, 2);
        enc.setBuffer(out_buf, 0, 3);
        enc.setValue(args, 4);
        enc.dispatchGroups(types.Size.of((@as(usize, w.n) + 3) / 4, 1, 1), types.Size.of(128, 1, 1));
        enc.end();
        cb.commit();
        cb.wait();
        if (cb.failure() != null) return error.Lbf11GpuFailed;
        return std.mem.eql(u8, raw_bf16, out_buf.contents()[0..expected]);
    }
};

const gemv_rbs = [_]u32{ 1, 2, 3, 4, 5, 8, 12, 16 };
const sk_rbs = [_]u32{ 1, 2, 4, 8, 16 };

fn gemvSlot(rows: u32) usize {
    inline for (gemv_rbs, 0..) |rb, i| if (rows <= rb) return i;
    return gemv_rbs.len - 1;
}

fn skSlot(rows: u32) usize {
    inline for (sk_rbs, 0..) |rb, i| if (rows <= rb) return i;
    return sk_rbs.len - 1;
}

pub const GemvPipelines = struct {
    bf16: [gemv_rbs.len]Pipeline,
    f32: [gemv_rbs.len]Pipeline,
    sk4_bf16: [sk_rbs.len]Pipeline,
    sk4_f32: [sk_rbs.len]Pipeline,
    gu_swiglu: [sk_rbs.len]Pipeline,

    pub fn load(device: Device, gemv_source: []const u8) !GemvPipelines {
        const pool = objc.Pool.push();
        defer pool.pop();
        const lib = try Library.fromSourceNoLog(device, gemv_source, CompileOptions.mlx());
        defer lib.deinit();
        var out: GemvPipelines = undefined;
        var n_bf: usize = 0;
        var n_f32: usize = 0;
        var n_sk_bf: usize = 0;
        var n_sk_f32: usize = 0;
        var n_gu: usize = 0;
        errdefer {
            for (out.gu_swiglu[0..n_gu]) |pl| pl.deinit();
            for (out.sk4_f32[0..n_sk_f32]) |pl| pl.deinit();
            for (out.sk4_bf16[0..n_sk_bf]) |pl| pl.deinit();
            for (out.f32[0..n_f32]) |pl| pl.deinit();
            for (out.bf16[0..n_bf]) |pl| pl.deinit();
        }
        inline for (gemv_rbs, 0..) |rb, i| {
            const name_bf = std.fmt.comptimePrint("tf_lbf11_gemv_bf16_r{d}", .{rb});
            out.bf16[i] = try Pipeline.initOptional(device, lib, name_bf, false);
            n_bf += 1;
        }
        inline for (gemv_rbs, 0..) |rb, i| {
            const name_f = std.fmt.comptimePrint("tf_lbf11_gemv_f32_r{d}", .{rb});
            out.f32[i] = try Pipeline.initOptional(device, lib, name_f, false);
            n_f32 += 1;
        }
        inline for (sk_rbs, 0..) |rb, i| {
            const name_s = std.fmt.comptimePrint("tf_lbf11_sk4_bf16_r{d}", .{rb});
            out.sk4_bf16[i] = try Pipeline.initOptional(device, lib, name_s, false);
            n_sk_bf += 1;
        }
        inline for (sk_rbs, 0..) |rb, i| {
            const name_s = std.fmt.comptimePrint("tf_lbf11_sk4_f32_r{d}", .{rb});
            out.sk4_f32[i] = try Pipeline.initOptional(device, lib, name_s, false);
            n_sk_f32 += 1;
        }
        inline for (sk_rbs, 0..) |rb, i| {
            const name_g = std.fmt.comptimePrint("tf_lbf11_gu_swiglu_r{d}", .{rb});
            out.gu_swiglu[i] = try Pipeline.initOptional(device, lib, name_g, false);
            n_gu += 1;
        }
        return out;
    }

    pub fn deinit(g: *GemvPipelines) void {
        for (g.gu_swiglu) |pl| pl.deinit();
        for (g.sk4_f32) |pl| pl.deinit();
        for (g.sk4_bf16) |pl| pl.deinit();
        for (g.f32) |pl| pl.deinit();
        for (g.bf16) |pl| pl.deinit();
    }

    /// Dispatches bit-exact LBF11 GEMV for any `rows >= 1`, chunking by 16 rows when `rows > 16`.
    pub fn encode(
        g: *const GemvPipelines,
        enc: ComputeEncoder,
        x_buf: Buffer,
        x_off: usize,
        w: PackedWeight,
        y_buf: Buffer,
        y_off: usize,
        rows: u32,
        x_stride: u32,
        y_stride: u32,
        col_off: u32,
        act_mode: u32,
        streams: u32,
        out_f32: bool,
        add_res: bool,
    ) void {
        const y_elem: usize = if (out_f32) 4 else 2;
        const use_sk4 = w.n <= 4096 and w.n_waves >= 4 and (w.n_waves & 3) == 0;
        var r0: u32 = 0;
        while (r0 < rows) {
            const chunk: u32 = @min(rows - r0, 16);
            const args: Args = .{
                .K = w.k,
                .N = w.n,
                .rows = chunk,
                .x_stride = x_stride,
                .y_stride = y_stride,
                .col_off = col_off,
                .act_mode = act_mode,
                .streams = streams,
                .e_base = w.e_base,
                .base_pair = w.base_pair,
                .flags = if (add_res) 1 else 0,
            };
            const rx_off = x_off + @as(usize, r0) * @as(usize, x_stride) * 2;
            const ry_off = y_off + @as(usize, r0) * @as(usize, y_stride) * y_elem;
            if (use_sk4) {
                const slot = skSlot(chunk);
                enc.setPipeline(if (out_f32) g.sk4_f32[slot] else g.sk4_bf16[slot]);
                enc.setBuffer(x_buf, rx_off, 0);
                enc.setBuffer(w.data, 0, 1);
                enc.setBuffer(w.esc, 0, 2);
                enc.setBuffer(w.row_esc, 0, 3);
                enc.setBuffer(y_buf, ry_off, 4);
                enc.setValue(args, 5);
                enc.dispatchGroups(types.Size.of(w.n, 1, 1), types.Size.of(128, 1, 1));
            } else {
                const slot = gemvSlot(chunk);
                enc.setPipeline(if (out_f32) g.f32[slot] else g.bf16[slot]);
                enc.setBuffer(x_buf, rx_off, 0);
                enc.setBuffer(w.data, 0, 1);
                enc.setBuffer(w.esc, 0, 2);
                enc.setBuffer(w.row_esc, 0, 3);
                enc.setBuffer(y_buf, ry_off, 4);
                enc.setValue(args, 5);
                enc.dispatchGroups(types.Size.of((@as(usize, w.n) + 3) / 4, 1, 1), types.Size.of(128, 1, 1));
            }
            r0 += chunk;
        }
    }

    /// Dispatches fused bit-exact LBF11 Gate + Up + BF16 SwiGLU for any `rows >= 1`.
    pub fn encodeGuSwiglu(
        g: *const GemvPipelines,
        enc: ComputeEncoder,
        x_buf: Buffer,
        x_off: usize,
        wg: PackedWeight,
        wu: PackedWeight,
        y_buf: Buffer,
        y_off: usize,
        rows: u32,
        x_stride: u32,
        y_stride: u32,
    ) void {
        var r0: u32 = 0;
        while (r0 < rows) {
            const chunk: u32 = @min(rows - r0, 16);
            const args: DualArgs = .{
                .K = wg.k,
                .N = wg.n,
                .rows = chunk,
                .x_stride = x_stride,
                .y_stride = y_stride,
                .e_base_g = wg.e_base,
                .base_pair_g = wg.base_pair,
                .e_base_u = wu.e_base,
                .base_pair_u = wu.base_pair,
            };
            const rx_off = x_off + @as(usize, r0) * @as(usize, x_stride) * 2;
            const ry_off = y_off + @as(usize, r0) * @as(usize, y_stride) * 2;
            enc.setPipeline(g.gu_swiglu[skSlot(chunk)]);
            enc.setBuffer(x_buf, rx_off, 0);
            enc.setBuffer(wg.data, 0, 1);
            enc.setBuffer(wg.esc, 0, 2);
            enc.setBuffer(wg.row_esc, 0, 3);
            enc.setBuffer(wu.data, 0, 4);
            enc.setBuffer(wu.esc, 0, 5);
            enc.setBuffer(wu.row_esc, 0, 6);
            enc.setBuffer(y_buf, ry_off, 7);
            enc.setValue(args, 8);
            enc.dispatchGroups(types.Size.of((@as(usize, wg.n) + 3) / 4, 1, 1), types.Size.of(128, 1, 1));
            r0 += chunk;
        }
    }
};

test "lbf11: struct ABI sizes match Metal layouts" {
    try std.testing.expectEqual(@as(usize, 16), @sizeOf(Meta));
    try std.testing.expectEqual(@as(usize, 48), @sizeOf(Args));
    try std.testing.expectEqual(@as(usize, 40), @sizeOf(DualArgs));
    try std.testing.expectEqual(@as(usize, 0), gemvSlot(1));
    try std.testing.expectEqual(@as(usize, 7), gemvSlot(16));
    try std.testing.expectEqual(@as(usize, 2), skSlot(4));
}
