//! Lossless LBF11 BF16 weight packing and GEMV for mlx_tf (memcmp == 0, -30% DRAM).
const std = @import("std");
const objc = @import("objc.zig");
const mtl = @import("metal4.zig");
const stage = @import("metal4_stage.zig");
const kernels = @import("shaders");

const Id = objc.Id;
const Context = mtl.Context;
const Buffer = mtl.Buffer;
const BufferRef = mtl.BufferRef;
const Library = mtl.Library;
const Pipeline = mtl.Pipeline;
const Encoder = mtl.Encoder;

const Meta = extern struct {
    e_base: u32,
    base_pair: u32,
    total_esc: u32,
    n_waves: u32,
};

const Args = extern struct {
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

pub const PackedWeight = struct {
    data: Buffer,
    esc: Buffer,
    row_esc: Buffer,
    n: u32,
    k: u32,
    n_waves: u32,
    e_base: u32,
    base_pair: u32,

    pub fn packedBytes(self: PackedWeight) usize {
        return self.data.len + self.esc.len + self.row_esc.len;
    }

    pub fn free(self: PackedWeight, ctx: *Context) void {
        ctx.freeBuffer(self.row_esc);
        ctx.freeBuffer(self.esc);
        ctx.freeBuffer(self.data);
    }
};

fn align16(n: usize) usize {
    return @max((n + 15) & ~@as(usize, 15), 16);
}

fn dispatchM3(
    enc: Id,
    pso: Pipeline,
    bufs: []const BufferRef,
    bytes_ptr: ?*const anyopaque,
    bytes_len: usize,
    bytes_idx: usize,
    grid_x: usize,
    tg_x: usize,
) void {
    objc.send(void, enc, "setComputePipelineState:", .{pso.id});
    for (bufs, 0..) |b, i| {
        objc.send(void, enc, "setBuffer:offset:atIndex:", .{ b.buf_id, b.offset, i });
    }
    if (bytes_ptr) |ptr| {
        objc.send(void, enc, "setBytes:length:atIndex:", .{ ptr, bytes_len, bytes_idx });
    }
    objc.send(void, enc, "dispatchThreadgroups:threadsPerThreadgroup:", .{
        mtl.Size{ .width = grid_x, .height = 1, .depth = 1 },
        mtl.Size{ .width = tg_x, .height = 1, .depth = 1 },
    });
}

pub const Packer = struct {
    lib: Library,
    hist: Pipeline,
    find_base: Pipeline,
    count_rows: Pipeline,
    scan_blks: Pipeline,
    scan_top: Pipeline,
    scan_add: Pipeline,
    pack: Pipeline,
    unpack_bf16: Pipeline,

    pub fn load(ctx: *const Context) !Packer {
        const lib = try ctx.compileSource(kernels.lbf11, .precise);
        errdefer lib.deinit();
        const hist = try ctx.makePipeline(lib, "tf_lbf11_hist");
        errdefer hist.deinit();
        const find_base = try ctx.makePipeline(lib, "tf_lbf11_find_base");
        errdefer find_base.deinit();
        const count_rows = try ctx.makePipeline(lib, "tf_lbf11_count_rows");
        errdefer count_rows.deinit();
        const scan_blks = try ctx.makePipeline(lib, "tf_lbf11_scan_blk");
        errdefer scan_blks.deinit();
        const scan_top = try ctx.makePipeline(lib, "tf_lbf11_scan_top");
        errdefer scan_top.deinit();
        const scan_add = try ctx.makePipeline(lib, "tf_lbf11_scan_add");
        errdefer scan_add.deinit();
        const pack = try ctx.makePipeline(lib, "tf_lbf11_pack_rows");
        errdefer pack.deinit();
        const unpack_bf16 = try ctx.makePipeline(lib, "tf_lbf11_unpack_bf16");
        return .{
            .lib = lib,
            .hist = hist,
            .find_base = find_base,
            .count_rows = count_rows,
            .scan_blks = scan_blks,
            .scan_top = scan_top,
            .scan_add = scan_add,
            .pack = pack,
            .unpack_bf16 = unpack_bf16,
        };
    }

    pub fn deinit(p: *Packer) void {
        p.unpack_bf16.deinit();
        p.pack.deinit();
        p.scan_add.deinit();
        p.scan_top.deinit();
        p.scan_blks.deinit();
        p.count_rows.deinit();
        p.find_base.deinit();
        p.hist.deinit();
        p.lib.deinit();
    }

    pub fn packRef(p: *const Packer, ctx: *Context, src: BufferRef, n: u32, k: u32) !PackedWeight {
        if (n == 0 or k == 0 or (k & 7) != 0) return error.UnsupportedConfig;
        const pool = objc.Pool.push();
        defer pool.pop();

        const hist = try ctx.allocBufferPrivate(256 * 4);
        defer ctx.freeBuffer(hist);
        const meta_buf = try stage.allocStagingBuffer(ctx, @sizeOf(Meta));
        defer meta_buf.deinit();
        const row_cnt = try ctx.allocBufferPrivate(align16(@as(usize, n) * 4));
        defer ctx.freeBuffer(row_cnt);
        const row_esc = try ctx.allocBufferPrivate(align16(@as(usize, n + 1) * 4));
        defer ctx.freeBuffer(row_esc);
        const nblks: u32 = (n + 511) / 512;
        const blk_sums = try ctx.allocBufferPrivate(align16(@max(@as(usize, nblks), 1) * 4));
        defer ctx.freeBuffer(blk_sums);

        const nk = [2]u32{ n, k };
        const total_u4: u32 = @intCast((@as(u64, n) * @as(u64, k)) >> 3);
        const nb_n = [2]u32{ nblks, n };

        ctx.blitFillZeroSync(hist, 0, 256 * 4);
        {
            const cb = objc.send(Id, ctx.m3_queue, "commandBuffer", .{});
            const enc = objc.send(Id, cb, "computeCommandEncoder", .{});
            dispatchM3(enc, p.hist, &.{ src, hist.view(0) }, &total_u4, @sizeOf(u32), 2, @min(@as(usize, 4096), (@as(usize, total_u4) + 255) / 256), 256);
            dispatchM3(enc, p.find_base, &.{ hist.view(0), meta_buf.view(0) }, &nk, @sizeOf([2]u32), 2, 1, 256);
            dispatchM3(enc, p.count_rows, &.{ src, meta_buf.view(0), row_cnt.view(0) }, &nk, @sizeOf([2]u32), 3, (@as(usize, n) + 3) / 4, 128);
            dispatchM3(enc, p.scan_blks, &.{ row_cnt.view(0), row_esc.view(0), blk_sums.view(0) }, &n, @sizeOf(u32), 3, @as(usize, nblks), 512);
            dispatchM3(enc, p.scan_top, &.{ blk_sums.view(0), row_esc.view(0) }, &nb_n, @sizeOf([2]u32), 2, 1, 512);
            dispatchM3(enc, p.scan_add, &.{ row_esc.view(0), blk_sums.view(0) }, &n, @sizeOf(u32), 2, @as(usize, nblks), 512);
            objc.send(void, enc, "endEncoding", .{});
            objc.send(void, cb, "commit", .{});
            objc.send(void, cb, "waitUntilCompleted", .{});
        }

        const meta: Meta = @as(*const Meta, @ptrCast(@alignCast(meta_buf.ptr))).*;
        const n_waves: u32 = meta.n_waves;
        const data_bytes = align16(@as(usize, n) * @as(usize, n_waves) * 352);
        const esc_bytes = align16(@max(@as(usize, meta.total_esc), 16));
        const row_esc4_bytes = align16(@as(usize, n) * 16);

        const data = try ctx.allocBufferPrivate(data_bytes);
        errdefer ctx.freeBuffer(data);
        const esc = try ctx.allocBufferPrivate(esc_bytes);
        errdefer ctx.freeBuffer(esc);
        const row_esc4 = try ctx.allocBufferPrivate(row_esc4_bytes);
        errdefer ctx.freeBuffer(row_esc4);

        {
            const cb = objc.send(Id, ctx.m3_queue, "commandBuffer", .{});
            const enc = objc.send(Id, cb, "computeCommandEncoder", .{});
            dispatchM3(enc, p.pack, &.{ src, meta_buf.view(0), row_esc.view(0), data.view(0), esc.view(0), row_esc4.view(0) }, &nk, @sizeOf([2]u32), 6, (@as(usize, n) + 3) / 4, 128);
            objc.send(void, enc, "endEncoding", .{});
            objc.send(void, cb, "commit", .{});
            objc.send(void, cb, "waitUntilCompleted", .{});
        }
        return .{
            .data = data,
            .esc = esc,
            .row_esc = row_esc4,
            .n = n,
            .k = k,
            .n_waves = n_waves,
            .e_base = meta.e_base,
            .base_pair = meta.base_pair,
        };
    }

    /// GPU unpack verification: returns true iff every single BF16 byte matches raw_bf16 (memcmp == 0).
    pub fn verifyBitExact(p: *const Packer, ctx: *Context, raw_bf16: []const u8, w: PackedWeight) !bool {
        const expected = @as(usize, w.n) * @as(usize, w.k) * 2;
        if (raw_bf16.len < expected) return false;
        const pool = objc.Pool.push();
        defer pool.pop();
        const out_buf = try stage.allocStagingBuffer(ctx, expected);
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
        const cb = objc.send(Id, ctx.m3_queue, "commandBuffer", .{});
        const enc = objc.send(Id, cb, "computeCommandEncoder", .{});
        dispatchM3(enc, p.unpack_bf16, &.{ w.data.view(0), w.esc.view(0), w.row_esc.view(0), out_buf.view(0) }, &args, @sizeOf(Args), 4, (@as(usize, w.n) + 3) / 4, 128);
        objc.send(void, enc, "endEncoding", .{});
        objc.send(void, cb, "commit", .{});
        objc.send(void, cb, "waitUntilCompleted", .{});
        return std.mem.eql(u8, raw_bf16[0..expected], out_buf.ptr[0..expected]);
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
    lib: Library,
    bf16: [gemv_rbs.len]Pipeline,
    sk4_bf16: [sk_rbs.len]Pipeline,

    pub fn load(ctx: *const Context) !GemvPipelines {
        const lib = try ctx.compileSource(kernels.lbf11, .precise);
        errdefer lib.deinit();
        var out: GemvPipelines = undefined;
        out.lib = lib;
        var nb: usize = 0;
        var ns: usize = 0;
        errdefer {
            for (out.sk4_bf16[0..ns]) |pl| pl.deinit();
            for (out.bf16[0..nb]) |pl| pl.deinit();
        }
        inline for (gemv_rbs, 0..) |rb, i| {
            const nm = std.fmt.comptimePrint("tf_lbf11_gemv_bf16_r{d}", .{rb});
            out.bf16[i] = try ctx.makePipeline(lib, nm);
            nb += 1;
        }
        inline for (sk_rbs, 0..) |rb, i| {
            const nm = std.fmt.comptimePrint("tf_lbf11_sk4_bf16_r{d}", .{rb});
            out.sk4_bf16[i] = try ctx.makePipeline(lib, nm);
            ns += 1;
        }
        return out;
    }

    pub fn deinit(g: *GemvPipelines) void {
        for (g.sk4_bf16) |pl| pl.deinit();
        for (g.bf16) |pl| pl.deinit();
        g.lib.deinit();
    }

    pub fn encode(g: *const GemvPipelines, enc: *Encoder, x: BufferRef, w: PackedWeight, y: BufferRef, rows: u32, ldx: u32, ldo: u32, add_res: bool) void {
        const use_sk4 = w.n <= 4096 and w.n_waves >= 4 and (w.n_waves & 3) == 0;
        var r0: u32 = 0;
        while (r0 < rows) {
            const chunk: u32 = @min(rows - r0, 16);
            const args: Args = .{
                .K = w.k,
                .N = w.n,
                .rows = chunk,
                .x_stride = ldx,
                .y_stride = ldo,
                .col_off = 0,
                .act_mode = 0,
                .streams = 1,
                .e_base = w.e_base,
                .base_pair = w.base_pair,
                .flags = if (add_res) 1 else 0,
            };
            const rx = x.at(@as(usize, r0) * @as(usize, ldx) * 2);
            const ry = y.at(@as(usize, r0) * @as(usize, ldo) * 2);
            enc.setPipeline(if (use_sk4) g.sk4_bf16[skSlot(chunk)] else g.bf16[gemvSlot(chunk)]);
            enc.setRef(rx, 0);
            enc.setRef(w.data.view(0), 1);
            enc.setRef(w.esc.view(0), 2);
            enc.setRef(w.row_esc.view(0), 3);
            enc.setRef(ry, 4);
            enc.setValue(args, 5);
            const gx: usize = if (use_sk4) w.n else (@as(usize, w.n) + 3) / 4;
            enc.dispatchGroups(.{ .width = gx, .height = 1, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
            r0 += chunk;
        }
    }
};

pub fn enabled(_: *const Context) bool {
    if (std.c.getenv("MLX_TF_LBF11")) |raw| {
        const s = std.mem.span(raw);
        if (std.mem.eql(u8, s, "0") or std.mem.eql(u8, s, "false")) return false;
    }
    return true;
}

pub fn packBf16IfEligible(ctx: *Context, packer: *const Packer, bufs: *std.ArrayList(Buffer), a: std.mem.Allocator, m: anytype) void {
    if (m.lbf11 != null or m.n < 128 or m.k < 256 or (m.k & 7) != 0) return;
    const pw = packer.packRef(ctx, m.ref, m.n, m.k) catch return;
    bufs.appendSlice(a, &.{ pw.data, pw.esc, pw.row_esc }) catch {
        pw.free(ctx);
        return;
    };
    m.lbf11 = pw;
}

pub fn packLinear(ctx: *Context, packer: *const Packer, bufs: *std.ArrayList(Buffer), a: std.mem.Allocator, lw: anytype) void {
    switch (lw.*) {
        .bf16 => |*m| packBf16IfEligible(ctx, packer, bufs, a, m),
        .concat => |*cc| {
            for (cc.parts[0..cc.count]) |*pt| {
                if (pt.* == .bf16) packBf16IfEligible(ctx, packer, bufs, a, &pt.bf16);
            }
        },
        else => {},
    }
}

pub fn packModelWeights(ctx: *Context, w: anytype) void {
    if (!enabled(ctx)) return;
    var packer = Packer.load(ctx) catch return;
    defer packer.deinit();
    packLinear(ctx, &packer, &w.buffers, w.a, &w.lm_head);
    for (w.layers) |*l| {
        inline for (.{
            "in_proj_qkv",    "in_proj_z",   "in_proj_b", "in_proj_a",   "out_proj",
            "q_proj",         "k_proj",      "v_proj",    "o_proj",      "q_a_proj",
            "q_b_proj",       "kv_a_proj",   "kv_b_proj", "gate_proj",   "up_proj",
            "down_proj",      "shared_gate", "shared_up", "shared_down", "mamba_in_proj",
            "mamba_out_proj",
        }) |field| {
            if (@hasField(@TypeOf(l.*), field)) {
                const ptr = &@field(l.*, field);
                if (@typeInfo(@TypeOf(ptr.*)) == .optional) {
                    if (ptr.*) |*inner| packLinear(ctx, &packer, &w.buffers, w.a, inner);
                } else {
                    packLinear(ctx, &packer, &w.buffers, w.a, ptr);
                }
            }
        }
    }
}
