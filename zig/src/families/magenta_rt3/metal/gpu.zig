//! Magenta RealTime 3 Metal device owner: one command queue, runtime-compiled Metal library, slot buffers.
const std = @import("std");
const mtl = @import("metal");
const sources = @import("kernel_sources");

/// Every pipeline compiled into magenta_rt3.metallib.
pub const P = enum {
    mrt3_gemv_bf16,
    mrt3_rmsnorm_bf16,
    mrt3_post_norm_add_bf16,
    mrt3_layernorm_f32,
    mrt3_embed_reduce,
    mrt3_embed_one,
    mrt3_branch_mean_bf16,
    mrt3_copy_u32,
    mrt3_rope_kv_write,
    mrt3_local_attn_bf16,
    mrt3_sample_rvq,
    mrt3_conv2d_causal_f32,
    mrt3_conv2d_transpose_f32,
    mrt3_shift_hist_f32,
    mrt3_shortcut_down_f32,
    mrt3_shortcut_up_f32,
    mrt3_stereo_concat_f32,
    mrt3_stereo_split_f32,
    mrt3_rvq_decode_f32,
    mrt3_rvq_encode_f32,
};

const n_pipes = @typeInfo(P).@"enum".field_names.len;
const slot_shift = 40;

pub const Ref = struct { buf: mtl.Buffer, off: usize };

pub const Gpu = struct {
    gpa: std.mem.Allocator,
    device: mtl.Device,
    queue: mtl.Queue,
    lib: mtl.Library,
    pipes: [n_pipes]mtl.Pipeline,
    bufs: std.ArrayList(mtl.Buffer),
    owned: std.ArrayList(bool),
    pool: ?mtl.objc.Pool = null,
    cb: ?mtl.CommandBuffer = null,
    enc: ?mtl.ComputeEncoder = null,
    peak: u64 = 0,

    fn stripInclude(src: []const u8) []const u8 {
        const needle = "#include \"mrt3_common.h\"\n";
        if (std.mem.indexOf(u8, src, needle)) |at| return src[at + needle.len ..];
        return src;
    }

    pub fn open(gpa: std.mem.Allocator) !*Gpu {
        const g = try gpa.create(Gpu);
        errdefer gpa.destroy(g);
        g.* = .{
            .gpa = gpa,
            .device = try mtl.Device.init(),
            .queue = undefined,
            .lib = undefined,
            .pipes = undefined,
            .bufs = .empty,
            .owned = .empty,
        };
        errdefer g.device.deinit();
        g.queue = try g.device.queue();
        errdefer g.queue.deinit();
        const m = sources;
        const combined = try std.mem.concat(gpa, u8, &.{ m.common, "\n", stripInclude(m.dense), "\n", stripInclude(m.attn), "\n", stripInclude(m.codec) });
        defer gpa.free(combined);
        var opts = mtl.CompileOptions.mlx();
        opts.math_functions = .precise;
        g.lib = try mtl.Library.fromSource(g.device, combined, opts);
        errdefer g.lib.deinit();
        var made: usize = 0;
        errdefer for (g.pipes[0..made]) |pipe| pipe.deinit();
        inline for (@typeInfo(P).@"enum".field_names, 0..) |name, i| {
            g.pipes[i] = try mtl.Pipeline.init(g.device, g.lib, name, false);
            made += 1;
        }
        errdefer g.bufs.deinit(gpa);
        errdefer g.owned.deinit(gpa);
        try g.bufs.append(gpa, undefined);
        try g.owned.append(gpa, false);
        return g;
    }

    pub fn close(g: *Gpu) void {
        g.flush() catch {};
        for (g.bufs.items[1..], g.owned.items[1..]) |b, own| if (own) b.deinit();
        g.bufs.deinit(g.gpa);
        g.owned.deinit(g.gpa);
        for (&g.pipes) |*p| p.deinit();
        g.lib.deinit();
        g.queue.deinit();
        g.device.deinit();
        g.gpa.destroy(g);
    }

    /// Allocate a zeroed shared Metal buffer of at least `bytes`, returning its slot address.
    pub fn alloc(g: *Gpu, bytes: usize) !u64 {
        if (bytes > std.math.maxInt(usize) - 255) return error.OutOfMemory;
        const len = std.mem.alignForward(usize, @max(bytes, 256), 256);
        const cap = g.device.maxWorkingSet();
        if (len > cap -| g.device.allocated()) return error.OutOfMemory;
        const b = try g.device.buffer(len, mtl.ResourceOptions.shared);
        @memset(b.contents()[0..len], 0);
        g.peak = @max(g.peak, g.device.allocated());
        try g.bufs.ensureUnusedCapacity(g.gpa, 1);
        try g.owned.ensureUnusedCapacity(g.gpa, 1);
        g.bufs.appendAssumeCapacity(b);
        g.owned.appendAssumeCapacity(true);
        return @as(u64, g.bufs.items.len - 1) << slot_shift;
    }

    pub fn ref(g: *const Gpu, addr: u64) Ref {
        return .{
            .buf = g.bufs.items[@intCast(addr >> slot_shift)],
            .off = @intCast(addr & ((@as(u64, 1) << slot_shift) - 1)),
        };
    }

    pub fn host(g: *const Gpu, addr: u64, len: usize) []u8 {
        const r = g.ref(addr);
        return r.buf.contents()[r.off..][0..len];
    }

    pub fn hostTyped(g: *const Gpu, comptime T: type, addr: u64, count: usize) []T {
        return std.mem.bytesAsSlice(T, @as([]align(@alignOf(T)) u8, @alignCast(g.host(addr, count * @sizeOf(T)))));
    }

    pub fn encoder(g: *Gpu) mtl.ComputeEncoder {
        if (g.enc) |e| return e;
        if (g.pool == null) g.pool = mtl.objc.Pool.push();
        const cb = g.queue.commandBuffer();
        g.cb = cb;
        const e = cb.compute(.serial);
        g.enc = e;
        return e;
    }

    /// Dispatch whole threadgroups: buffers bound at 0.., then `args` at the next index.
    pub fn go(g: *Gpu, p: P, groups: [3]usize, threads: usize, bufs: []const u64, args: anytype) void {
        const e = g.encoder();
        e.setPipeline(g.pipes[@intFromEnum(p)]);
        for (bufs, 0..) |a, i| {
            const r = g.ref(a);
            e.setBuffer(r.buf, r.off, i);
        }
        if (@TypeOf(args) != void) e.setBytes(std.mem.asBytes(&args), bufs.len);
        e.dispatchGroups(mtl.Size.of(groups[0], groups[1], groups[2]), mtl.Size.of(threads, 1, 1));
    }

    /// Dispatch a 3D thread grid with partial edge groups via dispatchThreads.
    pub fn goThreads(g: *Gpu, p: P, grid: [3]usize, tg: [3]usize, bufs: []const u64, args: anytype) void {
        const e = g.encoder();
        e.setPipeline(g.pipes[@intFromEnum(p)]);
        for (bufs, 0..) |a, i| {
            const r = g.ref(a);
            e.setBuffer(r.buf, r.off, i);
        }
        if (@TypeOf(args) != void) e.setBytes(std.mem.asBytes(&args), bufs.len);
        e.dispatchThreads(mtl.Size.of(grid[0], grid[1], grid[2]), mtl.Size.of(tg[0], tg[1], tg[2]));
    }

    /// Commit encoded dispatches and wait for completion.
    pub fn flush(g: *Gpu) !void {
        const e = g.enc orelse return;
        e.end();
        const cb = g.cb.?.retain();
        cb.commit();
        g.enc = null;
        g.cb = null;
        defer {
            cb.release();
            if (g.pool) |p| p.pop();
            g.pool = null;
        }
        cb.wait();
        if (cb.failure()) |msg| {
            std.log.err("magenta_rt3 metal: command buffer failed: {s}", .{msg});
            return error.CommandBufferFailed;
        }
        g.peak = @max(g.peak, g.device.allocated());
    }

    pub fn put(g: *Gpu, dst: u64, bytes: []const u8) !void {
        try g.flush();
        @memcpy(g.host(dst, bytes.len), bytes);
    }

    pub fn get(g: *Gpu, src: u64, out: []u8) !void {
        try g.flush();
        @memcpy(out, g.host(src, out.len));
    }
};
