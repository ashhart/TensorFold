//! Metal GPU device, runtime NAX library compilation, and slot-addressed buffer pool for ACE-Music-V1-Flash.
const std = @import("std");
const mtl = @import("metal");
const kernel_sources = @import("kernel_sources");
const ace_sources = @import("ace_music_sources");

pub const P = enum {
    am_bf16_mv,
    am_bf16_head_subset,
    am_bf16_gemm,
    am_f32_gemm,
    am_embed,
    am_rmsnorm,
    am_loop_boundary,
    am_conv1d_silu,
    am_gdn_prep,
    am_gdn_step,
    am_gated_norm,
    am_qk_rope_gate,
    am_attention,
    am_swiglu,
    am_add_bf16,
    am_reverse_rows,
    am_dit_refiner,
    am_dit_time_sin,
    am_silu_bf16,
    am_dit_pack,
    am_dit_cat4_static,
    am_copy_tap,
    am_dspark_markov,
    am_snake1d,
    am_snake2d,
    am_bottleneck_to_2d,
    am_split_stereo,
    am_im2col_2d,
    am_im2col_phase,
    am_scatter_phase,
    am_output_conv7x7,
};

const n_pipes = @typeInfo(P).@"enum".field_names.len;
const slot_shift: u6 = 40;
const off_mask: u64 = (@as(u64, 1) << slot_shift) - 1;

pub const Ref = struct { buf: mtl.Buffer, off: usize };

pub const Gpu = struct {
    gpa: std.mem.Allocator,
    device: mtl.Device,
    queue: mtl.Queue,
    lib: mtl.Library,
    pipes: [n_pipes]mtl.Pipeline,
    bufs: std.ArrayList(?mtl.Buffer),
    owners: std.ArrayList(?*const anyopaque),
    owner: ?*const anyopaque = null,
    dummy: u64 = 0,
    held: usize = 0,
    peak: usize = 0,
    pool: ?mtl.objc.Pool = null,
    cb: ?mtl.CommandBuffer = null,
    enc: ?mtl.ComputeEncoder = null,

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
            .owners = .empty,
        };
        errdefer g.device.deinit();
        g.queue = try g.device.queue();
        errdefer g.queue.deinit();

        const prefix = if (g.device.tensorUnits()) "" else "#define TF_SIMD_FRAGS\n";
        const src = try std.mem.concat(gpa, u8, &.{
            prefix,
            kernel_sources.nax,
            "\n",
            ace_sources.common,
            "\n",
            ace_sources.linear,
            "\n",
            ace_sources.qwen,
            "\n",
            ace_sources.dit_dec,
            "\n",
        });
        defer gpa.free(src);

        const base = mtl.CompileOptions.mlx();
        g.lib = try mtl.Library.fromSource(g.device, src, .{
            .math_mode = .safe,
            .math_functions = .precise,
            .language = base.language,
        });
        errdefer g.lib.deinit();

        var made: usize = 0;
        errdefer for (g.pipes[0..made]) |pipe| pipe.deinit();
        inline for (@typeInfo(P).@"enum".field_names, 0..) |name, i| {
            g.pipes[i] = try mtl.Pipeline.init(g.device, g.lib, name, false);
            made += 1;
        }
        errdefer g.bufs.deinit(gpa);
        errdefer g.owners.deinit(gpa);
        try g.bufs.append(gpa, null);
        try g.owners.append(gpa, null);
        g.dummy = try g.alloc(256);
        return g;
    }

    pub fn close(g: *Gpu) void {
        g.flush() catch {};
        for (g.bufs.items[1..]) |b| if (b) |buf| buf.deinit();
        g.bufs.deinit(g.gpa);
        g.owners.deinit(g.gpa);
        for (&g.pipes) |*p| p.deinit();
        g.lib.deinit();
        g.queue.deinit();
        g.device.deinit();
        g.gpa.destroy(g);
    }

    /// Sets the active owner tag for subsequent allocations and returns the prior tag.
    pub fn own(g: *Gpu, who: ?*const anyopaque) ?*const anyopaque {
        const before = g.owner;
        g.owner = who;
        return before;
    }

    /// Frees every buffer allocated under `who`.
    pub fn release(g: *Gpu, who: *const anyopaque) void {
        g.flush() catch {};
        for (g.bufs.items[1..], g.owners.items[1..]) |*b, o| if (b.* != null and o == who) {
            g.held -= b.*.?.length();
            b.*.?.deinit();
            b.* = null;
        };
        while (g.bufs.items.len > 1 and g.bufs.items[g.bufs.items.len - 1] == null) {
            _ = g.bufs.pop();
            _ = g.owners.pop();
        }
    }

    pub fn rounded(bytes: usize) usize {
        return std.mem.alignForward(usize, @max(bytes, 256), 256);
    }

    /// Allocates a zeroed shared buffer of at least `bytes` and returns its slot address.
    pub fn alloc(g: *Gpu, bytes: usize) !u64 {
        if (bytes > std.math.maxInt(usize) - 255) return error.OutOfMemory;
        const len = rounded(bytes);
        if (len > g.device.maxWorkingSet() -| g.device.allocated()) return error.OutOfMemory;
        const b = try g.device.buffer(len, mtl.ResourceOptions.shared);
        errdefer b.deinit();
        @memset(b.contents()[0..len], 0);
        try g.owners.ensureUnusedCapacity(g.gpa, 1);
        try g.bufs.append(g.gpa, b);
        g.owners.appendAssumeCapacity(g.owner);
        g.held += len;
        g.peak = @max(g.peak, g.held);
        return @as(u64, g.bufs.items.len - 1) << slot_shift;
    }

    pub fn upload(g: *Gpu, bytes: []const u8) !u64 {
        const at = try g.alloc(bytes.len);
        @memcpy(g.host(at, bytes.len), bytes);
        return at;
    }

    pub fn ref(g: *const Gpu, addr: u64) Ref {
        return .{
            .buf = g.bufs.items[@intCast(addr >> slot_shift)].?,
            .off = @intCast(addr & off_mask),
        };
    }

    pub fn host(g: *const Gpu, addr: u64, len: usize) []u8 {
        const r = g.ref(addr);
        std.debug.assert(r.off + len <= r.buf.length());
        return r.buf.contents()[r.off..][0..len];
    }

    pub fn hostTyped(g: *const Gpu, comptime T: type, addr: u64, count: usize) []T {
        const raw = g.host(addr, count * @sizeOf(T));
        return @as([*]T, @ptrCast(@alignCast(raw.ptr)))[0..count];
    }

    fn commands(g: *Gpu) mtl.CommandBuffer {
        if (g.cb) |cb| return cb;
        if (g.pool == null) g.pool = mtl.objc.Pool.push();
        const cb = g.queue.commandBuffer();
        g.cb = cb;
        return cb;
    }

    fn encoder(g: *Gpu) mtl.ComputeEncoder {
        if (g.enc) |e| return e;
        const e = g.commands().compute(.serial);
        g.enc = e;
        return e;
    }

    pub fn copy(g: *Gpu, dst: u64, src: u64, n: usize) void {
        if (n == 0) return;
        if (g.enc) |e| {
            e.end();
            g.enc = null;
        }
        const from = g.ref(src);
        const to = g.ref(dst);
        const b = g.commands().blit();
        b.copy(from.buf, from.off, to.buf, to.off, n);
        b.end();
    }

    pub fn fillZero(g: *Gpu, dst: u64, n: usize) void {
        if (n == 0) return;
        if (g.enc) |e| {
            e.end();
            g.enc = null;
        }
        const to = g.ref(dst);
        const b = g.commands().blit();
        b.fill(to.buf, to.off, n, 0);
        b.end();
    }

    /// Dispatches whole threadgroups for kernels using threadgroup_position_in_grid.
    pub fn go(g: *Gpu, p: P, groups: [3]usize, threads: usize, bufs: []const u64, args: anytype) void {
        if (groups[0] == 0 or groups[1] == 0 or groups[2] == 0) return;
        const e = g.encoder();
        e.setPipeline(g.pipes[@backingInt(p)]);
        for (bufs, 0..) |a, i| {
            const r = g.ref(a);
            e.setBuffer(r.buf, r.off, i);
        }
        e.setBytes(std.mem.asBytes(&args), bufs.len);
        e.dispatchGroups(mtl.Size.of(groups[0], groups[1], groups[2]), mtl.Size.of(threads, 1, 1));
    }

    /// Dispatches a thread grid for kernels using thread_position_in_grid.
    pub fn goThreads(g: *Gpu, p: P, grid: [3]usize, threads: [3]usize, bufs: []const u64, args: anytype) void {
        if (grid[0] == 0 or grid[1] == 0 or grid[2] == 0) return;
        const e = g.encoder();
        e.setPipeline(g.pipes[@backingInt(p)]);
        for (bufs, 0..) |a, i| {
            const r = g.ref(a);
            e.setBuffer(r.buf, r.off, i);
        }
        e.setBytes(std.mem.asBytes(&args), bufs.len);
        e.dispatchThreads(mtl.Size.of(grid[0], grid[1], grid[2]), mtl.Size.of(threads[0], threads[1], threads[2]));
    }

    pub fn flush(g: *Gpu) !void {
        const cb = g.cb orelse return;
        if (g.enc) |e| e.end();
        g.enc = null;
        g.cb = null;
        defer {
            if (g.pool) |p| p.pop();
            g.pool = null;
        }
        cb.commit();
        cb.wait();
        if (cb.failure()) |msg| {
            std.log.err("ace_music metal: command buffer failed: {s}", .{msg});
            return error.CommandBufferFailed;
        }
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

/// Converts f32 to IEEE round-to-nearest-even bfloat16 bits.
pub fn f32ToBf16(v: f32) u16 {
    const bits: u32 = @bitCast(v);
    if ((bits & 0x7FFF_FFFF) > 0x7F80_0000) return @truncate((bits >> 16) | 0x0040);
    const lsb: u32 = (bits >> 16) & 1;
    const rounded = bits +% (0x7FFF + lsb);
    return @truncate(rounded >> 16);
}

pub fn bf16ToF32(b: u16) f32 {
    return @bitCast(@as(u32, b) << 16);
}

pub fn ceilDiv(a: usize, b: usize) usize {
    return (a + b - 1) / b;
}
