//! 100% bit-exact lossless LBF11 cache for Qwen4 Metal 4 BF16 decode and verify projections (memcmp == 0).
const std = @import("std");
const wo = @import("core").weight_only;

pub const pack_source: []const u8 = @embedFile("../../../kernels/metal/core/lbf11_common.h") ++
    @embedFile("../../../kernels/metal/core/lbf11_pack.metal");
pub const gemv_source: []const u8 = @embedFile("../../../kernels/metal/core/lbf11_common.h") ++
    @embedFile("../../../kernels/metal/core/lbf11_gemv.metal");

pub fn Cache(comptime M: type) type {
    const supported = @hasDecl(M, "lbf11") and @hasDecl(M, "Device") and @hasDecl(M, "Buffer") and
        @hasDecl(M, "ComputeEncoder") and @hasDecl(M.Device, "tensorUnits") and @hasDecl(M.Buffer, "gpuAddress");
    return struct {
        const Self = @This();
        const CacheKey = struct { addr: u64, n: u32, k: u32 };
        const Packed = if (supported) M.lbf11.PackedWeight else void;
        const Packer = if (supported) M.lbf11.Packer else void;
        const Gemv = if (supported) M.lbf11.GemvPipelines else void;

        device: M.Device,
        a: std.mem.Allocator,
        packer: Packer,
        gemv: Gemv,
        map: if (supported) std.AutoHashMapUnmanaged(CacheKey, Packed) else void = if (supported) .empty else {},

        pub fn load(a: std.mem.Allocator, device: M.Device) ?Self {
            if (comptime !supported) return null;
            if (!device.tensorUnits()) return null;
            if (!(@import("sys").environment.read(bool, "TF_LBF11", true) catch true)) return null;
            var packer = M.lbf11.Packer.load(device, pack_source) catch return null;
            errdefer packer.deinit();
            const gemv = M.lbf11.GemvPipelines.load(device, gemv_source) catch return null;
            return .{ .device = device, .a = a, .packer = packer, .gemv = gemv };
        }

        pub fn deinit(c: *Self) void {
            if (comptime !supported) return;
            var it = c.map.valueIterator();
            while (it.next()) |e| e.deinit();
            c.map.deinit(c.a);
            c.gemv.deinit();
            c.packer.deinit();
            c.* = undefined;
        }

        fn getOrPack(c: *Self, w_buf: M.Buffer, n: u32, k: u32) ?Packed {
            if (comptime !supported) return null;
            if (n < 128 or k < 256 or (k & 7) != 0) return null;
            const key: CacheKey = .{ .addr = w_buf.gpuAddress(), .n = n, .k = k };
            if (c.map.get(key)) |e| return e;
            c.map.ensureUnusedCapacity(c.a, 1) catch return null;
            const pw = c.packer.packBuffer(c.device, w_buf, 0, n, k) catch return null;
            c.map.putAssumeCapacity(key, pw);
            return pw;
        }

        pub fn tryEncodeAct(
            c: *Self,
            enc: M.ComputeEncoder,
            p: wo.Params,
            x_buf: M.Buffer,
            x_off: usize,
            w_buf: M.Buffer,
            y_buf: M.Buffer,
            y_off: usize,
            ldy: usize,
            col_off: usize,
            act_mode: u32,
            streams: u32,
            with_barrier: bool,
        ) bool {
            if (comptime !supported) return false;
            if (p.format != .bf16 or p.rows <= 0 or p.rows > 16) return false;
            const n: u32 = @intCast(p.n);
            const k: u32 = @intCast(p.k);
            const pw = c.getOrPack(w_buf, n, k) orelse return false;
            c.gemv.encode(
                enc,
                x_buf,
                x_off,
                pw,
                y_buf,
                y_off,
                @intCast(p.rows),
                k,
                @intCast(ldy),
                @intCast(col_off),
                act_mode,
                streams,
                false,
                false,
            );
            if (with_barrier) enc.barrier();
            return true;
        }

        pub fn tryGuSwiglu(
            c: *Self,
            enc: M.ComputeEncoder,
            p: wo.Params,
            x_buf: M.Buffer,
            x_off: usize,
            wg_buf: M.Buffer,
            wu_buf: M.Buffer,
            act_buf: M.Buffer,
            act_off: usize,
            with_barrier: bool,
        ) bool {
            if (comptime !supported) return false;
            if (p.format != .bf16 or p.rows <= 0 or p.rows > 16) return false;
            const n: u32 = @intCast(p.n);
            const k: u32 = @intCast(p.k);
            const pg = c.getOrPack(wg_buf, n, k) orelse return false;
            const pu = c.getOrPack(wu_buf, n, k) orelse return false;
            c.gemv.encodeGuSwiglu(enc, x_buf, x_off, pg, pu, act_buf, act_off, @intCast(p.rows), k, n);
            if (with_barrier) enc.barrier();
            return true;
        }
    };
}
