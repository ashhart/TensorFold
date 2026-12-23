//! Opt-in Metal 4 NAX H128-INT8 hyper-connection prefill with lazy WQ/UQ weight caching (TF_QWEN4_HC_INT8).
const std = @import("std");

pub const nax_i8_source: []const u8 = @embedFile("../../../kernels/metal/qwen4/hc32_nax_i8.metal");
/// Minimum rows for H128-INT8 HC prefill (4 streams, hidden=2048, low=256).
pub const min_rows: usize = 64;
const wq_ws_bytes: usize = 6144 + 272 * 8192;
const uq_us_bytes: usize = 2097152 + 8192 * 4;

pub const Args = extern struct {
    rows: u32,
    streams: u32,
    hidden: u32,
    low: u32,
    inject: u32,
    per: u32,
    round_mid: u32,
    eps: f32,
};

pub fn Kernels(comptime M: type) type {
    const supported = @hasDecl(M, "Device") and @hasDecl(M, "Buffer") and @hasDecl(M, "Library") and
        @hasDecl(M, "Pipeline") and @hasDecl(M, "ResourceOptions") and @hasDecl(M.Device, "buffer") and
        @hasDecl(M.Device, "tensorUnits") and @hasDecl(M.Buffer, "gpuAddress") and @hasDecl(M.Buffer, "deinit") and
        @hasDecl(M.Library, "fromSourceNoLog") and @hasDecl(M.Pipeline, "initOptional");
    const WEntry = struct { w: u64, d: u64, i: u64, has_inj: bool, buf: M.Buffer };
    const UEntry = struct { u: u64, buf: M.Buffer };
    const SavedH = struct { buf: M.Buffer, off: usize, rows: usize };
    return struct {
        const Self = @This();
        const max_cache = 96;
        const names = [_][:0]const u8{
            "q4n_hpre_rinv_i8",
            "q4n_wscale_i8",
            "q4n_hdown_i8",
            "q4n_hdown_i8_inj",
            "q4n_upscale_i8",
            "q4n_act_q8",
            "q4n_hmix_i8",
        };
        const min_threads = [_]usize{ 256, 256, 256, 128, 128, 128, 128 };
        a: std.mem.Allocator,
        device: M.Device,
        pipes: [names.len]M.Pipeline = undefined,
        count: usize = 0,
        hc_cache: bool = true,
        w_cache: [max_cache]WEntry = undefined,
        w_len: usize = 0,
        u_cache: [max_cache]UEntry = undefined,
        u_len: usize = 0,
        w_tmp: ?M.Buffer = null,
        u_tmp: ?M.Buffer = null,
        scratch_rows: usize = 0,
        rinv_buf: ?M.Buffer = null,
        xs_buf: ?M.Buffer = null,
        hq_buf: ?M.Buffer = null,
        aq_buf: ?M.Buffer = null,
        as_buf: ?M.Buffer = null,
        old: std.ArrayList(M.Buffer) = .empty,
        pre_h: ?SavedH = null,

        pub fn load(a: std.mem.Allocator, device: M.Device, metal4: bool, hc_cache: bool) ?Self {
            if (comptime !supported) return null;
            if (!metal4 or !device.tensorUnits()) return null;
            if (comptime @hasDecl(M, "objc") and @hasDecl(M.objc, "Pool")) {
                const pool = M.objc.Pool.push();
                defer pool.pop();
                return loadInner(a, device, hc_cache) catch null;
            }
            return loadInner(a, device, hc_cache) catch null;
        }

        fn loadInner(a: std.mem.Allocator, device: M.Device, hc_cache: bool) !Self {
            if (comptime !supported) return error.Unsupported;
            const lib = try M.Library.fromSourceNoLog(device, nax_i8_source, M.CompileOptions.mlx());
            defer lib.deinit();
            var out: Self = .{ .a = a, .device = device, .hc_cache = hc_cache };
            errdefer out.deinit();
            for (names, min_threads, 0..) |name, need, i| {
                const pipe = try M.Pipeline.initOptional(device, lib, name, false);
                out.pipes[i] = pipe;
                out.count += 1;
                if (pipe.simdWidth() != 32 or pipe.maxThreads() < need) return error.PipelineLimit;
            }
            return out;
        }

        pub fn deinit(k: *Self) void {
            if (comptime supported) {
                for (k.w_cache[0..k.w_len]) |e| e.buf.deinit();
                for (k.u_cache[0..k.u_len]) |e| e.buf.deinit();
                if (k.w_tmp) |b| b.deinit();
                if (k.u_tmp) |b| b.deinit();
                if (k.rinv_buf) |b| b.deinit();
                if (k.xs_buf) |b| b.deinit();
                if (k.hq_buf) |b| b.deinit();
                if (k.aq_buf) |b| b.deinit();
                if (k.as_buf) |b| b.deinit();
                for (k.old.items) |b| b.deinit();
            }
            k.old.deinit(k.a);
            for (k.pipes[0..k.count]) |p| p.deinit();
            k.* = undefined;
        }

        pub fn canHandle(rows: usize, hidden: usize, streams: usize, low: usize) bool {
            return rows >= min_rows and hidden == 2048 and streams == 4 and low == 256;
        }

        fn ensureScratch(k: *Self, rows: usize) bool {
            if (comptime !supported) return false;
            if (rows <= k.scratch_rows and k.rinv_buf != null) return true;
            const rb = k.device.buffer(rows * 16, M.ResourceOptions.private) catch return false;
            const xb = k.device.buffer(rows * 4, M.ResourceOptions.private) catch {
                rb.deinit();
                return false;
            };
            const hb = k.device.buffer(rows * 8192, M.ResourceOptions.private) catch {
                xb.deinit();
                rb.deinit();
                return false;
            };
            const ab = k.device.buffer(rows * 256, M.ResourceOptions.private) catch {
                hb.deinit();
                xb.deinit();
                rb.deinit();
                return false;
            };
            const sb = k.device.buffer(rows * 4, M.ResourceOptions.private) catch {
                ab.deinit();
                hb.deinit();
                xb.deinit();
                rb.deinit();
                return false;
            };
            k.old.ensureUnusedCapacity(k.a, 5) catch {
                sb.deinit();
                ab.deinit();
                hb.deinit();
                xb.deinit();
                rb.deinit();
                return false;
            };
            if (k.rinv_buf) |b| k.old.appendAssumeCapacity(b);
            if (k.xs_buf) |b| k.old.appendAssumeCapacity(b);
            if (k.hq_buf) |b| k.old.appendAssumeCapacity(b);
            if (k.aq_buf) |b| k.old.appendAssumeCapacity(b);
            if (k.as_buf) |b| k.old.appendAssumeCapacity(b);
            k.rinv_buf = rb;
            k.xs_buf = xb;
            k.hq_buf = hb;
            k.aq_buf = ab;
            k.as_buf = sb;
            k.scratch_rows = rows;
            return true;
        }

        fn findW(k: *const Self, w: M.Buffer, d: M.Buffer, i: M.Buffer, has_inj: bool) ?M.Buffer {
            if (comptime !supported) return null;
            if (!k.hc_cache) return null;
            const wa = w.gpuAddress();
            const da = d.gpuAddress();
            const ia = i.gpuAddress();
            for (k.w_cache[0..k.w_len]) |e| {
                if (e.w == wa and e.d == da and e.i == ia and e.has_inj == has_inj) return e.buf;
            }
            return null;
        }

        fn findU(k: *const Self, u: M.Buffer) ?M.Buffer {
            if (comptime !supported) return null;
            if (!k.hc_cache) return null;
            const ua = u.gpuAddress();
            for (k.u_cache[0..k.u_len]) |e| if (e.u == ua) return e.buf;
            return null;
        }

        fn ensureW(k: *Self, e: M.ComputeEncoder, a: Args, nw: M.Buffer, dw: M.Buffer, iw: ?M.Buffer) ?M.Buffer {
            if (comptime !supported) return null;
            const ib = iw orelse dw;
            const has_inj = iw != null;
            if (k.findW(nw, dw, ib, has_inj)) |cached| return cached;
            var dst: ?M.Buffer = null;
            if (k.hc_cache and k.w_len < max_cache) {
                if (k.device.buffer(wq_ws_bytes, M.ResourceOptions.private)) |cb| {
                    k.w_cache[k.w_len] = .{ .w = nw.gpuAddress(), .d = dw.gpuAddress(), .i = ib.gpuAddress(), .has_inj = has_inj, .buf = cb };
                    k.w_len += 1;
                    dst = cb;
                } else |_| {}
            }
            if (dst == null) {
                if (k.w_tmp == null) k.w_tmp = k.device.buffer(wq_ws_bytes, M.ResourceOptions.private) catch return null;
                dst = k.w_tmp.?;
            }
            e.setPipeline(k.pipes[1]);
            e.setBuffer(nw, 0, 0);
            e.setBuffer(dw, 0, 1);
            e.setBuffer(ib, 0, 2);
            e.setBuffer(dst.?, 0, 3);
            e.setBytes(std.mem.asBytes(&a), 4);
            e.dispatchGroups(M.Size.of(272, 1, 1), M.Size.of(256, 1, 1));
            return dst.?;
        }

        fn ensureU(k: *Self, e: M.ComputeEncoder, a: Args, uw: M.Buffer) ?M.Buffer {
            if (comptime !supported) return null;
            if (k.findU(uw)) |cached| return cached;
            var dst: ?M.Buffer = null;
            if (k.hc_cache and k.u_len < max_cache) {
                if (k.device.buffer(uq_us_bytes, M.ResourceOptions.private)) |cb| {
                    k.u_cache[k.u_len] = .{ .u = uw.gpuAddress(), .buf = cb };
                    k.u_len += 1;
                    dst = cb;
                } else |_| {}
            }
            if (dst == null) {
                if (k.u_tmp == null) k.u_tmp = k.device.buffer(uq_us_bytes, M.ResourceOptions.private) catch return null;
                dst = k.u_tmp.?;
            }
            e.setPipeline(k.pipes[4]);
            e.setBuffer(uw, 0, 0);
            e.setBuffer(dst.?, 0, 1);
            e.setBytes(std.mem.asBytes(&a), 2);
            e.dispatchGroups(M.Size.of((a.streams * a.hidden + 3) / 4, 1, 1), M.Size.of(128, 1, 1));
            return dst.?;
        }

        /// Fused residual writeback + 1-barrier H128-INT8 pre-norm into internal HQ/RINV/XS scratch.
        pub fn encodeWritebackPre(
            k: *Self,
            e: M.ComputeEncoder,
            rows: usize,
            hidden: usize,
            streams: usize,
            round_mid: u32,
            eps: f32,
            h_buf: M.Buffer,
            h_off: usize,
            br_buf: M.Buffer,
            br_off: usize,
            inj_buf: M.Buffer,
            inj_off: usize,
        ) bool {
            if (comptime !supported) return false;
            if (!canHandle(rows, hidden, streams, 256) or (h_off & 7) != 0 or (br_off & 7) != 0 or (inj_off & 7) != 0) return false;
            if (!k.ensureScratch(rows)) return false;
            const args: Args = .{
                .rows = @intCast(rows),
                .streams = 4,
                .hidden = 2048,
                .low = 256,
                .inject = 4,
                .per = 1,
                .round_mid = round_mid,
                .eps = eps,
            };
            e.setPipeline(k.pipes[0]);
            e.setBuffer(h_buf, h_off, 0);
            e.setBuffer(k.rinv_buf.?, 0, 1);
            e.setBuffer(k.xs_buf.?, 0, 2);
            e.setBuffer(k.hq_buf.?, 0, 3);
            e.setBytes(std.mem.asBytes(&args), 4);
            e.setBuffer(br_buf, br_off, 5);
            e.setBuffer(inj_buf, inj_off, 6);
            e.dispatchGroups(M.Size.of(rows, 1, 1), M.Size.of(256, 1, 1));
            e.barrier();
            k.pre_h = .{ .buf = h_buf, .off = h_off, .rows = rows };
            return true;
        }

        /// Complete H128-INT8 HC boundary using either fresh pre-norm or saved pre-norm from encodeWritebackPre.
        pub fn encodeBoundary(
            k: *Self,
            e: M.ComputeEncoder,
            rows: usize,
            hidden: usize,
            streams: usize,
            low_dim: usize,
            eps: f32,
            h_opt: ?struct { buf: M.Buffer, off: usize },
            nw: M.Buffer,
            dw: M.Buffer,
            uw: M.Buffer,
            iw: ?M.Buffer,
            down_f16: bool,
            up_f16: bool,
            low_buf: M.Buffer,
            low_off: usize,
            mixed_buf: M.Buffer,
            mixed_off: usize,
            inj_out: ?struct { buf: M.Buffer, off: usize },
        ) bool {
            if (comptime !supported) return false;
            if (!canHandle(rows, hidden, streams, low_dim)) return false;
            if ((low_off & 7) != 0 or (mixed_off & 7) != 0) return false;
            const saved = k.pre_h;
            k.pre_h = null;
            const use_saved = h_opt == null;
            const h_buf, const h_off = if (h_opt) |h| .{ h.buf, h.off } else if (saved) |s| blk: {
                if (s.rows != rows) return false;
                break :blk .{ s.buf, s.off };
            } else return false;
            if ((h_off & 7) != 0) return false;
            if (!k.ensureScratch(rows)) return false;
            const args: Args = .{
                .rows = @intCast(rows),
                .streams = 4,
                .hidden = 2048,
                .low = 256,
                .inject = if (inj_out != null and iw != null) 4 else 0,
                .per = 0,
                .round_mid = 0,
                .eps = eps,
            };
            var w_args = args;
            w_args.round_mid = if (down_f16) 2 else 0;
            const wq_ws = k.ensureW(e, w_args, nw, dw, if (inj_out != null) iw else null) orelse return false;
            if (!use_saved) {
                e.setPipeline(k.pipes[0]);
                e.setBuffer(h_buf, h_off, 0);
                e.setBuffer(k.rinv_buf.?, 0, 1);
                e.setBuffer(k.xs_buf.?, 0, 2);
                e.setBuffer(k.hq_buf.?, 0, 3);
                e.setBytes(std.mem.asBytes(&args), 4);
                e.setBuffer(h_buf, h_off, 5);
                e.setBuffer(h_buf, h_off, 6);
                e.dispatchGroups(M.Size.of(rows, 1, 1), M.Size.of(256, 1, 1));
            }
            e.barrier();
            e.setPipeline(k.pipes[2]);
            e.setBuffer(k.hq_buf.?, 0, 0);
            e.setBuffer(k.xs_buf.?, 0, 1);
            e.setBuffer(low_buf, low_off, 2);
            e.setBytes(std.mem.asBytes(&args), 3);
            e.setBuffer(wq_ws, 0, 4);
            e.dispatchGroups(M.Size.of((rows + 63) / 64, 1, 1), M.Size.of(256, 1, 1));
            if (inj_out) |io| if (iw != null) {
                e.setPipeline(k.pipes[3]);
                e.setBuffer(k.hq_buf.?, 0, 0);
                e.setBuffer(k.xs_buf.?, 0, 1);
                e.setBuffer(io.buf, io.off, 2);
                e.setBytes(std.mem.asBytes(&args), 3);
                e.setBuffer(wq_ws, 0, 4);
                e.dispatchGroups(M.Size.of((rows + 63) / 64, 1, 1), M.Size.of(128, 1, 1));
            };
            var u_args = args;
            u_args.round_mid = if (up_f16) 2 else 0;
            const uq_us = k.ensureU(e, u_args, uw) orelse return false;
            e.barrier();
            e.setPipeline(k.pipes[5]);
            e.setBuffer(low_buf, low_off, 0);
            e.setBuffer(k.aq_buf.?, 0, 1);
            e.setBuffer(k.as_buf.?, 0, 2);
            e.setBytes(std.mem.asBytes(&args), 3);
            e.dispatchGroups(M.Size.of((rows + 3) / 4, 1, 1), M.Size.of(128, 1, 1));
            e.barrier();
            e.setPipeline(k.pipes[6]);
            e.setBuffer(k.aq_buf.?, 0, 0);
            e.setBuffer(k.as_buf.?, 0, 1);
            e.setBuffer(h_buf, h_off, 2);
            e.setBuffer(mixed_buf, mixed_off, 3);
            e.setBytes(std.mem.asBytes(&args), 4);
            e.setBuffer(nw, 0, 5);
            e.setBuffer(k.rinv_buf.?, 0, 6);
            e.setBuffer(uq_us, 0, 7);
            e.dispatchGroups(M.Size.of((hidden + 63) / 64, (rows + 63) / 64, 1), M.Size.of(128, 1, 1));
            e.barrier();
            return true;
        }
    };
}

test "Qwen4 HC INT8 prefill: weight cache hits, hc_cache=false, and pipeline failure cleanup" {
    const Mock = struct {
        pub const State = struct {
            live_pipes: usize = 0,
            live_bufs: usize = 0,
            dispatches: usize = 0,
            fail_pipe_at: ?usize = null,
            pipe_calls: usize = 0,
        };
        pub const ResourceOptions = struct {
            pub const private: u32 = 0;
        };
        pub const CompileOptions = struct {
            pub fn mlx() @This() {
                return .{};
            }
        };
        pub const Size = struct {
            width: usize,
            height: usize,
            depth: usize,
            pub fn of(w: usize, h: usize, d: usize) @This() {
                return .{ .width = w, .height = h, .depth = d };
            }
        };
        pub const Device = struct {
            st: *State,
            pub fn tensorUnits(_: @This()) bool {
                return true;
            }
            pub fn buffer(d: @This(), _: usize, _: u32) !Buffer {
                d.st.live_bufs += 1;
                return .{ .st = d.st, .addr = 0x1000 + d.st.live_bufs * 64 };
            }
        };
        pub const Buffer = struct {
            st: *State,
            addr: u64,
            pub fn gpuAddress(b: @This()) u64 {
                return b.addr;
            }
            pub fn deinit(b: @This()) void {
                b.st.live_bufs -= 1;
            }
        };
        pub const Library = struct {
            pub fn fromSourceNoLog(_: Device, _: []const u8, _: CompileOptions) !@This() {
                return .{};
            }
            pub fn deinit(_: @This()) void {}
        };
        pub const Pipeline = struct {
            st: *State,
            pub fn initOptional(d: Device, _: Library, _: []const u8, _: bool) !@This() {
                const idx = d.st.pipe_calls;
                d.st.pipe_calls += 1;
                if (d.st.fail_pipe_at) |at| if (idx == at) return error.NoPipe;
                d.st.live_pipes += 1;
                return .{ .st = d.st };
            }
            pub fn simdWidth(_: @This()) usize {
                return 32;
            }
            pub fn maxThreads(_: @This()) usize {
                return 256;
            }
            pub fn deinit(p: @This()) void {
                p.st.live_pipes -= 1;
            }
        };
        pub const ComputeEncoder = struct {
            st: *State,
            pub fn setPipeline(_: @This(), _: Pipeline) void {}
            pub fn setBuffer(_: @This(), _: Buffer, _: usize, _: usize) void {}
            pub fn setBytes(_: @This(), _: []const u8, _: usize) void {}
            pub fn dispatchGroups(e: @This(), _: Size, _: Size) void {
                e.st.dispatches += 1;
            }
            pub fn barrier(_: @This()) void {}
        };
    };
    const K = Kernels(Mock);
    {
        var st: Mock.State = .{ .fail_pipe_at = 3 };
        try std.testing.expect(K.load(std.testing.allocator, .{ .st = &st }, true, true) == null);
        try std.testing.expectEqual(@as(usize, 0), st.live_pipes);
    }
    {
        var st: Mock.State = .{};
        try std.testing.expect(K.load(std.testing.allocator, .{ .st = &st }, false, true) == null);
        try std.testing.expectEqual(@as(usize, 0), st.live_pipes);
    }
    {
        var st: Mock.State = .{};
        var k = K.load(std.testing.allocator, .{ .st = &st }, true, true).?;
        const enc: Mock.ComputeEncoder = .{ .st = &st };
        const b = Mock.Buffer{ .st = &st, .addr = 0x5000 };
        const nw = Mock.Buffer{ .st = &st, .addr = 0x6000 };
        const dw = Mock.Buffer{ .st = &st, .addr = 0x7000 };
        const uw = Mock.Buffer{ .st = &st, .addr = 0x8000 };
        const iw = Mock.Buffer{ .st = &st, .addr = 0x9000 };
        try std.testing.expect(!k.encodeBoundary(enc, 32, 2048, 4, 256, 1e-6, .{ .buf = b, .off = 0 }, nw, dw, uw, iw, false, false, b, 0, b, 0, .{ .buf = b, .off = 0 }));
        try std.testing.expect(k.encodeBoundary(enc, 64, 2048, 4, 256, 1e-6, .{ .buf = b, .off = 0 }, nw, dw, uw, iw, false, false, b, 0, b, 0, .{ .buf = b, .off = 0 }));
        const first_dispatches = st.dispatches;
        try std.testing.expectEqual(@as(usize, 7), first_dispatches);
        try std.testing.expectEqual(@as(usize, 1), k.w_len);
        try std.testing.expectEqual(@as(usize, 1), k.u_len);
        // Second pass hits both caches: skips q4n_wscale_i8 and q4n_upscale_i8 (5 dispatches instead of 7).
        try std.testing.expect(k.encodeBoundary(enc, 64, 2048, 4, 256, 1e-6, .{ .buf = b, .off = 0 }, nw, dw, uw, iw, false, false, b, 0, b, 0, .{ .buf = b, .off = 0 }));
        try std.testing.expectEqual(@as(usize, 5), st.dispatches - first_dispatches);
        k.deinit();
        try std.testing.expectEqual(@as(usize, 0), st.live_pipes);
        try std.testing.expectEqual(@as(usize, 0), st.live_bufs);
    }
    {
        var st: Mock.State = .{};
        var k = K.load(std.testing.allocator, .{ .st = &st }, true, false).?;
        const enc: Mock.ComputeEncoder = .{ .st = &st };
        const b = Mock.Buffer{ .st = &st, .addr = 0x5000 };
        const nw = Mock.Buffer{ .st = &st, .addr = 0x6000 };
        const dw = Mock.Buffer{ .st = &st, .addr = 0x7000 };
        const uw = Mock.Buffer{ .st = &st, .addr = 0x8000 };
        try std.testing.expect(k.encodeBoundary(enc, 64, 2048, 4, 256, 1e-6, .{ .buf = b, .off = 0 }, nw, dw, uw, null, true, true, b, 0, b, 0, null));
        try std.testing.expectEqual(@as(usize, 0), k.w_len);
        try std.testing.expectEqual(@as(usize, 0), k.u_len);
        k.deinit();
        try std.testing.expectEqual(@as(usize, 0), st.live_bufs);
    }
}
