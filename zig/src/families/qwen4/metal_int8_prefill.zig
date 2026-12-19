//! Opt-in Metal 4 NAX INT8 EXL3 dense and MoE prefill launchers (TF_QWEN4_INT8_DENSE, TF_QWEN4_INT8_MOE).
const std = @import("std");

pub const source: []const u8 = @embedFile("../../../kernels/metal/qwen4/int8_exl3_prefill.metal");
/// Minimum rows for opt-in Metal 4 NAX INT8 EXL3 dense and MoE prefill paths.
pub const min_rows: usize = 32;

pub const DenseArgs = extern struct {
    k: u32,
    n: u32,
    rows: u32,
    halves: u32,
    su_signs: u32,
    sv_signs: u32,
    has_bias: u32,
    out_f32: u32,
    tile_k_stride: u64,
    tile_n_stride: u64,
};

pub const MoeI8Args = extern struct {
    rows: u32,
    hidden: u32,
    num_experts: u32,
    top_k: u32,
    moe_inter: u32,
    pad0: u32 = 0,
};

pub fn takesDense(rows: usize, k: usize, n: usize, halves: u16, is_mul1: bool) bool {
    const ok_h = halves == 8 or halves == 12 or halves == 16;
    const ok_k = k >= 1024 and k <= 4096 and k % 1024 == 0;
    return is_mul1 and ok_h and ok_k and rows >= min_rows and n >= 128 and n % 128 == 0;
}

pub fn takesMoe(rows: usize, hidden: usize, inter: usize, nax_cb: u8) bool {
    const ok_cb = nax_cb == 2 or nax_cb == 3;
    return ok_cb and rows >= min_rows and hidden >= 512 and hidden <= 4096 and hidden % 512 == 0 and
        inter >= 512 and inter <= 4096 and inter % 512 == 0;
}

pub fn Kernels(comptime M: type) type {
    const supported = @hasDecl(M, "Device") and @hasDecl(M, "Buffer") and @hasDecl(M, "Library") and
        @hasDecl(M, "Pipeline") and @hasDecl(M, "ResourceOptions") and @hasDecl(M.Device, "buffer") and
        @hasDecl(M.Device, "tensorUnits") and @hasDecl(M.Buffer, "deinit") and
        @hasDecl(M.Library, "fromSourceNoLog") and @hasDecl(M.Pipeline, "initOptional");
    return struct {
        const Self = @This();
        const names = [_][:0]const u8{
            "q4i_decode_w8",
            "q4i_rot_quant",
            "q4i_mm64",
            "q4im_rot_gu_i8",
            "q4im_gu_i8_mul1",
            "q4im_gu_i8_mul1_8bpw",
            "q4im_swiglu_i8",
            "q4im_down_i8_mul1",
            "q4im_down_i8_mul1_8bpw",
        };
        const min_threads = [_]usize{ 256, 256, 128, 128, 128, 128, 128, 128, 128 };
        a: std.mem.Allocator,
        device: M.Device,
        pipes: [names.len]M.Pipeline = undefined,
        count: usize = 0,
        dense_enabled: bool = false,
        moe_enabled: bool = false,
        w_buf: ?M.Buffer = null,
        w_bytes: usize = 0,
        xq_buf: ?M.Buffer = null,
        xq_bytes: usize = 0,
        xs_buf: ?M.Buffer = null,
        xs_bytes: usize = 0,
        old: std.ArrayList(M.Buffer) = .empty,

        pub fn load(a: std.mem.Allocator, device: M.Device, metal4: bool, dense_on: bool, moe_on: bool) ?Self {
            if (comptime !supported) return null;
            if (!metal4 or (!dense_on and !moe_on) or !device.tensorUnits()) return null;
            if (comptime @hasDecl(M, "objc") and @hasDecl(M.objc, "Pool")) {
                const pool = M.objc.Pool.push();
                defer pool.pop();
                return loadInner(a, device, dense_on, moe_on) catch null;
            }
            return loadInner(a, device, dense_on, moe_on) catch null;
        }

        fn loadInner(a: std.mem.Allocator, device: M.Device, dense_on: bool, moe_on: bool) !Self {
            if (comptime !supported) return error.Unsupported;
            const lib = try M.Library.fromSourceNoLog(device, source, M.CompileOptions.mlx());
            defer lib.deinit();
            var out: Self = .{ .a = a, .device = device, .dense_enabled = dense_on, .moe_enabled = moe_on };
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
                if (k.w_buf) |b| b.deinit();
                if (k.xq_buf) |b| b.deinit();
                if (k.xs_buf) |b| b.deinit();
                for (k.old.items) |b| b.deinit();
            }
            k.old.deinit(k.a);
            for (k.pipes[0..k.count]) |p| p.deinit();
            k.* = undefined;
        }

        fn grow(k: *Self, slot: *?M.Buffer, cap: *usize, need: usize) ?M.Buffer {
            if (comptime !supported) return null;
            if (need <= cap.* and slot.* != null) return slot.*.?;
            k.old.ensureUnusedCapacity(k.a, 1) catch return null;
            const nb = k.device.buffer(need, M.ResourceOptions.private) catch return null;
            if (slot.*) |prev| k.old.appendAssumeCapacity(prev);
            slot.* = nb;
            cap.* = need;
            return nb;
        }

        /// Opt-in dense EXL3 mul1 INT8 NAX prefill: decode W8 + H128 rot_quant + 4-sg mm64 with fused rot_out.
        pub fn encodeDense(
            k: *Self,
            e: M.ComputeEncoder,
            trellis: M.Buffer,
            su: M.Buffer,
            sv: M.Buffer,
            x_buf: M.Buffer,
            x_off: usize,
            y_buf: M.Buffer,
            y_off: usize,
            rows: usize,
            kk: usize,
            n: usize,
            halves: u16,
            is_mul1: bool,
        ) bool {
            if (comptime !supported) return false;
            if (!k.dense_enabled or !takesDense(rows, kk, n, halves, is_mul1)) return false;
            if ((x_off & 7) != 0 or (y_off & 7) != 0) return false;
            const w8 = k.grow(&k.w_buf, &k.w_bytes, n * kk) orelse return false;
            const xq = k.grow(&k.xq_buf, &k.xq_bytes, rows * kk) orelse return false;
            const xs = k.grow(&k.xs_buf, &k.xs_bytes, rows * 4) orelse return false;
            const tile_b: u64 = @as(u64, halves) * 16;
            const args: DenseArgs = .{
                .k = @intCast(kk),
                .n = @intCast(n),
                .rows = @intCast(rows),
                .halves = halves,
                .su_signs = 0,
                .sv_signs = 0,
                .has_bias = 0,
                .out_f32 = 0,
                .tile_k_stride = @as(u64, n / 16) * tile_b,
                .tile_n_stride = tile_b,
            };
            e.setPipeline(k.pipes[1]);
            e.setBuffer(x_buf, x_off, 0);
            e.setBuffer(su, 0, 1);
            e.setBuffer(xq, 0, 2);
            e.setBuffer(xs, 0, 3);
            e.setBytes(std.mem.asBytes(&args), 4);
            e.dispatchGroups(M.Size.of(rows, 1, 1), M.Size.of(256, 1, 1));
            e.setPipeline(k.pipes[0]);
            e.setBuffer(trellis, 0, 0);
            e.setBuffer(w8, 0, 1);
            e.setBytes(std.mem.asBytes(&args), 2);
            e.dispatchGroups(M.Size.of(n / 64, (kk / 64 + 3) / 4, 1), M.Size.of(256, 1, 1));
            e.barrier();
            const tm_n = (rows + 63) / 64;
            const grp = @min(@as(usize, 8), tm_n);
            const grid = ((tm_n + grp - 1) / grp) * grp * (n / 128);
            e.setPipeline(k.pipes[2]);
            e.setBuffer(xq, 0, 0);
            e.setBuffer(xs, 0, 1);
            e.setBuffer(w8, 0, 2);
            e.setBuffer(sv, 0, 3);
            e.setBuffer(sv, 0, 4);
            e.setBuffer(y_buf, y_off, 5);
            e.setBytes(std.mem.asBytes(&args), 6);
            e.dispatchGroups(M.Size.of(grid, 1, 1), M.Size.of(128, 1, 1));
            e.barrier();
            return true;
        }

        pub fn canMoe(k: *const Self, rows: usize, hidden: usize, inter: usize, nax_cb: u8) bool {
            return (comptime supported) and k.moe_enabled and takesMoe(rows, hidden, inter, nax_cb);
        }

        /// Sorted-bucket INT8 H128 rotation + quantize for MoE gate/up (scales sit in upper half of xrg/xru).
        pub fn encodeMoeRotGu(
            k: *const Self,
            e: M.ComputeEncoder,
            x_buf: M.Buffer,
            x_off: usize,
            gate_desc: M.Buffer,
            up_desc: M.Buffer,
            picks_buf: M.Buffer,
            picks_off: usize,
            scratch: M.Buffer,
            bpairs_off: usize,
            xrg_off: usize,
            xru_off: usize,
            rows: usize,
            hidden: usize,
            experts: usize,
            top_k: usize,
            inter: usize,
            with_barrier: bool,
        ) void {
            const pairs = rows * top_k;
            const q_bytes = std.mem.alignForward(usize, pairs * hidden, 16);
            const args: MoeI8Args = .{
                .rows = @intCast(rows),
                .hidden = @intCast(hidden),
                .num_experts = @intCast(experts),
                .top_k = @intCast(top_k),
                .moe_inter = @intCast(inter),
            };
            e.setPipeline(k.pipes[3]);
            e.setBuffer(x_buf, x_off, 0);
            e.setBuffer(gate_desc, 0, 1);
            e.setBuffer(up_desc, 0, 2);
            e.setBuffer(picks_buf, picks_off, 3);
            e.setBuffer(scratch, bpairs_off, 4);
            e.setBuffer(scratch, xrg_off, 5);
            e.setBuffer(scratch, xru_off, 6);
            e.setBuffer(scratch, xrg_off + q_bytes, 7);
            e.setBuffer(scratch, xru_off + q_bytes, 8);
            e.setBytes(std.mem.asBytes(&args), 9);
            e.dispatchGroups(M.Size.of(pairs, 1, 1), M.Size.of(128, 1, 1));
            if (with_barrier) e.barrier();
        }

        pub fn encodeMoeGu(
            k: *const Self,
            e: M.ComputeEncoder,
            nax_cb: u8,
            gate_desc: M.Buffer,
            up_desc: M.Buffer,
            scratch: M.Buffer,
            xrg_off: usize,
            xru_off: usize,
            buckets_off: usize,
            bcount_off: usize,
            sg_off: usize,
            su_off: usize,
            rows: usize,
            hidden: usize,
            experts: usize,
            top_k: usize,
            inter: usize,
            with_barrier: bool,
        ) void {
            const pairs = rows * top_k;
            const q_bytes = std.mem.alignForward(usize, pairs * hidden, 16);
            const bmax: usize = if (rows >= 1024) 64 else 32;
            const max_b = @min(pairs, experts + pairs / bmax);
            const args: MoeI8Args = .{
                .rows = @intCast(rows),
                .hidden = @intCast(hidden),
                .num_experts = @intCast(experts),
                .top_k = @intCast(top_k),
                .moe_inter = @intCast(inter),
            };
            e.setPipeline(k.pipes[if (nax_cb == 3) 5 else 4]);
            e.setBuffer(scratch, xrg_off, 0);
            e.setBuffer(scratch, xru_off, 1);
            e.setBuffer(scratch, xrg_off + q_bytes, 2);
            e.setBuffer(scratch, xru_off + q_bytes, 3);
            e.setBuffer(gate_desc, 0, 4);
            e.setBuffer(up_desc, 0, 5);
            e.setBuffer(scratch, buckets_off, 6);
            e.setBuffer(scratch, bcount_off, 7);
            e.setBuffer(scratch, sg_off, 8);
            e.setBuffer(scratch, su_off, 9);
            e.setBytes(std.mem.asBytes(&args), 10);
            e.dispatchGroups(M.Size.of((inter + 63) / 64, max_b, 2), M.Size.of(128, 1, 1));
            if (with_barrier) e.barrier();
        }

        pub fn encodeMoeSwiglu(
            k: *const Self,
            e: M.ComputeEncoder,
            gate_desc: M.Buffer,
            up_desc: M.Buffer,
            down_desc: M.Buffer,
            picks_buf: M.Buffer,
            picks_off: usize,
            scratch: M.Buffer,
            sg_off: usize,
            su_off: usize,
            bpairs_off: usize,
            act_off: usize,
            rows: usize,
            hidden: usize,
            experts: usize,
            top_k: usize,
            inter: usize,
            with_barrier: bool,
        ) void {
            const pairs = rows * top_k;
            const q_bytes = std.mem.alignForward(usize, pairs * inter, 16);
            const args: MoeI8Args = .{
                .rows = @intCast(rows),
                .hidden = @intCast(hidden),
                .num_experts = @intCast(experts),
                .top_k = @intCast(top_k),
                .moe_inter = @intCast(inter),
            };
            e.setPipeline(k.pipes[6]);
            e.setBuffer(scratch, sg_off, 0);
            e.setBuffer(scratch, su_off, 1);
            e.setBuffer(gate_desc, 0, 2);
            e.setBuffer(up_desc, 0, 3);
            e.setBuffer(down_desc, 0, 4);
            e.setBuffer(picks_buf, picks_off, 5);
            e.setBuffer(scratch, bpairs_off, 6);
            e.setBuffer(scratch, act_off, 7);
            e.setBuffer(scratch, act_off + q_bytes, 8);
            e.setBytes(std.mem.asBytes(&args), 9);
            e.dispatchGroups(M.Size.of(pairs, 1, 1), M.Size.of(128, 1, 1));
            if (with_barrier) e.barrier();
        }

        pub fn encodeMoeDown(
            k: *const Self,
            e: M.ComputeEncoder,
            nax_cb: u8,
            down_desc: M.Buffer,
            scratch: M.Buffer,
            act_off: usize,
            buckets_off: usize,
            bcount_off: usize,
            sd_off: usize,
            rows: usize,
            hidden: usize,
            experts: usize,
            top_k: usize,
            inter: usize,
            with_barrier: bool,
        ) void {
            const pairs = rows * top_k;
            const q_bytes = std.mem.alignForward(usize, pairs * inter, 16);
            const bmax: usize = if (rows >= 1024) 64 else 32;
            const max_b = @min(pairs, experts + pairs / bmax);
            const args: MoeI8Args = .{
                .rows = @intCast(rows),
                .hidden = @intCast(hidden),
                .num_experts = @intCast(experts),
                .top_k = @intCast(top_k),
                .moe_inter = @intCast(inter),
            };
            e.setPipeline(k.pipes[if (nax_cb == 3) 8 else 7]);
            e.setBuffer(scratch, act_off, 0);
            e.setBuffer(scratch, act_off + q_bytes, 1);
            e.setBuffer(down_desc, 0, 2);
            e.setBuffer(scratch, buckets_off, 3);
            e.setBuffer(scratch, bcount_off, 4);
            e.setBuffer(scratch, sd_off, 5);
            e.setBytes(std.mem.asBytes(&args), 6);
            e.dispatchGroups(M.Size.of((hidden + 63) / 64, max_b, 1), M.Size.of(128, 1, 1));
            if (with_barrier) e.barrier();
        }
    };
}

test "Qwen4 EXL3 INT8 prefill: shape gates, default-off load, and cleanup" {
    try std.testing.expect(takesDense(32, 2048, 256, 8, true));
    try std.testing.expect(!takesDense(16, 2048, 256, 8, true));
    try std.testing.expect(!takesDense(32, 2048, 256, 8, false));
    try std.testing.expect(!takesDense(32, 2048, 256, 10, true));
    try std.testing.expect(takesMoe(32, 2048, 512, 2));
    try std.testing.expect(takesMoe(64, 2048, 512, 3));
    try std.testing.expect(!takesMoe(32, 2048, 512, 1));
    try std.testing.expect(!takesMoe(16, 2048, 512, 2));
    const Mock = struct {
        pub const State = struct { live_pipes: usize = 0, live_bufs: usize = 0, dispatches: usize = 0 };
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
                return .{ .st = d.st };
            }
        };
        pub const Buffer = struct {
            st: *State,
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
    var st: Mock.State = .{};
    try std.testing.expect(K.load(std.testing.allocator, .{ .st = &st }, true, false, false) == null);
    var k = K.load(std.testing.allocator, .{ .st = &st }, true, true, false).?;
    const b = Mock.Buffer{ .st = &st };
    const enc = Mock.ComputeEncoder{ .st = &st };
    try std.testing.expect(k.encodeDense(enc, b, b, b, b, 0, b, 0, 64, 2048, 256, 8, true));
    try std.testing.expectEqual(@as(usize, 3), st.dispatches);
    try std.testing.expect(!k.canMoe(64, 2048, 512, 2));
    k.deinit();
    try std.testing.expectEqual(@as(usize, 0), st.live_pipes);
    try std.testing.expectEqual(@as(usize, 0), st.live_bufs);
}
