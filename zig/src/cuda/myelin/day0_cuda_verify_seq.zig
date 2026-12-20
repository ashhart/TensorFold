//! GPU 0-ULP verifiers for norm, decode/prefill GQA attention, and GatedDeltaNet OpenKinds.
const std = @import("std");
const abi = @import("../abi.zig");
const Driver = @import("../driver.zig").Driver;
const Function = @import("../module.zig").Function;
const Stream = @import("../stream.zig").Stream;
const DeviceBuffer = @import("../memory.zig").DeviceBuffer;
const launch = @import("../launch.zig");
const ls = @import("launch_spec.zig");
const sandbox = @import("sandbox.zig");
const dk = @import("day0_cuda_kernels.zig");
const dq = @import("day0_cuda_quant_kernels.zig");
const dp = @import("day0_cuda_prefill_kernels.zig");
const dd = @import("day0_cuda_deltanet_kernels.zig");
const cg = @import("day0_cuda_codegen.zig");
const ver = @import("day0_cuda_verify.zig");
const Allocator = std.mem.Allocator;

pub fn verifyAddNorm(gpa: Allocator, d: *const Driver, s: Stream, base_f: Function, cand_f: Function, cl: cg.Day0LaunchSpec, key: cg.OpenKey, reps: usize) !sandbox.EvalOutcome {
    const hidden = @max(key.k, 64);
    const rows = ver.capNByBudget(key);
    const elems: usize = @as(usize, rows) * hidden;
    var h = try ver.uploadBf16(gpa, d, elems, 0x501, 0.7);
    defer h.free();
    var rbuf = try ver.uploadBf16(gpa, d, elems, 0x502, 0.3);
    defer rbuf.free();
    var w = try ver.uploadBf16(gpa, d, hidden, 0x503, 1.0);
    defer w.free();
    var ho = try DeviceBuffer.alloc(d, elems * 2);
    defer ho.free();
    var xo = try DeviceBuffer.alloc(d, elems * 2);
    defer xo.free();
    const ref_h = try gpa.alloc(u8, elems * 4);
    defer gpa.free(ref_h);
    const cand_h = try gpa.alloc(u8, elems * 4);
    defer gpa.free(cand_h);
    const args: dk.NormArgs = .{ .hidden = hidden, .rows = rows, .eps = 1e-6 };
    const Runner = struct {
        s: Stream,
        h: u64,
        r: u64,
        w: u64,
        ho: DeviceBuffer,
        xo: DeviceBuffer,
        rows: u32,
        bytes: usize,
        args: dk.NormArgs,
        pub fn runExact(self: @This(), f: Function, sp: ls.LaunchSpec, dst: []u8) !void {
            try self.runTimed(f, sp, 1);
            try self.s.synchronize();
            try self.ho.download(0, dst[0..self.bytes]);
            try self.xo.download(0, dst[self.bytes .. self.bytes * 2]);
        }
        pub fn runTimed(self: @This(), f: Function, sp: ls.LaunchSpec, rep: usize) !void {
            const blk = sp.resolveBlock(256, 1, 1);
            const grid: abi.Dim3 = .{ .x = 1, .y = self.rows };
            var la: launch.Args = .{};
            inline for (.{ self.h, self.r, self.w, self.ho.ptr, self.xo.ptr, self.args }) |v| la.add(v);
            for (0..rep) |_| try launch.launch(f, .{ .grid = grid, .block = blk, .shared = sp.smem_bytes }, self.s, &la);
        }
    };
    const runner: Runner = .{ .s = s, .h = h.ptr, .r = rbuf.ptr, .w = w.ptr, .ho = ho, .xo = xo, .rows = rows, .bytes = elems * 2, .args = args };
    return sandbox.verifyAndBenchCuda(d, s, runner, base_f, .{}, cand_f, cl.base, ref_h, cand_h, reps);
}

/// Picks a divisor of `heads` for GQA verification so `qh / (heads / kv_heads)` is always in bounds.
pub fn safeKvHeads(heads: u32) u32 {
    if (heads >= 4 and heads % 4 == 0) return heads / 4;
    if (heads >= 2 and heads % 2 == 0) return heads / 2;
    return 1;
}

pub fn verifyAttn(gpa: Allocator, d: *const Driver, s: Stream, base_f: Function, cand_f: Function, cl: cg.Day0LaunchSpec, key: cg.OpenKey, reps: usize) !sandbox.EvalOutcome {
    const hd = @min(@max(key.k, 32), 256);
    const heads = @max(ver.capNByBudget(key), 2);
    const kv_heads = safeKvHeads(heads);
    const seq_len: u32 = 64;
    var q = try ver.uploadBf16(gpa, d, @as(usize, heads) * hd, 0x601, 0.5);
    defer q.free();
    var kc = try ver.uploadBf16(gpa, d, @as(usize, kv_heads) * seq_len * hd, 0x602, 0.5);
    defer kc.free();
    var vc = try ver.uploadBf16(gpa, d, @as(usize, kv_heads) * seq_len * hd, 0x603, 0.5);
    defer vc.free();
    var out = try DeviceBuffer.alloc(d, @as(usize, heads) * hd * 2);
    defer out.free();
    const ref_h = try gpa.alloc(u8, @as(usize, heads) * hd * 2);
    defer gpa.free(ref_h);
    const cand_h = try gpa.alloc(u8, @as(usize, heads) * hd * 2);
    defer gpa.free(cand_h);
    const args: dk.AttnArgs = .{ .heads = heads, .kv_heads = kv_heads, .head_dim = hd, .seq_len = seq_len, .max_seq = seq_len, .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(hd))), .window = 0, .softcap = 30.0, .kv_fp16 = 0 };
    const Runner = struct {
        s: Stream,
        q: u64,
        kc: u64,
        vc: u64,
        out: DeviceBuffer,
        args: dk.AttnArgs,
        pub fn runExact(self: @This(), f: Function, sp: ls.LaunchSpec, dst: []u8) !void {
            try self.runTimed(f, sp, 1);
            try self.s.synchronize();
            try self.out.download(0, dst);
        }
        pub fn runTimed(self: @This(), f: Function, sp: ls.LaunchSpec, rep: usize) !void {
            const blk = sp.resolveBlock(128, 1, 1);
            const grid: abi.Dim3 = .{ .x = self.args.heads };
            var la: launch.Args = .{};
            inline for (.{ self.q, self.kc, self.vc, self.out.ptr, self.args }) |v| la.add(v);
            for (0..rep) |_| try launch.launch(f, .{ .grid = grid, .block = blk, .shared = sp.smem_bytes }, self.s, &la);
        }
    };
    const runner: Runner = .{ .s = s, .q = q.ptr, .kc = kc.ptr, .vc = vc.ptr, .out = out, .args = args };
    return sandbox.verifyAndBenchCuda(d, s, runner, base_f, .{}, cand_f, cl.base, ref_h, cand_h, reps);
}

pub fn verifyPrefill(gpa: Allocator, d: *const Driver, s: Stream, base_f: Function, cand_f: Function, cl: cg.Day0LaunchSpec, key: cg.OpenKey, reps: usize) !sandbox.EvalOutcome {
    const hd = @min(@max(key.k, 32), 256);
    const heads = @max(ver.capNByBudget(key), 2);
    const kv_heads = safeKvHeads(heads);
    const m: u32 = 16;
    const max_seq: u32 = 64;
    var q = try ver.uploadBf16(gpa, d, @as(usize, m) * heads * hd, 0x701, 0.5);
    defer q.free();
    var kc = try ver.uploadBf16(gpa, d, @as(usize, kv_heads) * max_seq * hd, 0x702, 0.5);
    defer kc.free();
    var vc = try ver.uploadBf16(gpa, d, @as(usize, kv_heads) * max_seq * hd, 0x703, 0.5);
    defer vc.free();
    var out = try DeviceBuffer.alloc(d, @as(usize, m) * heads * hd * 2);
    defer out.free();
    const ref_h = try gpa.alloc(u8, @as(usize, m) * heads * hd * 2);
    defer gpa.free(ref_h);
    const cand_h = try gpa.alloc(u8, @as(usize, m) * heads * hd * 2);
    defer gpa.free(cand_h);
    const args: dp.AttnPrefillArgs = .{ .heads = heads, .kv_heads = kv_heads, .head_dim = hd, .start_pos = 16, .m = m, .max_seq = max_seq, .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(hd))), .window = 0, .softcap = 30.0, .kv_fp16 = 0 };
    const Runner = struct {
        s: Stream,
        q: u64,
        kc: u64,
        vc: u64,
        out: DeviceBuffer,
        args: dp.AttnPrefillArgs,
        pub fn runExact(self: @This(), f: Function, sp: ls.LaunchSpec, dst: []u8) !void {
            try self.runTimed(f, sp, 1);
            try self.s.synchronize();
            try self.out.download(0, dst);
        }
        pub fn runTimed(self: @This(), f: Function, sp: ls.LaunchSpec, rep: usize) !void {
            const blk = sp.resolveBlock(128, 1, 1);
            const grid: abi.Dim3 = .{ .x = self.args.heads, .y = self.args.m };
            var la: launch.Args = .{};
            inline for (.{ self.q, self.kc, self.vc, self.out.ptr, self.args }) |v| la.add(v);
            for (0..rep) |_| try launch.launch(f, .{ .grid = grid, .block = blk, .shared = sp.smem_bytes }, self.s, &la);
        }
    };
    const runner: Runner = .{ .s = s, .q = q.ptr, .kc = kc.ptr, .vc = vc.ptr, .out = out, .args = args };
    return sandbox.verifyAndBenchCuda(d, s, runner, base_f, .{}, cand_f, cl.base, ref_h, cand_h, reps);
}

pub fn verifyDeltaNet(gpa: Allocator, d: *const Driver, s: Stream, base_f: Function, cand_f: Function, cl: cg.Day0LaunchSpec, key: cg.OpenKey, reps: usize) !sandbox.EvalOutcome {
    const dk_dim = @min(@max(key.k, 32), 256);
    const dv_dim = @min(@max(ver.capNByBudget(key), 32), 128);
    const nk: u32 = 2;
    const nv: u32 = 4;
    const m: u32 = 4;
    const conv_dim: usize = 2 * nk * dk_dim + nv * dv_dim;
    const state_elems: usize = @as(usize, nv) * dv_dim * dk_dim;
    var qkv = try ver.uploadBf16(gpa, d, @as(usize, m) * conv_dim, 0x801, 0.4);
    defer qkv.free();
    var a_in = try ver.uploadBf16(gpa, d, @as(usize, m) * nv, 0x802, 0.3);
    defer a_in.free();
    var b_in = try ver.uploadBf16(gpa, d, @as(usize, m) * nv, 0x803, 0.3);
    defer b_in.free();
    var a_log = try ver.uploadF32(gpa, d, nv, 0x804, 0.2);
    defer a_log.free();
    var dt_b = try ver.uploadF32(gpa, d, nv, 0x805, 0.2);
    defer dt_b.free();
    var st = try DeviceBuffer.alloc(d, state_elems * 4);
    defer st.free();
    const st_init = try gpa.alloc(f32, state_elems);
    defer gpa.free(st_init);
    ver.fillDetF32(st_init, 0x806, 0.1);
    const y_bytes: usize = @as(usize, m) * nv * dv_dim * 2;
    var y = try DeviceBuffer.alloc(d, y_bytes);
    defer y.free();
    const ref_h = try gpa.alloc(u8, y_bytes + state_elems * 4);
    defer gpa.free(ref_h);
    const cand_h = try gpa.alloc(u8, y_bytes + state_elems * 4);
    defer gpa.free(cand_h);
    const args: dd.GdnStepArgs = .{ .m = m, .nk = nk, .nv = nv, .dk = dk_dim, .dv = dv_dim };
    const Runner = struct {
        s: Stream,
        qkv: u64,
        a_in: u64,
        b_in: u64,
        a_log: u64,
        dt_b: u64,
        st: DeviceBuffer,
        st_init: []const u8,
        y: DeviceBuffer,
        y_bytes: usize,
        args: dd.GdnStepArgs,
        cand_h: abi.Function,
        cand_cols: u32,
        pub fn runExact(self: @This(), f: Function, sp: ls.LaunchSpec, dst: []u8) !void {
            try self.st.upload(0, self.st_init);
            try self.runTimed(f, sp, 1);
            try self.s.synchronize();
            try self.y.download(0, dst[0..self.y_bytes]);
            try self.st.download(0, dst[self.y_bytes..]);
        }
        pub fn runTimed(self: @This(), f: Function, sp: ls.LaunchSpec, rep: usize) !void {
            const blk = sp.resolveBlock(32, 1, 1);
            const cols: u32 = if (f.handle == self.cand_h) self.cand_cols else 1;
            const grid: abi.Dim3 = .{ .x = self.args.nv, .y = (self.args.dv + cols - 1) / cols };
            var la: launch.Args = .{};
            inline for (.{ self.qkv, self.a_in, self.b_in, self.a_log, self.dt_b, self.st.ptr, self.y.ptr, self.args }) |v| la.add(v);
            for (0..rep) |_| try launch.launch(f, .{ .grid = grid, .block = blk, .shared = sp.smem_bytes }, self.s, &la);
        }
    };
    const runner: Runner = .{
        .s = s,
        .qkv = qkv.ptr,
        .a_in = a_in.ptr,
        .b_in = b_in.ptr,
        .a_log = a_log.ptr,
        .dt_b = dt_b.ptr,
        .st = st,
        .st_init = std.mem.sliceAsBytes(st_init),
        .y = y,
        .y_bytes = y_bytes,
        .args = args,
        .cand_h = cand_f.handle,
        .cand_cols = cl.cols_per_warp,
    };
    return sandbox.verifyAndBenchCuda(d, s, runner, base_f, .{}, cand_f, cl.base, ref_h, cand_h, reps);
}

pub fn verifyGateUp(gpa: Allocator, d: *const Driver, s: Stream, base_f: Function, cand_f: Function, cl: cg.Day0LaunchSpec, key: cg.OpenKey, reps: usize) !sandbox.EvalOutcome {
    const k = @max(key.k, 64);
    const n = ver.capNByBudget(key);
    var x = try ver.uploadBf16(gpa, d, k, 0x901, 0.5);
    defer x.free();
    var wg = try ver.uploadBf16(gpa, d, @as(usize, n) * k, 0x902, 0.25);
    defer wg.free();
    var wu = try ver.uploadBf16(gpa, d, @as(usize, n) * k, 0x903, 0.25);
    defer wu.free();
    var out = try DeviceBuffer.alloc(d, @as(usize, n) * 2);
    defer out.free();
    const ref_h = try gpa.alloc(u8, @as(usize, n) * 2);
    defer gpa.free(ref_h);
    const cand_h = try gpa.alloc(u8, @as(usize, n) * 2);
    defer gpa.free(cand_h);
    const args: dk.GemvArgs = .{ .n = n, .k = k, .has_bias = 0 };
    const Runner = struct {
        s: Stream,
        x: u64,
        wg: u64,
        wu: u64,
        out: DeviceBuffer,
        args: dk.GemvArgs,
        cand_h: abi.Function,
        cand_cols: u32,
        pub fn runExact(self: @This(), f: Function, sp: ls.LaunchSpec, dst: []u8) !void {
            try self.runTimed(f, sp, 1);
            try self.s.synchronize();
            try self.out.download(0, dst);
        }
        pub fn runTimed(self: @This(), f: Function, sp: ls.LaunchSpec, rep: usize) !void {
            const blk = sp.resolveBlock(64, 1, 1);
            const cols: u32 = if (f.handle == self.cand_h) self.cand_cols else 1;
            const rows_blk = @max(1, (blk.x / 32) * cols);
            const grid: abi.Dim3 = .{ .x = (self.args.n + rows_blk - 1) / rows_blk };
            var la: launch.Args = .{};
            inline for (.{ self.x, self.wg, self.wu, self.out.ptr, self.args }) |v| la.add(v);
            for (0..rep) |_| try launch.launch(f, .{ .grid = grid, .block = blk, .shared = sp.smem_bytes }, self.s, &la);
        }
    };
    const runner: Runner = .{ .s = s, .x = x.ptr, .wg = wg.ptr, .wu = wu.ptr, .out = out, .args = args, .cand_h = cand_f.handle, .cand_cols = cl.cols_per_warp };
    return sandbox.verifyAndBenchCuda(d, s, runner, base_f, .{}, cand_f, cl.base, ref_h, cand_h, reps);
}

pub fn verifyMoeBf16(gpa: Allocator, d: *const Driver, s: Stream, base_f: Function, cand_f: Function, cl: cg.Day0LaunchSpec, key: cg.OpenKey, reps: usize) !sandbox.EvalOutcome {
    const k = @max(key.k, 64);
    const n = ver.capNByBudget(key);
    const w_stride: usize = @as(usize, n) * k;
    var x = try ver.uploadBf16(gpa, d, k, 0xa01, 0.5);
    defer x.free();
    var w = try ver.uploadBf16(gpa, d, w_stride * 2, 0xa02, 0.25);
    defer w.free();
    var ids = try DeviceBuffer.alloc(d, 16);
    defer ids.free();
    const id_vals = [4]u32{ 1, 0, 0, 0 };
    try ids.upload(0, std.mem.sliceAsBytes(&id_vals));
    var out = try DeviceBuffer.alloc(d, @as(usize, n) * 2);
    defer out.free();
    const ref_h = try gpa.alloc(u8, @as(usize, n) * 2);
    defer gpa.free(ref_h);
    const cand_h = try gpa.alloc(u8, @as(usize, n) * 2);
    defer gpa.free(cand_h);
    const args: dq.MoeLinearArgs = .{ .n = n, .k = k, .bits = 16, .group = 64, .slot = 0, .w_stride_elems = w_stride, .sb_stride_elems = 0 };
    const Runner = struct {
        s: Stream,
        x: u64,
        w: u64,
        ids: u64,
        out: DeviceBuffer,
        args: dq.MoeLinearArgs,
        cand_h: abi.Function,
        cand_cols: u32,
        pub fn runExact(self: @This(), f: Function, sp: ls.LaunchSpec, dst: []u8) !void {
            try self.runTimed(f, sp, 1);
            try self.s.synchronize();
            try self.out.download(0, dst);
        }
        pub fn runTimed(self: @This(), f: Function, sp: ls.LaunchSpec, rep: usize) !void {
            const blk = sp.resolveBlock(128, 1, 1);
            const cols: u32 = if (f.handle == self.cand_h) self.cand_cols else 1;
            const rows_blk = @max(1, (blk.x / 32) * cols);
            const grid: abi.Dim3 = .{ .x = (self.args.n + rows_blk - 1) / rows_blk };
            var la: launch.Args = .{};
            inline for (.{ self.x, self.w, self.ids, self.out.ptr, self.args }) |v| la.add(v);
            for (0..rep) |_| try launch.launch(f, .{ .grid = grid, .block = blk, .shared = sp.smem_bytes }, self.s, &la);
        }
    };
    const runner: Runner = .{ .s = s, .x = x.ptr, .w = w.ptr, .ids = ids.ptr, .out = out, .args = args, .cand_h = cand_f.handle, .cand_cols = cl.cols_per_warp };
    return sandbox.verifyAndBenchCuda(d, s, runner, base_f, .{}, cand_f, cl.base, ref_h, cand_h, reps);
}
