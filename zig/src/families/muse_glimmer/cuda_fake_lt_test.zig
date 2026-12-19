//! Fake cuBLASLt library hooks executing exact FP32-accumulated BF16/FP16 row-major GEMM for host tests.
const std = @import("std");
const cuda = @import("cuda");
const cfg_mod = @import("cuda_config.zig");
const ref = @import("cuda_ref.zig");

const Dtype = cfg_mod.Dtype;
const cublas = cuda.cublaslt;

const LayoutRec = struct {
    dtype: cublas.DataType,
    rows: u64,
    cols: u64,
    ld: i64,
};

const DescRec = struct {
    compute: c_int,
    scale: cublas.DataType,
    ta: c_int = 0,
    tb: c_int = 0,
};

pub const FakeCublas = struct {
    gpa: std.mem.Allocator,
    lib: cublas.Library,
    descs: std.AutoHashMapUnmanaged(usize, DescRec) = .empty,
    layouts: std.AutoHashMapUnmanaged(usize, LayoutRec) = .empty,
    next_id: usize = 1,
    live_handles: usize = 0,
    live_prefs: usize = 0,
    gemm_count: usize = 0,

    var active: ?*FakeCublas = null;

    pub fn init(gpa: std.mem.Allocator) !*FakeCublas {
        const c = try gpa.create(FakeCublas);
        c.* = .{ .gpa = gpa, .lib = undefined };
        c.lib.api.cublasLtCreate = ltCreate;
        c.lib.api.cublasLtDestroy = ltDestroy;
        c.lib.api.cublasLtGetVersion = ltGetVersion;
        c.lib.api.cublasLtGetStatusName = ltGetStatusName;
        c.lib.api.cublasLtMatmulDescCreate = ltDescCreate;
        c.lib.api.cublasLtMatmulDescDestroy = ltDescDestroy;
        c.lib.api.cublasLtMatmulDescSetAttribute = ltDescSetAttr;
        c.lib.api.cublasLtMatrixLayoutCreate = ltLayoutCreate;
        c.lib.api.cublasLtMatrixLayoutDestroy = ltLayoutDestroy;
        c.lib.api.cublasLtMatrixLayoutSetAttribute = ltLayoutSetAttr;
        c.lib.api.cublasLtMatmulPreferenceCreate = ltPrefCreate;
        c.lib.api.cublasLtMatmulPreferenceDestroy = ltPrefDestroy;
        c.lib.api.cublasLtMatmulPreferenceSetAttribute = ltPrefSetAttr;
        c.lib.api.cublasLtMatmulAlgoGetHeuristic = ltGetHeuristic;
        c.lib.api.cublasLtMatmulAlgoCheck = ltAlgoCheck;
        c.lib.api.cublasLtMatmulAlgoConfigGetAttribute = ltAlgoCfgGet;
        c.lib.api.cublasLtMatmulAlgoConfigSetAttribute = ltAlgoCfgSet;
        c.lib.api.cublasLtMatmul = ltMatmul;
        active = c;
        return c;
    }

    pub fn deinit(c: *FakeCublas) void {
        c.descs.deinit(c.gpa);
        c.layouts.deinit(c.gpa);
        if (active == c) active = null;
        c.gpa.destroy(c);
    }

    pub fn expectClean(c: *const FakeCublas) !void {
        try std.testing.expectEqual(@as(usize, 0), c.descs.count());
        try std.testing.expectEqual(@as(usize, 0), c.layouts.count());
        try std.testing.expectEqual(@as(usize, 0), c.live_handles);
        try std.testing.expectEqual(@as(usize, 0), c.live_prefs);
    }

    fn ptrAs(comptime T: type, addr: u64) [*]T {
        return @ptrFromInt(@as(usize, @intCast(addr)));
    }

    fn constPtrAs(comptime T: type, addr: u64) [*]const T {
        return @ptrFromInt(@as(usize, @intCast(addr)));
    }

    fn ltCreate(out: *cublas.Handle) callconv(.c) cublas.Status {
        const c = active orelse return 1;
        c.live_handles += 1;
        c.next_id += 1;
        out.* = @ptrFromInt(0x4000 + c.next_id);
        return 0;
    }

    fn ltDestroy(_: cublas.Handle) callconv(.c) cublas.Status {
        const c = active orelse return 1;
        c.live_handles -= 1;
        return 0;
    }

    fn ltGetVersion() callconv(.c) usize {
        return 13000;
    }

    fn ltGetStatusName(_: cublas.Status) callconv(.c) ?[*:0]const u8 {
        return "FAKE_CUBLASLT";
    }

    fn ltDescCreate(out: *cublas.MatmulDesc, compute: c_int, scale: cublas.DataType) callconv(.c) cublas.Status {
        const c = active orelse return 1;
        if (compute != cublas.compute_32f or scale != .f32) return 7;
        c.next_id += 1;
        const id = 0x5000 + c.next_id;
        c.descs.put(c.gpa, id, .{ .compute = compute, .scale = scale }) catch return 1;
        out.* = @ptrFromInt(id);
        return 0;
    }

    fn ltDescDestroy(h: cublas.MatmulDesc) callconv(.c) cublas.Status {
        const c = active orelse return 1;
        return if (c.descs.remove(@intFromPtr(h))) 0 else 1;
    }

    fn ltDescSetAttr(h: cublas.MatmulDesc, attr: c_int, buf: ?*const anyopaque, _: usize) callconv(.c) cublas.Status {
        const c = active orelse return 1;
        const rec = c.descs.getPtr(@intFromPtr(h)) orelse return 1;
        const v: c_int = @as(*const c_int, @ptrCast(@alignCast(buf.?))).*;
        if (attr == cublas.desc_transa) rec.ta = v else if (attr == cublas.desc_transb) rec.tb = v;
        return 0;
    }

    fn ltLayoutCreate(out: *cublas.Layout, dt: cublas.DataType, rows: u64, cols: u64, ld: i64) callconv(.c) cublas.Status {
        const c = active orelse return 1;
        c.next_id += 1;
        const id = 0x6000 + c.next_id;
        c.layouts.put(c.gpa, id, .{ .dtype = dt, .rows = rows, .cols = cols, .ld = ld }) catch return 1;
        out.* = @ptrFromInt(id);
        return 0;
    }

    fn ltLayoutDestroy(h: cublas.Layout) callconv(.c) cublas.Status {
        const c = active orelse return 1;
        return if (c.layouts.remove(@intFromPtr(h))) 0 else 1;
    }

    fn ltLayoutSetAttr(_: cublas.Layout, _: c_int, _: ?*const anyopaque, _: usize) callconv(.c) cublas.Status {
        return 0;
    }

    fn ltPrefCreate(out: *cublas.Preference) callconv(.c) cublas.Status {
        const c = active orelse return 1;
        c.live_prefs += 1;
        c.next_id += 1;
        out.* = @ptrFromInt(0x7000 + c.next_id);
        return 0;
    }

    fn ltPrefDestroy(_: cublas.Preference) callconv(.c) cublas.Status {
        const c = active orelse return 1;
        c.live_prefs -= 1;
        return 0;
    }

    fn ltPrefSetAttr(_: cublas.Preference, _: c_int, _: ?*const anyopaque, _: usize) callconv(.c) cublas.Status {
        return 0;
    }

    fn ltGetHeuristic(
        _: cublas.Handle,
        _: cublas.MatmulDesc,
        _: cublas.Layout,
        _: cublas.Layout,
        _: cublas.Layout,
        _: cublas.Layout,
        _: cublas.Preference,
        _: c_int,
        out: [*]cublas.Heuristic,
        found: *c_int,
    ) callconv(.c) cublas.Status {
        out[0] = .{ .algo = .{ .data = @splat(1) }, .workspace_size = 0, .state = 0, .waves_count = 1.0, .reserved = @splat(0) };
        found.* = 1;
        return 0;
    }

    fn ltAlgoCheck(
        _: cublas.Handle,
        _: cublas.MatmulDesc,
        _: cublas.Layout,
        _: cublas.Layout,
        _: cublas.Layout,
        _: cublas.Layout,
        _: *const cublas.Algo,
        out: *cublas.Heuristic,
    ) callconv(.c) cublas.Status {
        out.* = .{ .algo = .{ .data = @splat(1) }, .workspace_size = 0, .state = 0, .waves_count = 1.0, .reserved = @splat(0) };
        return 0;
    }

    fn ltAlgoCfgGet(_: *const cublas.Algo, _: c_int, _: ?*anyopaque, _: usize, _: ?*usize) callconv(.c) cublas.Status {
        return 0;
    }

    fn ltAlgoCfgSet(_: *cublas.Algo, _: c_int, _: ?*const anyopaque, _: usize) callconv(.c) cublas.Status {
        return 0;
    }

    fn ltMatmul(
        _: cublas.Handle,
        desc_h: cublas.MatmulDesc,
        _: ?*const anyopaque,
        a_ptr: cuda.abi.DevicePtr,
        a_h: cublas.Layout,
        b_ptr: cuda.abi.DevicePtr,
        b_h: cublas.Layout,
        _: ?*const anyopaque,
        _: cuda.abi.DevicePtr,
        _: cublas.Layout,
        d_ptr: cuda.abi.DevicePtr,
        d_h: cublas.Layout,
        _: ?*const cublas.Algo,
        _: cuda.abi.DevicePtr,
        _: usize,
        _: cuda.abi.Stream,
    ) callconv(.c) cublas.Status {
        const c = active orelse return 1;
        const desc = c.descs.get(@intFromPtr(desc_h)) orelse return 1;
        const la = c.layouts.get(@intFromPtr(a_h)) orelse return 1;
        const lb = c.layouts.get(@intFromPtr(b_h)) orelse return 1;
        const ld = c.layouts.get(@intFromPtr(d_h)) orelse return 1;
        if (desc.ta != @backingInt(cublas.Op.t) or desc.tb != @backingInt(cublas.Op.n)) return 7;
        const in_dim: usize = @intCast(la.rows);
        const out_dim: usize = @intCast(la.cols);
        const rows: usize = @intCast(lb.cols);
        if (lb.rows != in_dim or ld.rows != out_dim or ld.cols != rows) return 7;
        const dt: Dtype = switch (la.dtype) {
            .bf16 => .bf16,
            .f16 => .fp16,
            else => return 7,
        };
        const w = constPtrAs(u16, a_ptr);
        const x = constPtrAs(u16, b_ptr);
        c.gemm_count += 1;
        if (ld.dtype == .f32) {
            const out = ptrAs(f32, d_ptr);
            for (0..rows) |r| {
                ref.linearF32Out(x[r * in_dim ..][0..in_dim], w[0 .. out_dim * in_dim], out[r * out_dim ..][0..out_dim], out_dim, in_dim, dt);
            }
        } else {
            const out = ptrAs(u16, d_ptr);
            for (0..rows) |r| {
                ref.linear16(x[r * in_dim ..][0..in_dim], w[0 .. out_dim * in_dim], out[r * out_dim ..][0..out_dim], out_dim, in_dim, dt);
            }
        }
        return 0;
    }
};
