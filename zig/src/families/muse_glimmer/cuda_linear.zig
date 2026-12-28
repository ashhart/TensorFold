//! Muse-Glimmer-1.5-30B CUDA dense linear runner over cuBLASLt (strict FP32 accumulate, no TF32/fast modes).
const std = @import("std");
const cuda = @import("cuda");
const cfg_mod = @import("cuda_config.zig");
const Dtype = cfg_mod.Dtype;

const cublas = cuda.cublaslt;

pub const max_cached_plans: usize = 192;

pub const PlanKey = struct {
    rows: u32,
    out_dim: u32,
    in_dim: u32,
    out_f32: bool,
};

pub fn toCublasType(d: Dtype) cublas.DataType {
    return switch (d) {
        .bf16 => .bf16,
        .fp16 => .f16,
    };
}

/// Shared cuBLASLt handle, workspace, and bounded plan cache for BF16/FP16 row-major projections.
pub const LinearRunner = struct {
    gpa: std.mem.Allocator,
    lt: *const cublas.Library,
    owned_lt: ?*cublas.Library = null,
    handle: cublas.Handle,
    dtype: Dtype,
    workspace: cuda.DeviceBuffer,
    plans: std.AutoHashMapUnmanaged(PlanKey, cublas.Gemm) = .empty,

    /// Open system cuBLASLt and allocate `workspace_bytes` on the active device.
    pub fn open(gpa: std.mem.Allocator, d: *const cuda.Driver, dtype: Dtype, workspace_bytes: usize) !LinearRunner {
        const lib = try gpa.create(cublas.Library);
        errdefer gpa.destroy(lib);
        lib.* = try cublas.Library.open();
        errdefer lib.close();
        var runner = try initWithLibrary(gpa, d, lib, dtype, workspace_bytes);
        runner.owned_lt = lib;
        return runner;
    }

    /// Initialize over a caller-owned cuBLASLt library (used by production `open` and host fake-GPU tests).
    pub fn initWithLibrary(
        gpa: std.mem.Allocator,
        d: *const cuda.Driver,
        lt: *const cublas.Library,
        dtype: Dtype,
        workspace_bytes: usize,
    ) !LinearRunner {
        var ws = try cuda.DeviceBuffer.alloc(d, @max(workspace_bytes, 256));
        errdefer ws.free();
        const handle = try cublas.createHandle(lt);
        errdefer _ = lt.api.cublasLtDestroy(handle);
        return .{
            .gpa = gpa,
            .lt = lt,
            .handle = handle,
            .dtype = dtype,
            .workspace = ws,
        };
    }

    pub fn deinit(r: *LinearRunner) void {
        r.clearPlans();
        r.plans.deinit(r.gpa);
        _ = r.lt.api.cublasLtDestroy(r.handle);
        r.workspace.free();
        if (r.owned_lt) |lib| {
            lib.close();
            r.gpa.destroy(lib);
        }
        r.* = undefined;
    }

    fn clearPlans(r: *LinearRunner) void {
        var it = r.plans.valueIterator();
        while (it.next()) |g| g.deinit();
        r.plans.clearRetainingCapacity();
    }

    /// Compute row-major `out[rows, out_dim] = x[rows, in_dim] @ w[out_dim, in_dim]^T` with FP32 accumulation.
    pub fn project(
        r: *LinearRunner,
        s: cuda.Stream,
        rows: u32,
        x: u64,
        w: u64,
        out: u64,
        out_dim: u32,
        in_dim: u32,
        out_f32: bool,
    ) !void {
        if (rows == 0 or out_dim == 0 or in_dim == 0) return;
        const key: PlanKey = .{ .rows = rows, .out_dim = out_dim, .in_dim = in_dim, .out_f32 = out_f32 };
        const plan = try r.planFor(key);
        try plan.run(1.0, w, x, 0.0, out, r.workspace.ptr, r.workspace.len, s.handle);
    }

    /// Make the plans `project` will use for these shapes, outside any stream capture, without one evicting another.
    pub fn prepare(r: *LinearRunner, keys: []const PlanKey) !void {
        var missing: usize = 0;
        for (keys) |k| {
            if (!r.plans.contains(k)) missing += 1;
        }
        if (r.plans.count() + missing > max_cached_plans) r.clearPlans();
        for (keys) |k| {
            if (k.rows != 0 and k.out_dim != 0 and k.in_dim != 0) _ = try r.planFor(k);
        }
    }

    fn planFor(r: *LinearRunner, key: PlanKey) !*const cublas.Gemm {
        if (r.plans.getPtr(key)) |p| return p;
        if (r.plans.count() >= max_cached_plans) r.clearPlans();
        const in_dt = toCublasType(r.dtype);
        const out_dt: cublas.DataType = if (key.out_f32) .f32 else in_dt;
        const spec: cublas.Spec = .{
            .ta = .t,
            .tb = .n,
            .m = key.out_dim,
            .n = key.rows,
            .k = key.in_dim,
            .a = in_dt,
            .b = in_dt,
            .c = out_dt,
            .lda = key.in_dim,
            .ldb = key.in_dim,
            .ldc = key.out_dim,
        };
        var gemm = try cublas.Gemm.init(r.lt, r.handle, spec, r.workspace.len);
        errdefer gemm.deinit();
        const gop = try r.plans.getOrPut(r.gpa, key);
        gop.value_ptr.* = gemm;
        return gop.value_ptr;
    }
};
