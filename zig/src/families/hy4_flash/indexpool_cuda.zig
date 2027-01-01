//! CUDA launch for Hy4-flash's FP32 sparse-index key pooling.
const cuda = @import("cuda");
const groups = @import("index_groups.zig");

fn dependentLaunches(d: *const cuda.Driver) bool {
    var dev: cuda.abi.Device = 0;
    var major: c_int = 0;
    if (d.api.cuCtxGetDevice(&dev) != cuda.abi.success) return false;
    return d.api.cuDeviceGetAttribute(&major, .compute_capability_major, dev) == cuda.abi.success and major >= 9;
}

pub const symbol = "tf_hy4_pool_groups";
pub const threads = 128;

pub const Bindings = struct { values: u64, gates: u64, position_bias: u64, pooled: u64 };

pub const Kernels = struct {
    module: cuda.Module,
    pool_fn: cuda.Function,
    pdl: bool = false,

    pub fn load(driver: *const cuda.Driver) !Kernels {
        if (!cuda.kernels.available) return error.BuiltWithoutKernels;
        var module = try open(driver);
        errdefer module.unload();
        return .{ .module = module, .pool_fn = try module.function(symbol), .pdl = dependentLaunches(driver) };
    }

    pub fn deinit(self: *Kernels) void {
        self.module.unload();
        self.* = undefined;
    }

    pub fn run(self: Kernels, stream: cuda.Stream, refs: Bindings, shape: groups.PoolShape) !void {
        try runWith(self.pool_fn, stream, refs, shape, self.pdl);
    }
};

pub fn open(driver: *const cuda.Driver) !cuda.Module {
    return cuda.Module.load(driver, cuda.kernels.hy4_indexpool);
}

pub fn load(module: cuda.Module) !cuda.Function {
    return module.function(symbol);
}

pub fn run(kernel: cuda.Function, stream: cuda.Stream, refs: Bindings, shape: groups.PoolShape) !void {
    try runWith(kernel, stream, refs, shape, false);
}

fn runWith(kernel: cuda.Function, stream: cuda.Stream, refs: Bindings, shape: groups.PoolShape, pdl: bool) !void {
    if (shape.groups == 0 or shape.width == 0) return;
    var args: cuda.Args = .{};
    inline for (.{ refs.values, refs.gates, refs.position_bias, refs.pooled, shape.groups, shape.width }) |arg| {
        args.add(arg);
    }
    const columns = (shape.width - 1) / threads + 1;
    try cuda.launch.launch(kernel, .{ .grid = .{ .x = shape.groups, .y = columns }, .block = .{ .x = threads }, .pdl = pdl }, stream, &args);
}
