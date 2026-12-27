//! CUDA graphs: captured from a stream or built node by node, instantiated once, replayed and updated in place.

const std = @import("std");
const abi = @import("abi.zig");
const Driver = @import("driver.zig").Driver;
const Error = @import("driver.zig").Error;
const Stream = @import("stream.zig").Stream;
const Function = @import("module.zig").Function;
const launch = @import("launch.zig");

pub const Node = abi.GraphNode;

/// Starts capturing `stream`; every launch on it is recorded until `endCapture`, nothing runs.
pub fn beginCapture(stream: Stream, mode: abi.CaptureMode) Error!void {
    const source = @import("copy_source.zig");
    try source.captureBegin(stream, mode);
    errdefer source.captureEnd(stream);
    try stream.d.check(stream.d.api.cuStreamBeginCapture_v2(stream.handle, mode), "cuStreamBeginCapture");
}

/// Ends the capture; an invalidated capture returns an error and no graph.
pub fn endCapture(stream: Stream) Error!Graph {
    const source = @import("copy_source.zig");
    var g: abi.Graph = null;
    // An invalidated end still ends the sequence, a wrong-thread end does not: keep the guard only while it captures.
    errdefer if ((captureStatus(stream) catch .active) == .none) source.captureEnd(stream);
    try stream.d.check(stream.d.api.cuStreamEndCapture(stream.handle, &g), "cuStreamEndCapture");
    source.captureEnd(stream);
    return .{ .d = stream.d, .handle = g };
}

pub fn captureStatus(stream: Stream) Error!abi.CaptureStatus {
    var s: abi.CaptureStatus = .none;
    try stream.d.check(stream.d.api.cuStreamIsCapturing(stream.handle, &s), "cuStreamIsCapturing");
    return s;
}

fn nodeParams(f: Function, cfg: launch.Config, args: *launch.Args) Error!abi.KernelNodeParams {
    try cfg.validate();
    try launch.validateDynamicShared(f, cfg.shared);
    if (cfg.cluster != null or cfg.pdl or cfg.cooperative) return error.Invalid;
    return .{
        .func = f.handle,
        .grid_x = cfg.grid.x,
        .grid_y = cfg.grid.y,
        .grid_z = cfg.grid.z,
        .block_x = cfg.block.x,
        .block_y = cfg.block.y,
        .block_z = cfg.block.z,
        .shared_bytes = cfg.shared,
        .params = args.pointers(),
        .extra = null,
    };
}

pub const Graph = struct {
    d: *const Driver,
    handle: abi.Graph,

    pub fn init(d: *const Driver) Error!Graph {
        var g: abi.Graph = null;
        try d.check(d.api.cuGraphCreate(&g, 0), "cuGraphCreate");
        return .{ .d = d, .handle = g };
    }

    pub fn deinit(self: *Graph) void {
        _ = self.d.api.cuGraphDestroy(self.handle);
        self.* = undefined;
    }

    /// A kernel node after `deps`; the driver copies the argument values, so `args` may change afterwards.
    pub fn addKernel(self: Graph, deps: []const Node, f: Function, cfg: launch.Config, args: *launch.Args) Error!Node {
        const p = try nodeParams(f, cfg, args);
        var n: Node = null;
        try self.d.check(self.d.api.cuGraphAddKernelNode_v2(&n, self.handle, if (deps.len > 0) deps.ptr else null, deps.len, &p), "cuGraphAddKernelNode");
        return n;
    }

    /// New arguments or geometry for a node of this (template) graph, before it is instantiated again or updated from.
    pub fn setKernel(self: Graph, node: Node, f: Function, cfg: launch.Config, args: *launch.Args) Error!void {
        const p = try nodeParams(f, cfg, args);
        try self.d.check(self.d.api.cuGraphKernelNodeSetParams_v2(node, &p), "cuGraphKernelNodeSetParams");
    }

    pub fn depend(self: Graph, from: Node, to: Node) Error!void {
        const a = [1]Node{from};
        const b = [1]Node{to};
        try self.d.check(self.d.api.cuGraphAddDependencies(self.handle, &a, &b, 1), "cuGraphAddDependencies");
    }

    pub fn nodeCount(self: Graph) Error!usize {
        var n: usize = 0;
        try self.d.check(self.d.api.cuGraphGetNodes(self.handle, null, &n), "cuGraphGetNodes");
        return n;
    }

    /// Fills `out` with the graph's nodes (capture order for captured graphs) and returns them.
    pub fn nodes(self: Graph, out: []Node) Error![]Node {
        var n: usize = out.len;
        try self.d.check(self.d.api.cuGraphGetNodes(self.handle, out.ptr, &n), "cuGraphGetNodes");
        return out[0..@min(n, out.len)];
    }

    pub fn instantiate(self: Graph) Error!Exec {
        if (try self.instantiateInRoom()) |exec| return exec;
        try self.d.check(2, "cuGraphInstantiateWithFlags");
        unreachable;
    }

    /// `instantiate`, or null without an error line when the device has no memory for the graph.
    pub fn instantiateInRoom(self: Graph) Error!?Exec {
        var e: abi.GraphExec = null;
        const res = self.d.api.cuGraphInstantiateWithFlags(&e, self.handle, 0);
        // A capture-policy refusal is recoverable: callers can execute the same body eagerly.
        if (res == 800) return error.GraphNotPermitted;
        if (res == 2) return null;
        try self.d.check(res, "cuGraphInstantiateWithFlags");
        return .{ .d = self.d, .handle = e };
    }
};

pub const Exec = struct {
    d: *const Driver,
    handle: abi.GraphExec,

    pub fn deinit(self: *Exec) void {
        _ = self.d.api.cuGraphExecDestroy(self.handle);
        self.* = undefined;
    }

    /// Moves the graph's work to the device ahead of the first launch, so that launch pays no setup.
    pub fn upload(self: Exec, stream: Stream) Error!void {
        try self.d.check(self.d.api.cuGraphUpload(self.handle, stream.handle), "cuGraphUpload");
    }

    pub fn launchOn(self: Exec, stream: Stream) Error!void {
        try self.d.check(self.d.api.cuGraphLaunch(self.handle, stream.handle), "cuGraphLaunch");
    }

    /// Changes one kernel node's arguments or geometry in the executable graph without rebuilding it.
    pub fn setKernel(self: Exec, node: Node, f: Function, cfg: launch.Config, args: *launch.Args) Error!void {
        const p = try nodeParams(f, cfg, args);
        try self.d.check(self.d.api.cuGraphExecKernelNodeSetParams_v2(self.handle, node, &p), "cuGraphExecKernelNodeSetParams");
    }

    /// Takes every node's parameters from `g`, which must have the same topology; returns the driver's verdict.
    pub fn update(self: Exec, g: Graph) Error!abi.ExecUpdateResult {
        var info: abi.ExecUpdateResultInfo = .{ .result = .success, .error_node = null, .error_from_node = null };
        const res = self.d.api.cuGraphExecUpdate_v2(self.handle, g.handle, &info);
        if (res == abi.success) return info.result;
        if (info.result != .success) return info.result;
        try self.d.check(res, "cuGraphExecUpdate");
        unreachable;
    }
};

test "Graph.addKernel and setKernel enforce fail-closed smem_optin guard" {
    const fake_ctx: abi.Context = @ptrFromInt(0x7001);
    const prior = launch.currentContext();
    defer launch.setCurrentContext(prior);
    const Fake = struct {
        var add_calls: usize = 0;
        var set_calls: usize = 0;
        fn addNode(out: *abi.GraphNode, _: abi.Graph, _: ?[*]const abi.GraphNode, _: usize, _: *const abi.KernelNodeParams) callconv(.c) abi.Result {
            add_calls += 1;
            out.* = @ptrFromInt(0x9001);
            return abi.success;
        }
        fn setNode(_: abi.GraphNode, _: *const abi.KernelNodeParams) callconv(.c) abi.Result {
            set_calls += 1;
            return abi.success;
        }
    };
    var d: Driver = undefined;
    d.func_name = null;
    d.api.cuGraphAddKernelNode_v2 = Fake.addNode;
    d.api.cuGraphKernelNodeSetParams_v2 = Fake.setNode;
    const g: Graph = .{ .d = &d, .handle = @ptrFromInt(0x8001) };
    const f: Function = .{ .d = &d, .handle = @ptrFromInt(1) };
    var a: launch.Args = .{};

    // Unrecorded optin fails closed for shared > 0.
    launch.setCurrentContext(fake_ctx);
    Fake.add_calls = 0;
    try std.testing.expectError(error.Invalid, g.addKernel(&.{}, f, .{ .grid = .{ .x = 1 }, .block = .{ .x = 32 }, .shared = 4096 }, &a));
    try std.testing.expectEqual(@as(usize, 0), Fake.add_calls);

    // Recorded V100 96 KB optin: > 98_304 refused, <= 98_304 allowed.
    try launch.retainSharedOptin(fake_ctx, 98_304);
    defer _ = launch.releaseSharedOptin(fake_ctx);
    try std.testing.expectError(error.Invalid, g.addKernel(&.{}, f, .{ .grid = .{ .x = 1 }, .block = .{ .x = 32 }, .shared = 98_305 }, &a));
    try std.testing.expectEqual(@as(usize, 0), Fake.add_calls);
    const node = try g.addKernel(&.{}, f, .{ .grid = .{ .x = 1 }, .block = .{ .x = 32 }, .shared = 98_304 }, &a);
    try std.testing.expectEqual(@as(usize, 1), Fake.add_calls);

    Fake.set_calls = 0;
    try std.testing.expectError(error.Invalid, g.setKernel(node, f, .{ .grid = .{ .x = 1 }, .block = .{ .x = 32 }, .shared = 98_305 }, &a));
    try std.testing.expectEqual(@as(usize, 0), Fake.set_calls);
    try g.setKernel(node, f, .{ .grid = .{ .x = 1 }, .block = .{ .x = 32 }, .shared = 98_304 }, &a);
    try std.testing.expectEqual(@as(usize, 1), Fake.set_calls);
}
