//! The real CUDA lookup, scaled embedding and FP32-table activation launches under guards and exact host baselines.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const family = @import("gemma4_cuda");
const cases = family.exlr8_cases;
const rig_ = @import("contract_rig.zig");
const contract = core.contract;
const Backend = struct {
    pub const max_rows = 512;
    a: std.mem.Allocator,
    rig: rig_.Rig,
    mod: cuda.Module,
    ids: u64 = 0,
    p: u64 = 0,
    t: u64 = 0,
    norm: u64 = 0,
    weights: u64 = 0,
    out: u64 = 0,
    pub fn prepare(b: *Backend, d: *cases.Data) !void {
        b.ids = try b.rig.input(std.mem.sliceAsBytes(d.ids));
        b.p = try b.rig.input(std.mem.sliceAsBytes(d.p));
        b.t = try b.rig.input(std.mem.sliceAsBytes(d.t));
        b.norm = try b.rig.input(std.mem.sliceAsBytes(d.norm));
        if (d.kind == .lookup) b.weights = try b.rig.input(d.bytes);
        b.out = try b.rig.output(d.expected.len * (if (d.kind == .lookup) @as(usize, 4) else 2));
    }
    pub fn run(b: *Backend, d: *cases.Data, control: bool) !void {
        var k: family.exlr8.Kit = undefined;
        const s = b.rig.s;
        switch (d.kind) {
            .lookup => {
                k.lookup_fn = try b.mod.function("tf_gemma4_exlr8_lookup");
                var j = d.job;
                if (control) j.pad0 ^= 256;
                try k.lookup(s, .{ .weights = b.weights, .job = j }, b.ids, b.out, d.rows);
            },
            .embed => {
                k.embed_fn = try b.mod.function("tf_gemma4_exlr8_embed");
                try k.embed(s, b.p, b.ids, b.out, d.rows, 2560, if (control) 1 else family.layer_input.scalar(@sqrt(@as(f64, 2560))));
            },
            .inputs => {
                k.ple_fn = try b.mod.function("tf_gemma4_ple_exlr8");
                try k.inputs(s, b.p, b.t, b.norm, b.out, d.rows, 42, .{ .scale = cases.Data.projectionScale(), .token = if (control) 0 else cases.Data.tokenScale(), .mix = cases.Data.mixScale(), .eps = 1e-6 });
            },
            .geglu => unreachable,
        }
        try s.synchronize();
    }
    pub fn baseline(b: *Backend, d: *cases.Data) ![]const u8 {
        _ = b;
        if (d.kind == .lookup) return std.mem.sliceAsBytes(d.expected);
        const words = try d.arena.allocator().alloc(u16, d.expected.len);
        for (words, d.expected) |*v, x| v.* = core.bf16_round.bits(x);
        return std.mem.sliceAsBytes(words);
    }
    pub fn reset(b: *Backend) void {
        b.rig.reset();
    }
    pub fn deinit(b: *Backend) void {
        b.rig.deinit();
    }
    pub fn outputBytes(b: *Backend) ![]const u8 {
        return b.rig.outputBytes();
    }
    pub fn inputBytes(b: *Backend) ![]const u8 {
        return b.rig.inputBytes();
    }
    pub fn intact(b: *Backend) !bool {
        return b.rig.intact();
    }
    pub fn overlap(b: *Backend) bool {
        return b.rig.overlap();
    }
};
const Context = cases.Context(contract, Backend);
pub const Suite = struct {
    a: std.mem.Allocator,
    mod: cuda.Module,
    contexts: [6]Context,
    pub fn create(a: std.mem.Allocator, gpu: @import("check.zig").Gpu, s: cuda.Stream, list: *std.ArrayList(contract.gates.Kernel)) !*Suite {
        const suite = try a.create(Suite);
        errdefer a.destroy(suite);
        suite.a = a;
        suite.mod = try cuda.Module.load(gpu.d, cuda.kernels.gemma4_ple);
        errdefer suite.mod.unload();
        var made: usize = 0;
        errdefer for (suite.contexts[0..made]) |*c| {
            a.free(c.name);
            c.deinit();
        };
        for ([_]cases.Kind{ .lookup, .embed, .inputs }) |kind| for ([_]bool{ false, true }) |control| {
            const name = try std.fmt.allocPrint(a, "cuda Gemma EXLR8 {s} {s}", .{ @tagName(kind), if (control) "control" else "exact" });
            const c = &suite.contexts[made];
            c.* = Context.init(.{ .a = a, .rig = .{ .gpu = gpu, .s = s }, .mod = suite.mod }, kind, name, control);
            made += 1;
            try list.append(a, c.kernel());
        };
        return suite;
    }
    pub fn destroy(s: *Suite) void {
        for (&s.contexts) |*c| {
            s.a.free(c.name);
            c.deinit();
        }
        s.mod.unload();
        s.a.destroy(s);
    }
};
