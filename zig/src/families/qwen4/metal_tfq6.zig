//! Qwen4's TFP6 MoE bridge over the existing Metal command session and E717 A8 projection kernels.
const std = @import("std");
const cfg = @import("config.zig");
const moe = @import("moe_quant.zig");
const binding = @import("metal_tfq6_layout.zig");
const route_contract = @import("metal_experts.zig");
const dispatch = @import("moe_route_dispatch.zig");

const sources = "../../../kernels/metal/tfq6/";
const source = @embedFile(sources ++ "tfq6.metal") ++
    @embedFile(sources ++ "tfq6_part1.metal") ++
    @embedFile(sources ++ "tfq6_part2.metal") ++
    @embedFile(sources ++ "tfq6_part3.metal") ++
    @embedFile(sources ++ "tfq6_part4.metal") ++
    "\n" ++ @embedFile("metal_tfq6_shared.metal");

const tile_rows = 16;
const Tile = extern struct { expert: u32, offset: u32, count: u32, reserved: u32 };
const Bucket = extern struct { rows: u32, top_k: u32, experts: u32, tile_bm: u32 = tile_rows };
const Params = extern struct {
    rows: u32,
    top_k: u32,
    n: u32,
    k: u32,
    orig_n: u32,
    orig_k: u32,
    add_res: u32 = 0,
    eps: f32 = 0,
};

comptime {
    if (@sizeOf(Tile) != 16 or @sizeOf(Bucket) != 16 or @sizeOf(Params) != 32)
        @compileError("Metal TFP6 launch ABI changed");
}

fn roundedTiles(rows: usize) usize {
    return (rows + tile_rows - 1) / tile_rows;
}
fn routedTiles(rows: usize) usize {
    return roundedTiles(rows * moe.top) + moe.experts;
}
pub fn scratchBytes(rows: usize) usize {
    return routedTiles(rows) * @sizeOf(Tile) + rows * moe.top * @sizeOf(u32);
}

pub fn hasFirst(a: std.mem.Allocator, io: std.Io, dir: []const u8) bool {
    const file = std.fs.path.join(a, &.{ dir, "moe_L00.tffp6" }) catch return false;
    defer a.free(file);
    std.Io.Dir.cwd().access(io, file, .{}) catch return false;
    return true;
}

pub fn matches(a: std.mem.Allocator, io: std.Io, dir: []const u8, tag: []const u8) bool {
    if (!std.mem.eql(u8, tag, "qwen4_exp")) return false;
    if (!hasFirst(a, io, dir)) return false;
    const file = std.fs.path.join(a, &.{ dir, "config.json" }) catch return false;
    defer a.free(file);
    const text = std.Io.Dir.cwd().readFileAlloc(io, file, a, .limited(1 << 20)) catch return false;
    defer a.free(text);
    var problem: cfg.Problem = .{};
    var c = cfg.parse(a, text, &problem) catch return false;
    defer c.deinit();
    return c.experts == moe.experts and c.top_k == moe.top;
}

pub fn Experts(comptime M: type) type {
    const Layer = binding.Layer(M);
    return struct {
        const Self = @This();
        const names = [_][]const u8{
            "tfq6_moe_bucket_tokens", "q4_tfq6_shared_tiles", "tfq6_moe_gu_swiglu_batched_a8", "tfq6_moe_down_batched_a8_bf16", "q4_route", "q4_mix",
        };
        a: std.mem.Allocator,
        io: std.Io,
        tiles: M.Buffer,
        slots: M.Buffer,
        layers: []Layer,
        pipes: [names.len]M.Pipeline,
        rows: usize,

        pub fn load(a: std.mem.Allocator, io: std.Io, dir: []const u8, g: anytype, rows: usize, budget: usize, problem: *cfg.Problem) !Self {
            try moe.geometry(g.c);
            if (rows == 0 or rows > 128 or g.c.hidden % 128 != 0 or g.c.intermediate % 128 != 0)
                return problem.reject("TFP6 expert launch geometry");
            const scratch = scratchBytes(rows);
            if (scratch > budget) return error.Qwen4PathDoesNotFit;
            var remaining = budget - scratch;
            const device = g.backend.device;
            const options = M.CompileOptions.mlx();
            var pipes: [names.len]M.Pipeline = undefined;
            // NAX only with tensor units (M5+), as every NAX caller; any Metal 4 failure falls back to Metal 3.1
            if (!device.tensorUnits() or !naxPipes(device, options, pipes[0..4])) {
                const lib = try M.Library.fromSource(device, source, .{ .language = M.types.languageVersion(3, 1) });
                defer lib.deinit();
                try build(device, lib, 0, pipes[0..4], false);
            }
            errdefer for (pipes[0..4]) |pipe| pipe.deinit();
            const route = try M.Library.fromSource(device, @import("limits_sources.zig").moe_source, options);
            defer route.deinit();
            try build(device, route, 4, pipes[4..], false);
            errdefer for (pipes[4..]) |pipe| pipe.deinit();
            const tiles = try g.backend.allocate(routedTiles(rows) * @sizeOf(Tile));
            errdefer tiles.deinit();
            const slots = try g.backend.allocate(rows * moe.top * @sizeOf(u32));
            errdefer slots.deinit();
            const layers = try a.alloc(Layer, g.c.layers);
            errdefer a.free(layers);
            var n: usize = 0;
            errdefer for (layers[0..n]) |*layer| layer.deinit(io);
            for (layers, 0..) |*layer, i| {
                layer.* = try Layer.load(a, io, g.backend, dir, i, g.c, remaining, problem);
                n += 1;
                remaining -= layer.residentBytes();
            }
            return .{ .a = a, .io = io, .tiles = tiles, .slots = slots, .layers = layers, .pipes = pipes, .rows = rows };
        }

        /// The Metal 4 library's TFP6 pipelines, or false with none left alive when its compile or a pipeline fails.
        fn naxPipes(device: M.Device, options: M.CompileOptions, out: []M.Pipeline) bool {
            const lib = M.Library.fromSourceNoLog(device, source, options) catch return false;
            defer lib.deinit();
            build(device, lib, 0, out, true) catch return false;
            return true;
        }

        /// Pipelines `names[first..][0..out.len]` from `lib`; on an error none of them is left alive.
        fn build(device: M.Device, lib: M.Library, first: usize, out: []M.Pipeline, optional: bool) !void {
            const threads = [names.len]usize{ 256, 64, 256, 256, dispatch.routeThreads().width, dispatch.mixThreads().width };
            var made: usize = 0;
            errdefer for (out[0..made]) |pipe| pipe.deinit();
            for (out, first..) |*pipe, i| {
                pipe.* = if (optional) try M.Pipeline.initOptional(device, lib, names[i], false) else try M.Pipeline.init(device, lib, names[i], false);
                made += 1;
                if (pipe.maxThreads() < threads[i] or pipe.simdWidth() != 32) return error.Qwen4Tfq6ThreadLimit;
            }
        }

        pub fn deinit(self: *Self) void {
            for (self.layers) |*layer| layer.deinit(self.io);
            self.a.free(self.layers);
            for (self.pipes) |pipe| pipe.deinit();
            self.slots.deinit();
            self.tiles.deinit();
        }

        fn common(enc: M.ComputeEncoder, layer: Layer) void {
            enc.setBuffer(layer.sidecar, layer.words_offset, 0);
            enc.setBuffer(layer.sidecar, layer.scales_offset, 1);
            enc.setBuffer(layer.sidecar, layer.vectors_offset, 2);
            // Layout validation rules out row-block mixed rates before binding.
            enc.setBuffer(layer.sidecar, 0, 3);
            enc.setBuffer(layer.sidecar, 0, 4);
        }

        fn bind(enc: M.ComputeEncoder, tensor: anytype, index: usize) void {
            enc.setBuffer(tensor.buffer, tensor.offset, index);
        }

        fn projects(self: *const Self, enc: M.ComputeEncoder, layer: Layer, tile_count: usize, rows: usize, top: usize, hidden: usize, inter: usize, x: anytype, acts: anytype, out: anytype) void {
            const gate: Params = .{ .rows = @intCast(rows), .top_k = @intCast(top), .n = @intCast(inter), .k = @intCast(hidden), .orig_n = @intCast(inter), .orig_k = @intCast(hidden) };
            const down: Params = .{ .rows = gate.rows, .top_k = gate.top_k, .n = gate.k, .k = gate.n, .orig_n = gate.orig_k, .orig_k = gate.orig_n };

            enc.setPipeline(self.pipes[2]);
            common(enc, layer);
            enc.setBuffer(layer.descs, layer.offset(.gate), 5);
            enc.setBuffer(layer.descs, layer.offset(.up), 6);
            bind(enc, x, 7);
            enc.setBuffer(self.tiles, 0, 8);
            enc.setBuffer(self.slots, 0, 9);
            bind(enc, acts, 10);
            enc.setBytes(std.mem.asBytes(&gate), 11);
            enc.dispatchGroups(.{ .width = tile_count, .height = inter / 128 }, .{ .width = 256 });
            enc.barrier();

            enc.setPipeline(self.pipes[3]);
            common(enc, layer);
            enc.setBuffer(layer.descs, layer.offset(.down), 5);
            bind(enc, acts, 6);
            enc.setBuffer(self.tiles, 0, 7);
            enc.setBuffer(self.slots, 0, 8);
            bind(enc, out, 9);
            enc.setBytes(std.mem.asBytes(&down), 10);
            enc.dispatchGroups(.{ .width = tile_count, .height = hidden / 128 }, .{ .width = 256 });
            enc.barrier();
        }

        fn checked(t: anytype, rows: usize, width: usize, kind: @import("arena.zig").Kind) !u32 {
            try moe.shape(t, rows, width, kind);
            return t.allocatedElements(t.buffer.length());
        }

        pub fn shared(self: *const Self, g: anytype, layer: usize, x: anytype, acts: anytype, out: anytype) !void {
            const rows = x.rows;
            const hidden = g.c.hidden;
            const inter = g.c.intermediate;
            if (rows > self.rows or layer >= self.layers.len) return error.Qwen4RouterShape;
            _ = try checked(x, rows, hidden, .bf16);
            _ = try checked(acts, rows, inter, .bf16);
            _ = try checked(out, rows, hidden, .bf16);
            const params: Bucket = .{ .rows = @intCast(rows), .top_k = 1, .experts = moe.experts + 1 };
            const enc = try g.backend.commands.?.encoder();
            enc.setPipeline(self.pipes[1]);
            enc.setBuffer(self.tiles, 0, 0);
            enc.setBuffer(self.slots, 0, 1);
            enc.setBytes(std.mem.asBytes(&params), 2);
            enc.dispatchThreads(.{ .width = rows }, .{ .width = 64 });
            enc.barrier();
            self.projects(enc, self.layers[layer], roundedTiles(rows), rows, 1, hidden, inter, x, acts, out);
        }

        pub fn forward(self: *const Self, g: anytype, layer: usize, x: anytype, logits: anytype, shared_gate: anytype, shared_out: anytype, picks: anytype, w: anytype, acts: anytype, expert_out: anytype, y: anytype) !void {
            const rows = x.rows;
            const hidden = g.c.hidden;
            const inter = g.c.intermediate;
            if (rows > self.rows or layer >= self.layers.len) return error.Qwen4RouterShape;
            _ = try checked(x, rows, hidden, .bf16);
            _ = try checked(acts, rows, moe.top * inter, .bf16);
            const route: route_contract.Route = .{
                .width = moe.experts,
                .top = moe.top,
                .rows = @intCast(rows),
                .logits = try checked(logits, rows, moe.experts, .bf16),
                .picks = try checked(picks, rows, moe.top, .i32),
                .weights = try checked(w, rows, moe.top, .bf16),
            };
            const mix: route_contract.Mix = .{
                .width = @intCast(hidden),
                .rows = route.rows,
                .experts = try checked(expert_out, rows, moe.top * hidden, .bf16),
                .weights = route.weights,
                .shared = try checked(shared_out, rows, hidden, .bf16),
                .gate = try checked(shared_gate, rows, 1, .bf16),
                .out = try checked(y, rows, hidden, .bf16),
            };
            const enc = try g.backend.commands.?.encoder();
            enc.setPipeline(self.pipes[4]);
            inline for (.{ logits, picks, w }, 0..) |t, i| bind(enc, t, i);
            enc.setBytes(std.mem.asBytes(&route), 3);
            const route_grid = dispatch.routeGrid(rows);
            const route_threads = dispatch.routeThreads();
            enc.dispatchThreads(.{ .width = route_grid.width, .height = route_grid.height, .depth = route_grid.depth }, .{ .width = route_threads.width, .height = route_threads.height, .depth = route_threads.depth });
            enc.barrier();

            enc.setPipeline(self.pipes[0]);
            const bucket: Bucket = .{ .rows = route.rows, .top_k = route.top, .experts = route.width };
            bind(enc, picks, 0);
            enc.setBuffer(self.tiles, 0, 1);
            enc.setBuffer(self.slots, 0, 2);
            enc.setBytes(std.mem.asBytes(&bucket), 3);
            enc.dispatchGroups(.{ .width = 1 }, .{ .width = 256 });
            enc.barrier();
            self.projects(enc, self.layers[layer], routedTiles(rows), rows, moe.top, hidden, inter, x, acts, expert_out);

            enc.setPipeline(self.pipes[5]);
            inline for (.{ expert_out, w, shared_out, shared_gate, y }, 0..) |t, i| bind(enc, t, i);
            enc.setBytes(std.mem.asBytes(&mix), 5);
            const mix_grid = dispatch.mixGrid(hidden, rows);
            const mix_threads = dispatch.mixThreads();
            enc.dispatchThreads(.{ .width = mix_grid.width, .height = mix_grid.height, .depth = mix_grid.depth }, .{ .width = mix_threads.width, .height = mix_threads.height, .depth = mix_threads.depth });
            enc.barrier();
        }
    };
}
