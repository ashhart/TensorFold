//! Qwen4's TFP6 MoE bridge over the existing Metal command session and E717 A8 projection kernels.
const std = @import("std");
const cfg = @import("config.zig");
const moe = @import("moe_quant.zig");
const binding = @import("metal_tfq6_layout.zig");
const route_contract = @import("metal_experts.zig");
const dispatch = @import("moe_route_dispatch.zig");

const runtime = @import("metal_tfq6_sources.zig");
const source = runtime.source;
const block_source = runtime.block_source;
const group_source = runtime.group_source;
const checks = @import("metal_tfq6_check.zig");
const schedule = @import("metal_tfq6_schedule.zig");
const block_names = [_][]const u8{ "tfq6_block_quant", "tfq6_block_dot", "tfq6_block_gate_up", "tfq6_block_down" };
const block_threads = [block_names.len]usize{ 32, 128, 32, 32 };
const Blocks = extern struct { rows: u32, top: u32, experts: u32, shared: u32, hidden: u32, inter: u32, stage: u32 = 0, tiles: u32 = 0 };
const plan = @import("metal_tfq6_plan.zig");
const slice2_plan = @import("metal_tfq6_slice2_plan.zig");
const slice2 = @import("metal_tfq6_slice2.zig");
const blockBytes = plan.blockBytes;
const block_rows = plan.block_rows;
/// TF_QWEN4_EXPERT_BLOCKS: 1 is on; unset, blank or 0 keeps the batched kernels and q4_route.
pub fn blocksEnabled() !bool {
    return @import("sys").environment.read(bool, "TF_QWEN4_EXPERT_BLOCKS", plan.blocks_default);
}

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
/// The block plan's work buffers before M5 and the check's snapshot: zero unless they will be allocated.
pub fn blockScratch(hidden: usize, inter: usize, rows: usize, tensor_units: bool) !usize {
    const on = try blocksEnabled();
    return plan.switchScratch(hidden, inter, rows, on, on and try checks.enabled(), tensor_units) +
        try slice2_plan.admit(try slice2_plan.enabled(), on, tensor_units, hidden, inter);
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
        rows: u32,
        tight_tiles: bool = schedule.default_on,
        /// The block plan's pipelines and work buffers (quantized rows, their scales, block dots); null on M5 or off.
        blocks: ?[block_names.len]M.Pipeline = null,
        work: ?[3]M.Buffer = null,
        block_rows: usize = 0,
        /// q4_route's result from a whole threadgroup (moe_route_group.metal); null when off or past the chip's limits.
        route_group: ?M.Pipeline = null,
        /// TF_QWEN4_EXPERT_BLOCKS_CHECK: both paths run and their 16-bit words are compared on the device.
        check: ?Check = null,
        waiting: Pending = .none,
        const Slice2 = slice2.State(M);
        pub const FusedRouterWeights = Slice2.RouterWeights;
        pub const MoeWbNorm = Slice2.WbNorm;
        const Pending = union(enum) { none, shared: Waiting, slice2: *Slice2 };
        const Check = checks.Check(M);
        const Waiting = struct { layer: usize, acts: M.Buffer, acts_offset: usize, out: M.Buffer, out_offset: usize };

        pub fn load(a: std.mem.Allocator, io: std.Io, dir: []const u8, g: anytype, rows: usize, budget: usize, problem: *cfg.Problem) !Self {
            try moe.geometry(g.c);
            if (rows == 0 or rows > 128 or g.c.hidden % 128 != 0 or g.c.intermediate % 128 != 0)
                return problem.reject("TFP6 expert launch geometry");
            const device = g.backend.device;
            const on = try blocksEnabled();
            const tight_tiles = try schedule.enabled();
            const s2_on = try slice2_plan.enabled();
            const s2_bytes = try slice2_plan.admit(s2_on, on, device.tensorUnits(), g.c.hidden, g.c.intermediate);
            if (s2_on and g.c.layers > slice2_plan.max_layers) return error.Qwen4Slice2Unsupported;
            // One policy with tfp6Bytes: the block plan with the switch on before M5, its check with both on, any chip.
            const active = plan.runs(on, device.tensorUnits());
            const checking = on and try checks.enabled();
            const scratch = scratchBytes(rows) + plan.switchScratch(g.c.hidden, g.c.intermediate, rows, on, checking, device.tensorUnits()) + s2_bytes;
            if (scratch > budget) return error.Qwen4PathDoesNotFit;
            var remaining = budget - scratch;
            const options = M.CompileOptions.mlx();
            var pipes: [names.len]M.Pipeline = undefined;
            // NAX only with tensor units (M5+); a Metal 4 failure falls back to the batched Metal 3.1 kernels
            var blocks: ?[block_names.len]M.Pipeline = null;
            errdefer if (blocks) |made| for (made) |pipe| pipe.deinit();
            if (!device.tensorUnits() or !naxPipes(device, options, pipes[0..4])) {
                const lib = try M.Library.fromSource(device, if (active) block_source else source, .{ .language = M.types.languageVersion(3, 1) });
                defer lib.deinit();
                try build(device, lib, 0, pipes[0..4], false);
                errdefer for (pipes[0..4]) |pipe| pipe.deinit();
                if (active) blocks = try blockPipes(device, lib);
            }
            errdefer for (pipes[0..4]) |pipe| pipe.deinit();
            const route = try M.Library.fromSource(device, if (on) group_source else @import("limits_sources.zig").moe_source, options);
            defer route.deinit();
            try build(device, route, 4, pipes[4..], false);
            errdefer for (pipes[4..]) |pipe| pipe.deinit();
            var route_group: ?M.Pipeline = null;
            errdefer if (route_group) |pipe| pipe.deinit();
            if (on and moe.experts <= 256) {
                const pipe = try M.Pipeline.init(device, route, "q4_route_group", false);
                if (pipe.maxThreads() >= 1024 and pipe.simdWidth() == 32) route_group = pipe else pipe.deinit();
            }
            var check: ?Check = null;
            errdefer if (check) |*v| v.deinit();
            if (checking) check = try Check.init(g.backend, device, route);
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
            var work: ?[3]M.Buffer = null;
            const few = @min(rows, block_rows);
            if (blocks != null) {
                const sizes = blockBytes(few, g.c.hidden, g.c.intermediate);
                const xq = try g.backend.allocate(sizes[0]);
                errdefer xq.deinit();
                const xsc = try g.backend.allocate(sizes[1]);
                errdefer xsc.deinit();
                work = .{ xq, xsc, try g.backend.allocate(sizes[2]) };
            }
            errdefer if (work) |w| for (w) |b| b.deinit();
            var pending: Pending = .none;
            if (s2_on) {
                if (comptime @hasDecl(M.ComputeEncoder, "dispatchIndirect")) {
                    pending = .{ .slice2 = try Slice2.create(a, g.backend) };
                } else return error.Qwen4Slice2Unsupported;
            }
            return .{ .a = a, .io = io, .tiles = tiles, .slots = slots, .layers = layers, .pipes = pipes, .rows = @intCast(rows), .tight_tiles = tight_tiles and !on, .blocks = blocks, .work = work, .block_rows = few, .route_group = route_group, .check = check, .waiting = pending };
        }

        /// The block plan's pipelines from the Metal 3.1 library; a chip below a kernel's threadgroup is refused.
        fn blockPipes(device: M.Device, lib: M.Library) ![block_names.len]M.Pipeline {
            var made: [block_names.len]M.Pipeline = undefined;
            var n: usize = 0;
            errdefer for (made[0..n]) |pipe| pipe.deinit();
            for (block_names, 0..) |name, i| {
                made[i] = try M.Pipeline.init(device, lib, name, false);
                n += 1;
                if (made[i].maxThreads() < block_threads[i] or made[i].simdWidth() != 32) return error.Qwen4Tfq6ThreadLimit;
            }
            return made;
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
            if (self.waiting == .slice2) self.waiting.slice2.destroy(self.a);
            for (self.layers) |*layer| layer.deinit(self.io);
            self.a.free(self.layers);
            for (self.pipes) |pipe| pipe.deinit();
            if (self.blocks) |made| for (made) |pipe| pipe.deinit();
            if (self.route_group) |pipe| pipe.deinit();
            if (self.check) |*v| v.deinit();
            if (self.work) |w| for (w) |b| b.deinit();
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
            const groups = schedule.gridTiles(tile_count, rows, top, self.tight_tiles);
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
            enc.dispatchGroups(.{ .width = groups, .height = inter / 128 }, .{ .width = 256 });
            enc.barrier();

            enc.setPipeline(self.pipes[3]);
            common(enc, layer);
            enc.setBuffer(layer.descs, layer.offset(.down), 5);
            bind(enc, acts, 6);
            enc.setBuffer(self.tiles, 0, 7);
            enc.setBuffer(self.slots, 0, 8);
            bind(enc, out, 9);
            enc.setBytes(std.mem.asBytes(&down), 10);
            enc.dispatchGroups(.{ .width = groups, .height = hidden / 128 }, .{ .width = 256 });
            enc.barrier();
        }

        fn checked(t: anytype, rows: usize, width: usize, kind: @import("arena.zig").Kind) !u32 {
            try moe.shape(t, rows, width, kind);
            return t.allocatedElements(t.buffer.length());
        }

        /// Both projections of every unit (a row through a routed or the shared expert); one row needs no bucketing.
        fn blockPass(self: *const Self, g: anytype, layer: Layer, rows: usize, hidden: usize, inter: usize, x: anytype, picks: anytype, acts: anytype, expert_out: anytype, late: Waiting) !void {
            const pipes = self.blocks.?;
            const work = self.work.?;
            const units = rows * (moe.top + 1);
            const tiles: usize = if (rows == 1) 0 else @min(routedTiles(rows), rows * moe.top);
            const jobs = if (rows == 1) units else tiles + roundedTiles(rows);
            var p: Blocks = .{ .rows = @intCast(rows), .top = moe.top, .experts = moe.experts, .shared = binding.shared_id, .hidden = @intCast(hidden), .inter = @intCast(inter), .tiles = @intCast(tiles) };
            for ([_]u32{ 0, 1 }) |stage| {
                p.stage = stage;
                const first: binding.Projection = if (stage == 0) .gate else .down;
                const second: binding.Projection = if (stage == 0) .up else .down;
                const projs: usize = if (stage == 0) 2 else 1;
                const k = if (stage == 0) hidden else inter;
                const n = if (stage == 0) inter else hidden;

                const enc = try g.backend.commands.?.encoder();
                enc.setPipeline(pipes[0]);
                enc.setBuffer(layer.sidecar, layer.vectors_offset, 0);
                enc.setBuffer(layer.descs, layer.offset(first), 1);
                enc.setBuffer(layer.descs, layer.offset(second), 2);
                if (stage == 0) {
                    bind(enc, x, 3);
                    bind(enc, x, 4);
                } else {
                    bind(enc, acts, 3);
                    enc.setBuffer(late.acts, late.acts_offset, 4);
                }
                bind(enc, picks, 5);
                enc.setBuffer(work[0], 0, 6);
                enc.setBuffer(work[1], 0, 7);
                enc.setBytes(std.mem.asBytes(&p), 8);
                enc.dispatchGroups(.{ .width = k / 128, .height = units * projs }, .{ .width = 32 });
                enc.barrier();

                enc.setPipeline(pipes[1]);
                enc.setBuffer(layer.sidecar, layer.words_offset, 0);
                enc.setBuffer(layer.descs, layer.offset(first), 1);
                enc.setBuffer(layer.descs, layer.offset(second), 2);
                bind(enc, picks, 3);
                enc.setBuffer(self.tiles, 0, 4);
                enc.setBuffer(self.slots, 0, 5);
                enc.setBuffer(work[0], 0, 6);
                enc.setBuffer(work[2], 0, 7);
                enc.setBytes(std.mem.asBytes(&p), 8);
                enc.dispatchGroups(.{ .width = k / 128, .height = n / 128, .depth = jobs * projs }, .{ .width = 128 });
                enc.barrier();

                enc.setPipeline(pipes[2 + stage]);
                enc.setBuffer(layer.sidecar, layer.scales_offset, 0);
                enc.setBuffer(layer.sidecar, layer.vectors_offset, 1);
                var at: usize = 2;
                enc.setBuffer(layer.descs, layer.offset(first), at);
                at += 1;
                if (stage == 0) {
                    enc.setBuffer(layer.descs, layer.offset(second), at);
                    at += 1;
                }
                bind(enc, picks, at);
                enc.setBuffer(work[2], 0, at + 1);
                enc.setBuffer(work[1], 0, at + 2);
                if (stage == 0) {
                    bind(enc, acts, at + 3);
                    enc.setBuffer(late.acts, late.acts_offset, at + 4);
                } else {
                    bind(enc, expert_out, at + 3);
                    enc.setBuffer(late.out, late.out_offset, at + 4);
                }
                enc.setBytes(std.mem.asBytes(&p), at + 5);
                enc.dispatchGroups(.{ .width = n / 128, .height = units }, .{ .width = 32 });
                enc.barrier();
            }
        }

        pub fn shared(self: *Self, g: anytype, layer: usize, x: anytype, acts: anytype, out: anytype) !void {
            const rows = x.rows;
            const hidden = g.c.hidden;
            const inter = g.c.intermediate;
            if (rows > self.rows or layer >= self.layers.len) return error.Qwen4RouterShape;
            _ = try checked(x, rows, hidden, .bf16);
            _ = try checked(acts, rows, inter, .bf16);
            _ = try checked(out, rows, hidden, .bf16);
            var restore: ?*Slice2 = null;
            defer if (restore) |state| {
                self.waiting = .{ .slice2 = state };
            };
            if (self.waiting == .slice2) {
                const state = self.waiting.slice2;
                if (slice2_plan.serves(rows)) {
                    state.pending = .{ .layer = layer, .rows = rows, .out = out.buffer, .offset = out.offset, .x = x.buffer, .x_offset = x.offset };
                    return;
                }
                state.pending = null;
                self.waiting = .none;
                restore = state;
            }
            self.waiting = .none;
            if (self.blocks != null and rows <= self.block_rows) {
                // The routed pass of this layer runs the shared expert beside its picks (forward follows at once).
                self.waiting = .{ .shared = .{ .layer = layer, .acts = acts.buffer, .acts_offset = acts.offset, .out = out.buffer, .out_offset = out.offset } };
                if (self.check == null) return;
            }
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

        pub fn forward(self: *Self, g: anytype, layer: usize, x: anytype, logits: anytype, shared_gate: anytype, shared_out: anytype, picks: anytype, w: anytype, acts: anytype, expert_out: anytype, y: anytype) !void {
            _ = try self.forwardImpl(g, layer, null, null, x, logits, shared_gate, shared_out, picks, w, acts, expert_out, y, true);
        }

        pub fn canFuseRouter(self: *const Self, rows: usize) bool {
            return self.waiting == .slice2 and slice2_plan.serves(rows) and rows <= self.rows;
        }

        pub fn forwardNoMix(self: *Self, g: anytype, layer: usize, x: anytype, logits: anytype, shared_gate: anytype, shared_out: anytype, picks: anytype, w: anytype, acts: anytype, expert_out: anytype, y: anytype) !void {
            _ = try self.forwardImpl(g, layer, null, null, x, logits, shared_gate, shared_out, picks, w, acts, expert_out, y, false);
        }

        /// Opt-in fused router. Router weights are contiguous BF16 [256,2048] and [1,2048].
        pub fn forwardWithRouter(self: *Self, g: anytype, layer: usize, rw: FusedRouterWeights, x: anytype, logits: anytype, shared_gate: anytype, shared_out: anytype, picks: anytype, w: anytype, acts: anytype, expert_out: anytype, y: anytype, run_mix: bool) !void {
            _ = try self.forwardImpl(g, layer, rw, null, x, logits, shared_gate, shared_out, picks, w, acts, expert_out, y, run_mix);
        }

        /// Consumes cleared ss_cur counters; emits unscaled normalized output and clears 32 ss_next counters.
        pub fn forwardWithRouterWbNorm(self: *Self, g: anytype, layer: usize, rw: FusedRouterWeights, x: anytype, logits: anytype, shared_gate: anytype, shared_out: anytype, picks: anytype, w: anytype, acts: anytype, expert_out: anytype, y: anytype, wb: MoeWbNorm) !bool {
            return self.forwardImpl(g, layer, rw, if (x.rows <= 8) wb else null, x, logits, shared_gate, shared_out, picks, w, acts, expert_out, y, false);
        }

        fn forwardImpl(self: *Self, g: anytype, layer: usize, rw: ?FusedRouterWeights, wb: ?MoeWbNorm, x: anytype, logits: anytype, shared_gate: anytype, shared_out: anytype, picks: anytype, w: anytype, acts: anytype, expert_out: anytype, y: anytype, run_mix: bool) !bool {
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
            var restore: ?*Slice2 = null;
            defer if (restore) |state| {
                self.waiting = .{ .slice2 = state };
            };
            if (self.waiting == .slice2) {
                const state = self.waiting.slice2;
                if (comptime @hasDecl(M.ComputeEncoder, "dispatchIndirect")) {
                    if (slice2_plan.serves(rows)) {
                        const fused = try state.run(g, layer, self.layers[layer], self.pipes[4], route, rw, wb, x, logits, shared_gate, shared_out, picks, w, expert_out);
                        if (run_mix and !fused) self.mixed(try g.backend.commands.?.encoder(), mix, hidden, rows, expert_out, w, shared_out, shared_gate, y);
                        return fused;
                    }
                }
                if (rw != null or wb != null) return error.Qwen4Slice2Unsupported;
                state.pending = null;
                self.waiting = .none;
                restore = state;
            }
            if (rw != null or wb != null) return error.Qwen4Slice2Unsupported;
            const enc = try g.backend.commands.?.encoder();
            var route_kept = false;
            if (self.check) |*v| if (layer == 0) v.report();
            if (self.route_group == null or self.check != null) {
                enc.setPipeline(self.pipes[4]);
                inline for (.{ logits, picks, w }, 0..) |t, i| bind(enc, t, i);
                enc.setBytes(std.mem.asBytes(&route), 3);
                const route_grid = dispatch.routeGrid(rows);
                const route_threads = dispatch.routeThreads();
                enc.dispatchThreads(.{ .width = route_grid.width, .height = route_grid.height, .depth = route_grid.depth }, .{ .width = route_threads.width, .height = route_threads.height, .depth = route_threads.depth });
                enc.barrier();
                if (self.route_group != null) route_kept = self.check.?.keep(enc, picks.buffer, picks.offset, rows * moe.top * 4, .picks) and
                    self.check.?.keep(enc, w.buffer, w.offset, rows * moe.top * 2, .weights);
            }
            if (self.route_group) |pipe| {
                enc.setPipeline(pipe);
                inline for (.{ logits, picks, w }, 0..) |t, i| bind(enc, t, i);
                enc.setBytes(std.mem.asBytes(&route), 3);
                enc.dispatchGroups(.{ .width = rows }, .{ .width = 1024 });
                enc.barrier();
                if (route_kept) {
                    self.check.?.compare(enc, picks.buffer, picks.offset, rows * moe.top * 4, .picks);
                    self.check.?.compare(enc, w.buffer, w.offset, rows * moe.top * 2, .weights);
                }
            }

            // A pass the shared expert was put off for must be this layer's, with the tensor it would have written.
            const late: ?Waiting = switch (self.waiting) {
                .shared => |v| if (v.layer == layer and rows <= self.block_rows and v.out_offset == shared_out.offset) v else return error.Qwen4RouterShape,
                else => null,
            };
            self.waiting = .none;
            const check = late != null and self.check != null;
            if (late == null or check or rows > 1) {
                enc.setPipeline(self.pipes[0]);
                const bucket: Bucket = .{ .rows = route.rows, .top_k = route.top, .experts = route.width };
                bind(enc, picks, 0);
                enc.setBuffer(self.tiles, 0, 1);
                enc.setBuffer(self.slots, 0, 2);
                enc.setBytes(std.mem.asBytes(&bucket), 3);
                enc.dispatchGroups(.{ .width = 1 }, .{ .width = 256 });
                enc.barrier();
            }
            if (late == null or check) self.projects(enc, self.layers[layer], routedTiles(rows), rows, moe.top, hidden, inter, x, acts, expert_out);
            var kept = false;
            if (check) {
                self.mixed(enc, mix, hidden, rows, expert_out, w, shared_out, shared_gate, y);
                const f = &self.check.?;
                kept = f.keep(enc, shared_out.buffer, shared_out.offset, rows * hidden * 2, .shared) and
                    f.keep(enc, expert_out.buffer, expert_out.offset, rows * moe.top * hidden * 2, .routed) and
                    f.keep(enc, y.buffer, y.offset, rows * hidden * 2, .mix);
            }
            if (late) |v| try self.blockPass(g, self.layers[layer], rows, hidden, inter, x, picks, acts, expert_out, v);
            if (run_mix) self.mixed(try g.backend.commands.?.encoder(), mix, hidden, rows, expert_out, w, shared_out, shared_gate, y);
            if (kept) {
                const f = &self.check.?;
                const e = try g.backend.commands.?.encoder();
                f.compare(e, shared_out.buffer, shared_out.offset, rows * hidden * 2, .shared);
                f.compare(e, expert_out.buffer, expert_out.offset, rows * moe.top * hidden * 2, .routed);
                f.compare(e, y.buffer, y.offset, rows * hidden * 2, .mix);
            }
            return false;
        }

        fn mixed(self: *const Self, enc: M.ComputeEncoder, mix: route_contract.Mix, hidden: usize, rows: usize, expert_out: anytype, w: anytype, shared_out: anytype, shared_gate: anytype, y: anytype) void {
            enc.setPipeline(self.pipes[5]);
            inline for (.{ expert_out, w, shared_out, shared_gate, y }, 0..) |t, i| bind(enc, t, i);
            enc.setBytes(std.mem.asBytes(&mix), 5);
            const mix_grid = dispatch.mixGrid(hidden, rows);
            const mix_threads = dispatch.mixThreads();
            enc.dispatchThreads(.{ .width = mix_grid.width, .height = mix_grid.height, .depth = mix_grid.depth }, .{ .width = mix_threads.width, .height = mix_threads.height, .depth = mix_threads.depth });
            enc.barrier();
        }

        pub fn forwardRoutedOnly(self: *Self, g: anytype, layer: usize, x: anytype, picks: anytype, w: anytype, acts: anytype, expert_out: anytype, y: anytype) !void {
            const rows = x.rows;
            const hidden = g.c.hidden;
            const inter = g.c.intermediate;
            if (rows == 0 or rows > self.rows or layer >= self.layers.len) return error.Qwen4RouterShape;
            _ = try checked(x, rows, hidden, .bf16);
            _ = try checked(picks, rows, moe.top, .i32);
            _ = try checked(w, rows, moe.top, .bf16);
            _ = try checked(acts, rows, moe.top * inter, .bf16);
            _ = try checked(expert_out, rows, moe.top * hidden, .bf16);
            _ = try checked(y, rows, hidden, .bf16);
            var restore: ?*Slice2 = null;
            defer if (restore) |state| {
                self.waiting = .{ .slice2 = state };
            };
            if (self.waiting == .slice2) {
                const state = self.waiting.slice2;
                state.pending = null;
                self.waiting = .none;
                restore = state;
            }
            self.waiting = .none;
            const enc = try g.backend.commands.?.encoder();
            enc.setPipeline(self.pipes[0]);
            const bucket: Bucket = .{ .rows = @intCast(rows), .top_k = moe.top, .experts = moe.experts };
            bind(enc, picks, 0);
            enc.setBuffer(self.tiles, 0, 1);
            enc.setBuffer(self.slots, 0, 2);
            enc.setBytes(std.mem.asBytes(&bucket), 3);
            enc.dispatchGroups(.{ .width = 1 }, .{ .width = 256 });
            enc.barrier();
            self.projects(enc, self.layers[layer], routedTiles(rows), rows, moe.top, hidden, inter, x, acts, expert_out);
            try @import("metal_gpu_hc_cascade.zig").encodeRoutedMix(g, rows, hidden, moe.top, expert_out, w, y, false);
        }
    };
}
