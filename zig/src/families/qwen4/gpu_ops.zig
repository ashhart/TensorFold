const std = @import("std");
const graph = @import("hybrid_graph");
const cfg = @import("config.zig");
const arena_ = @import("arena.zig");
const hcn_ops = @import("gpu_ops_hc.zig");
const Profile = @import("profile.zig").Profile;
const Group = @import("profile.zig").Group;
pub fn Ops(comptime G: type) type {
    const B = G.Storage;
    const has_clef = @hasDecl(G, "has_clef") and G.has_clef;
    const Model = @import("model.zig").Model(B);
    const Scratch = arena_.Arena(B);
    return struct {
        const Self = @This();
        pub const Tensor = Scratch.Tensor;
        pub const EmbedPatch = struct { dst_row: usize, src: B.Buffer, src_row: usize, count: usize };
        pub const FusedArgmax = struct { out_buffer: B.Buffer, out_offset: usize };
        gpu: *G,
        model: *Model,
        scratch: *Scratch,
        host: std.mem.Allocator,
        problem: *cfg.Problem,
        share_min_rows: usize = 1,
        ane: ?AnePending = null,
        hidden: ?Tensor = null,
        layer_mark: usize = 0,
        head_rows: arena_.HeadRows = .all,
        embed_patches: []const EmbedPatch = &.{},
        trace: ?@import("node_trace.zig").Sink(B) = null,
        trace_layer: ?usize = null,
        trace_scope: []const u8 = "",
        profile: ?*Profile = null,
        part: Group = .hc_attention,
        boundary: graph.Boundary = .attention,
        taps: ?Taps = null,
        finished: usize = 0,
        pre_normed: bool = false,
        prompt_normed: ?Tensor = null,
        keep_final_residual: bool = false,
        need_final_hidden: bool = false,
        fused_argmax: ?FusedArgmax = null,
        pub const Taps = struct { readout: bool = false, ptr: *anyopaque, layers: []const u32, keep: *const fn (*anyopaque, usize, Tensor) anyerror!void };
        fn note(o: *Self, layer: ?usize, scope: []const u8, node: []const u8, x: Tensor) !void {
            const sink = o.trace orelse return;
            var buffer: [192]u8 = undefined;
            try sink.tensor(try @import("node_trace.zig").label(&buffer, layer, scope, node), x);
        }
        pub fn at(o: *Self, group: Group) !void {
            if (comptime !@hasDecl(G, "profileCut")) return;
            if (o.profile) |p| try p.enter(o.gpu, group);
        }
        pub fn take(o: *Self, rows: usize, width: usize) !Tensor {
            return o.scratch.take(rows, width, .bf16);
        }
        const AnePending = struct { pair: [2]u64, columns: usize, layer: usize };
        fn projectTail(o: *Self, matrix: Model.Matrix, skip: usize, x: Tensor) !Tensor {
            if (x.width != matrix.params.k or x.kind != .bf16) return error.Qwen4ProjectionShape;
            const y = try o.take(x.rows, @as(usize, @intCast(matrix.params.n)) - skip);
            try o.gpu.projectTail(matrix, skip, x, y);
            return y;
        }
        pub fn projectTwo(o: *Self, a: Model.Matrix, b: Model.Matrix, x: Tensor) ![2]Tensor {
            if (comptime @hasDecl(G, "projectPair")) {
                const utq_active = comptime (@hasField(G, "utq") and @hasDecl(G, "UtqWeights") and G.UtqWeights != void);
                const utq_pair = utq_active and o.gpu.utq != null and o.gpu.utq.?.in_verify and
                    a.params.format == .bf16 and b.params.format == .bf16 and !a.isUtq() and !b.isUtq() and
                    !a.isFitq() and !b.isFitq() and a.exl3_halves == 0 and b.exl3_halves == 0;
                const exl3_pair = a.exl3_halves != 0 and b.exl3_halves != 0 and x.rows <= 16;
                const most: usize = if (@hasDecl(G, "projection_rows")) G.projection_rows else x.rows;
                const dense_pair = (comptime G.kind == .metal) and a.exl3_halves == 0 and b.exl3_halves == 0 and x.rows <= most;
                if ((dense_pair or utq_pair or (exl3_pair and x.rows <= most)) and o.trace == null and x.rows != 0 and x.kind == .bf16 and x.width == a.params.k and x.width == b.params.k) {
                    const mark = o.scratch.used;
                    const ya, const yb = .{ try o.take(x.rows, @intCast(a.params.n)), try o.take(x.rows, @intCast(b.params.n)) };
                    if (try o.gpu.projectPair(a, b, x, ya, yb)) return .{ ya, yb };
                    try o.scratch.rewind(mark);
                }
            }
            o.shareInput(true);
            defer o.shareInput(false);
            return .{ try o.project(a, x), try o.project(b, x) };
        }
        /// UTQ matrices that share signs rotate one input once while nothing else writes it.
        fn shareInput(o: *Self, on: bool) void {
            if (comptime @hasField(G, "utq") and @hasDecl(G, "UtqWeights") and G.UtqWeights != void) {
                if (comptime @hasDecl(G.UtqWeights, "shareInput")) if (o.gpu.utq) |*u| u.shareInput(on);
            }
        }
        pub fn projectInto(o: *Self, matrix: Model.Matrix, x: Tensor, y: Tensor) !void {
            if (comptime has_clef) if (o.gpu.clef) |*k| return k.linear(try o.gpu.encoder(), matrix, x, y, 0);
            return o.gpu.project(matrix, x, y);
        }
        pub fn project(o: *Self, matrix: Model.Matrix, x: Tensor) !Tensor {
            if (x.rows == 0 or x.width != matrix.params.k or x.kind != .bf16) return o.refuse(matrix, x);
            const y = try o.take(x.rows, @intCast(matrix.params.n));
            const wide_prompt = if (comptime G.kind == .cuda and @hasField(G, "prompt_active")) o.gpu.prompt_active else false;
            const most: usize = if (wide_prompt) x.rows else if (@hasDecl(G, "projection_rows")) G.projection_rows else x.rows;
            const wide_utq = @hasDecl(G, "UtqWeights") and G.kind == .cuda and G.UtqWeights != void and (matrix.isUtq() or (o.gpu.utq != null and !o.gpu.utq.?.in_verify and matrix.params.format == .bf16));
            if (x.rows <= most or wide_utq) {
                try o.projectInto(matrix, x, y);
                return y;
            }
            var from: usize = 0;
            while (from < x.rows) : (from += most) {
                const rows = @min(most, x.rows - from);
                try o.projectInto(matrix, try x.subRows(from, rows), try y.subRows(from, rows));
            }
            return y;
        }
        fn refuse(o: *Self, matrix: Model.Matrix, x: Tensor) error{Qwen4ProjectionShape} {
            var w: std.Io.Writer = .fixed(&o.problem.bytes);
            w.print("projection of {d} rows x {d} ({s}) into weight {d}x{d}", .{ x.rows, x.width, @tagName(x.kind), matrix.params.n, matrix.params.k }) catch {};
            o.problem.len = w.end;
            std.log.warn("Qwen4: refused a {s}", .{o.problem.name()});
            return error.Qwen4ProjectionShape;
        }
        pub fn embed(o: *Self, tokens: []const u32, hidden: usize, streams: usize) !Tensor {
            try o.at(.embed);
            const h = try o.take(tokens.len, hidden * streams);
            try @import("gpu_embed.zig").fill(G, o, tokens, hidden, streams, h);
            try o.note(null, "", "embed", h);
            const residual = if (comptime has_clef) blk: {
                const k = if (o.gpu.clef) |*v| v else break :blk h;
                if (o.taps != null or o.trace != null or o.head_rows != .none) return error.Clef2NeedsDecisionRows;
                const carry = try o.scratch.take(h.rows, h.width, .f32);
                try k.expand(try o.gpu.encoder(), h, carry);
                break :blk carry;
            } else h;
            o.hidden = residual;
            o.layer_mark = o.scratch.used;
            return residual;
        }
        fn hc(o: *Self, layer: usize, b: graph.Boundary) *const Model.Hc {
            return switch (b) {
                .readout => &o.model.readout,
                .attention => &o.model.layers[layer].attention,
                .mlp => &o.model.layers[layer].mlp,
            };
        }
        fn beginHc(o: *Self, b: graph.Boundary) !void {
            o.part = switch (b) {
                .attention => .hc_attention,
                .mlp => .hc_mlp,
                .readout => .readout,
            };
            try o.at(o.part);
            o.boundary = b;
        }
        pub fn hcNorm(o: *Self, layer: usize, b: graph.Boundary, h: Tensor, hidden: usize, eps: f32) !Tensor {
            if (hidden != o.model.c.hidden or h.width != o.model.c.wide()) return error.Qwen4HcGeometry;
            try o.beginHc(b);
            if (o.pre_normed) {
                o.pre_normed = false;
                if (comptime @hasDecl(G, "takePreNormed")) {
                    o.trace_layer = if (b == .readout) null else layer;
                    o.trace_scope = @import("node_trace.zig").hcScope(b);
                    if (o.prompt_normed) |ready| {
                        o.prompt_normed = null;
                        return ready;
                    }
                    return o.gpu.takePreNormed(h.rows);
                }
            }
            const sums = try o.scratch.take(h.rows, h.width / 256, .f32);
            const out = try o.take(h.rows, h.width);
            try o.gpu.hcNorm(o.hc(layer, b).norm, h, sums, out, eps);
            o.trace_layer = if (b == .readout) null else layer;
            o.trace_scope = @import("node_trace.zig").hcScope(b);
            try o.note(o.trace_layer, o.trace_scope, "sums", sums);
            try o.note(o.trace_layer, o.trace_scope, "norm", out);
            if (b == .readout) if (o.taps) |taps| {
                if (taps.readout) try taps.keep(taps.ptr, taps.layers.len, out);
            };
            return out;
        }
        pub fn hcProject(o: *Self, layer: usize, b: graph.Boundary, p: graph.Projection, x: Tensor) !Tensor {
            const h = o.hc(layer, b);
            const out = try o.project(switch (p) {
                .down => h.down,
                .up => h.up,
                .inject => h.inject orelse return error.Qwen4InjectionMissing,
                else => return error.Qwen4ProjectionRole,
            }, x);
            try o.note(if (b == .readout) null else layer, @import("node_trace.zig").hcScope(b), if (p == .inject) "raw_inject" else @tagName(p), out);
            return out;
        }
        pub fn hcActivate(o: *Self, x: Tensor, streams: usize) !Tensor {
            return o.activate(x, streams, false);
        }
        pub fn hcInjection(o: *Self, x: Tensor, streams: usize) !Tensor {
            return o.activate(x, streams, true);
        }
        fn activate(o: *Self, x: Tensor, streams: usize, injection: bool) !Tensor {
            if (streams != o.model.c.streams) return error.Qwen4HcGeometry;
            const out = try o.take(x.rows, x.width);
            try o.gpu.hcActivation(x, out, streams, injection);
            try o.note(o.trace_layer, o.trace_scope, if (injection) "injection" else "low", out);
            return out;
        }
        pub fn hcDownAct(o: *Self, layer: usize, b: graph.Boundary, normed: Tensor, streams: usize) !?Tensor {
            return hcn_ops.downAct(o, o.hc(layer, b), normed, streams);
        }
        pub fn hcDownInject(o: *Self, layer: usize, b: graph.Boundary, normed: Tensor, streams: usize) !?struct { low: Tensor, injection: Tensor } {
            const pair = (try hcn_ops.downInject(o, o.hc(layer, b), normed, streams)) orelse return null;
            return .{ .low = pair[0], .injection = pair[1] };
        }
        pub fn hcUpMix(o: *Self, layer: usize, b: graph.Boundary, low: Tensor, normed: Tensor, streams: usize) !?Tensor {
            const mixed = (try hcn_ops.upMix(o, o.hc(layer, b), low, normed, streams)) orelse return null;
            return try o.finishMix(mixed);
        }
        pub fn hcMix(o: *Self, up: Tensor, normed: Tensor, streams: usize) !Tensor {
            if (streams != o.model.c.streams or up.rows != normed.rows or up.width != normed.width) return error.Qwen4HcGeometry;
            const out = try o.take(up.rows, o.model.c.hidden);
            const sums = try o.scratch.take(up.rows, o.model.c.hidden / 32, .f32);
            try o.gpu.hcMix(up, normed, out, sums);
            return o.finishMix(out);
        }
        fn finishMix(o: *Self, out: Tensor) !Tensor {
            try o.note(o.trace_layer, o.trace_scope, "mix", out);
            if (o.taps) |taps| if (o.entered()) |layer| {
                for (taps.layers, 0..) |tapped, k| if (tapped + 1 == layer) try taps.keep(taps.ptr, k, out);
            };
            return out;
        }
        fn entered(o: *const Self) ?usize {
            return switch (o.boundary) {
                .attention => o.trace_layer,
                .readout => o.model.c.layers,
                .mlp => null,
            };
        }
        pub fn hyper(o: *Self, layer: usize, b: graph.Boundary, h: Tensor, inject: bool) !?struct { mixed: Tensor, injection: ?Tensor } {
            if (comptime @hasDecl(G, "hcnPair")) {
                if (!o.gpu.hasHcnRows() or o.trace != null) return null;
                const w = o.hc(layer, b);
                const pair = o.gpu.hcnPair(w, h, o.scratch, inject) orelse return null;
                const normed = try o.hcNorm(layer, b, h, o.model.c.hidden, o.model.c.eps);
                const low = try o.take(h.rows, o.model.c.lowrank);
                const gates: ?Tensor = if (inject) try o.take(h.rows, o.model.c.streams) else null;
                const mixed = try o.take(h.rows, o.model.c.hidden);
                try o.gpu.hcnRows(pair, w, normed, low, gates, mixed);
                return .{ .mixed = try o.finishMix(mixed), .injection = gates };
            }
            if (comptime !@hasDecl(G, "hcFused")) return null;
            if (o.trace != null) return null;
            if (o.model.c.hidden == 0 or h.width != o.model.c.wide()) return error.Qwen4HcGeometry;
            try o.beginHc(b);
            o.trace_layer = if (b == .readout) null else layer;
            o.trace_scope = @import("node_trace.zig").hcScope(b);
            if (comptime has_clef) if (o.gpu.clef) |*k| {
                // Layer zero also labels the readout. Count completed layers to identify the first BF16 block.
                const first = o.finished == 0;
                const fp = try o.scratch.take(h.rows, h.width, .f32);
                const proj = try o.take(h.rows, h.width);
                try k.norm(try o.gpu.encoder(), h, o.hc(layer, b).norm, fp, proj, first);
                const low = try o.hcActivate(try o.hcProject(layer, b, .down, proj), o.model.c.streams);
                const high = try o.hcProject(layer, b, .up, low);
                const mixed = try o.take(h.rows, o.model.c.hidden);
                try k.combine(try o.gpu.encoder(), high, fp, mixed, first);
                const inj = if (inject) try o.hcInjection(try o.hcProject(layer, b, .inject, proj), o.model.c.streams) else null;
                return .{ .mixed = mixed, .injection = inj };
            };
            const mark = o.scratch.used;
            const low, const mixed = .{ try o.take(h.rows, o.model.c.lowrank), try o.take(h.rows, o.model.c.hidden) };
            const inj: ?Tensor, const hc_w = .{ if (inject) try o.take(h.rows, o.model.c.streams) else null, o.hc(layer, b) };
            if (o.pre_normed) {
                o.pre_normed = false;
                if (comptime @hasDecl(G, "hcFusedPreNormed")) if (try o.gpu.hcFusedPreNormed(hc_w.*, h.rows, low, mixed, inj))
                    return .{ .mixed = try o.finishMix(mixed), .injection = inj };
            }
            const normed = try o.take(h.rows, h.width);
            if (!try o.gpu.hcFused(hc_w.*, h, normed, low, mixed, inj, o.model.c.eps)) {
                try o.scratch.rewind(mark);
                return null;
            }
            return .{ .mixed = try o.finishMix(mixed), .injection = inj };
        }
        pub fn writeback(o: *Self, h: Tensor, branch: Tensor, injection: Tensor) !Tensor {
            // The residual is the only live input after its boundary, so this is the declared exact in-place view.
            try o.at(o.part);
            o.pre_normed = false;
            o.prompt_normed = null;
            if (comptime has_clef) if (o.gpu.clef) |*k| {
                try k.inject(try o.gpu.encoder(), h, branch, injection, o.finished == 0);
                return h;
            };
            try o.gpu.writeback(h, branch, injection, h);
            try o.note(o.trace_layer, o.trace_scope, "residual", h);
            if (comptime G.kind == .cuda) try o.scratch.rewind(o.layer_mark);
            return h;
        }
        fn apart(a: Tensor, b: Tensor) bool {
            return a.offset + a.allocation_bytes <= b.offset or b.offset + b.allocation_bytes <= a.offset;
        }
        pub fn writebackNext(o: *Self, h: Tensor, branch: Tensor, injection: Tensor, next_layer: usize, next_b: graph.Boundary) !Tensor {
            if (comptime has_clef) if (o.gpu.clef != null) return o.writeback(h, branch, injection);
            if (comptime @hasDecl(G, "hcWritebackNorm")) {
                if (o.trace == null and (o.taps == null or !o.taps.?.readout)) {
                    try o.at(o.part);
                    if (try o.gpu.hcWritebackNorm(h, branch, injection, o.hc(next_layer, next_b).norm, o.model.c.eps)) {
                        o.pre_normed = true;
                        if (comptime G.kind == .cuda) try o.scratch.rewind(o.layer_mark);
                        return h;
                    }
                    // The slot is the unfused hcNorm output's; one overlapping a live input keeps two launches.
                    if (comptime @hasDecl(G, "promptBranchNorm")) if (o.gpu.canPromptBranchNorm()) {
                        try o.scratch.rewind(o.layer_mark);
                        const out = try o.take(h.rows, h.width);
                        if (apart(out, branch) and apart(out, injection)) {
                            try o.gpu.promptBranchNorm(h, branch, injection, o.hc(next_layer, next_b).norm, out, o.model.c.eps);
                            o.pre_normed = true;
                            o.prompt_normed = out;
                            return h;
                        }
                    };
                }
            }
            return o.writeback(h, branch, injection);
        }
        pub fn denseProject(o: *Self, layer: usize, p: graph.Projection, x: Tensor) !Tensor {
            const d = o.model.layers[layer].dense orelse return error.Qwen4ProjectionRole;
            const matrix = switch (p) {
                .gate => d.gate,
                .value => d.up,
                .output => d.down,
                else => return error.Qwen4ProjectionRole,
            };
            // The ANE owns raw gate/up columns [0,columns); the GPU keeps the tail, fp32 products and down.
            const out = if (comptime (G.kind == .metal and @hasDecl(G, "has_ane") and G.has_ane)) out: {
                var columns: usize = 0;
                if (p == .gate and o.gpu.share != null and x.width == o.model.c.hidden and x.rows > o.share_min_rows and x.rows <= @import("ane_share.zig").width) {
                    if (try o.gpu.shareStart(layer, x)) |pair| {
                        o.ane = .{ .pair = pair, .columns = @intCast(o.gpu.share.?.columns), .layer = layer };
                        columns = o.ane.?.columns;
                    }
                } else if (p == .value and o.ane != null and o.ane.?.layer == layer) columns = o.ane.?.columns;
                break :out try if (columns == 0) o.project(matrix, x) else o.projectTail(matrix, columns, x);
            } else try o.project(matrix, x);
            try o.note(layer, "mlp", if (p == .value) "up" else @tagName(p), out);
            return out;
        }
        pub fn swiglu(o: *Self, gate: Tensor, up: Tensor) !Tensor {
            if (gate.rows != up.rows or gate.width != up.width) return error.Qwen4DenseShape;
            if (comptime (G.kind == .metal and @hasDecl(G, "has_ane") and G.has_ane)) {
                if (o.ane) |pending| {
                    o.ane = null;
                    const out = try o.take(gate.rows, gate.width + pending.columns);
                    try o.gpu.shareMerge(pending.pair, gate, up, out);
                    try o.note(o.trace_layer, "mlp", "act", out);
                    return out;
                }
            }
            const out = try o.take(gate.rows, gate.width);
            try o.gpu.swiglu(gate, up, out);
            try o.note(o.trace_layer, "mlp", "act", out);
            return out;
        }
        /// Different quantization recipes project separately; ordered row copies form the input pack.
        pub fn pack(o: *Self, x: Tensor, matrices: []const Model.Matrix) !Tensor {
            return o.packColumns(x, matrices, matrices.len > 0 and matrices[0].exl3_halves != 0);
        }
        /// A multirow EXL3 input or an MTP cache pass can pack each product with one pitched device copy.
        pub fn packColumns(o: *Self, x: Tensor, matrices: []const Model.Matrix, pitched: bool) !Tensor {
            var width: usize = 0;
            for (matrices) |m| width = try std.math.add(usize, width, @intCast(m.params.n));
            const out = try o.take(x.rows, width);
            if (comptime @hasDecl(G, "projectPacked")) {
                if (try o.gpu.projectPacked(matrices, x, out)) return out;
            }
            o.shareInput(true);
            defer o.shareInput(false);
            // One row's columns are contiguous, so on Metal and CUDA each product is written into its own slice.
            if (x.rows == 1 and G.kind != .vulkan) {
                var col: usize = 0;
                for (matrices) |m| {
                    if (x.width != m.params.k or x.kind != .bf16) return error.Qwen4ProjectionShape;
                    const n: usize = @intCast(m.params.n);
                    try o.projectInto(m, x, .{ .buffer = out.buffer, .offset = out.offset + col * 2, .rows = 1, .width = n, .kind = .bf16, .allocation_bytes = n * 2 });
                    col += n;
                }
                return out;
            }
            const mark = o.scratch.used;
            var col: usize = 0;
            for (matrices) |m| {
                if (comptime @hasDecl(G, "projectColumns")) if (try o.gpu.projectColumns(m, x, out, col)) {
                    col += @intCast(m.params.n);
                    continue;
                };
                const y = try o.project(m, x);
                const placed = if (comptime @hasDecl(G, "packColumns")) try o.gpu.packColumns(y, out, col) else false;
                if (!placed) if (@hasDecl(G, "copyPacked") and pitched and o.trace == null) try o.gpu.copyPacked(out, col, y) else if (comptime @hasDecl(G, "copyCols")) try o.gpu.copyCols(out, col, y) else for (0..x.rows) |r| try o.scratch.backend.copy(out.buffer, out.offset + (r * width + col) * 2, y.buffer, y.offset + r * y.width * 2, y.width * 2);
                col += y.width;
                try o.scratch.rewind(mark);
            }
            return out;
        }
        pub fn delta(o: *Self, layer: usize, state: anytype, x: Tensor) !Tensor {
            return o.deltaAt(layer, layer, state, x);
        }
        /// Final-state prompts borrow free scratch for the wide recurrence; queued work ends before its reuse.
        fn deltaOne(o: *Self, w: anytype, state: anytype, slot: usize, x: Tensor, out: Tensor, sums: Tensor) !void {
            if (comptime !@hasDecl(G, "deltaStrip")) return o.gpu.delta(w, state, slot, x, out, sums);
            const mark = o.scratch.used;
            defer o.scratch.rewind(mark) catch {};
            const c = o.model.c;
            const strip = try @import("cuda_gdn_wide.zig").takeStrip(o.scratch, o.gpu.last_state_only, c.key_heads, c.value_heads, x.rows);
            return o.gpu.deltaStrip(w, state, slot, x, out, sums, strip);
        }
        pub fn deltaAt(o: *Self, phys_layer: usize, state_slot: usize, state: anytype, x: Tensor) !Tensor {
            const w = switch (o.model.layers[phys_layer].mixer) {
                .linear => |w| w,
                else => return error.Qwen4LayerKind,
            };
            try o.at(.gdn);
            const input = blk: {
                if (comptime G.kind == .cuda and @hasField(G, "prompt_active")) {
                    if (x.rows > 128 and o.gpu.prompt_active) {
                        const prompt = if (o.gpu.prompt) |*k| k else return error.Qwen4PromptFormat;
                        if (try prompt.packGdn(o, &w, x)) |packed_input| break :blk packed_input;
                    }
                }
                break :blk try o.pack(x, &.{ w.qkv, w.z, w.b, w.a });
            };
            try o.note(phys_layer, "linear_attn", "projections", input);
            const out = try o.take(x.rows, o.model.c.valueWidth());
            const sums = try o.scratch.take(x.rows, o.model.c.valueWidth() / 32, .f32);
            if (@hasDecl(@TypeOf(state.*), "segments")) {
                const segs = state.segments();
                const batched = if (comptime @hasDecl(G, "batch_ops")) try G.batch_ops.deltaBatch(o.gpu, w, segs, state_slot, input, out) else false;
                if (!batched) {
                    var off: usize = 0;
                    for (segs) |seg| {
                        const n = seg.tokens.len;
                        try o.deltaOne(w, seg.state, state_slot, try input.subRows(off, n), try out.subRows(off, n), try sums.subRows(off, n));
                        off += n;
                    }
                }
            } else try o.deltaOne(w, state, state_slot, input, out, sums);
            try state.captured(state_slot);
            try o.note(phys_layer, "linear_attn", "gated", out);
            const y = try o.project(w.out, out);
            try o.note(phys_layer, "linear_attn", "output", y);
            return y;
        }
        pub fn indexed(o: *Self, layer: usize, state: anytype, x: Tensor) !Tensor {
            return o.indexedAt(layer, layer, state, x);
        }
        pub fn indexedAt(o: *Self, phys_layer: usize, state_slot: usize, state: anytype, x: Tensor) !Tensor {
            const w = switch (o.model.layers[phys_layer].mixer) {
                .indexed => |w| w,
                else => return error.Qwen4LayerKind,
            };
            try o.at(.qsa);
            const input = try o.pack(x, &.{ w.q, w.k, w.v, w.index });
            try o.note(phys_layer, "self_attn", "projections", input);
            const out = try o.take(x.rows, o.model.c.heads * o.model.c.head_dim);
            if (@hasDecl(@TypeOf(state.*), "segments")) {
                const segs = state.segments();
                const batched = if (comptime @hasDecl(G, "batch_ops")) try G.batch_ops.indexedBatch(o.gpu, o.scratch, w, segs, state_slot, input, out) else false;
                if (!batched) {
                    var off: usize = 0;
                    for (segs) |seg| {
                        const n = seg.tokens.len;
                        try o.gpu.indexed(o.scratch, w, seg.state, state_slot, try input.subRows(off, n), try out.subRows(off, n));
                        off += n;
                    }
                }
            } else try o.gpu.indexed(o.scratch, w, state, state_slot, input, out);
            try state.captured(state_slot);
            try o.note(phys_layer, "self_attn", "gated", out);
            const y = try o.project(w.out, out);
            try o.note(phys_layer, "self_attn", "output", y);
            return y;
        }
        pub fn ple(o: *Self, layer: usize, state: anytype, tokens: []const u32, h: Tensor) !Tensor {
            return o.pleAt(layer, layer, state, tokens, h);
        }
        pub fn pleAt(o: *Self, phys_layer: usize, state_slot: usize, state: anytype, tokens: []const u32, h: Tensor) !Tensor {
            const w = o.model.layers[phys_layer].ple orelse return error.Qwen4PleMissing;
            try o.at(.ple);
            const c = o.model.c;
            const embedding = try o.take(tokens.len, c.ple_dim);
            if (@hasDecl(@TypeOf(state.*), "segments")) {
                var off: usize = 0;
                for (state.segments()) |seg| {
                    try o.lexicalRows(w, seg.state.history(), seg.tokens, embedding, off);
                    off += seg.tokens.len;
                }
            } else try o.lexicalRows(w, state.history(), tokens, embedding, 0);
            try o.note(phys_layer, "ple", "embedding", embedding);
            const projections = try o.pack(embedding, &.{ w.key, w.value });
            try o.note(phys_layer, "ple", "projections", projections);
            if (comptime has_clef) if (o.gpu.clef) |*k| {
                const lane = if (@hasDecl(@TypeOf(state.*), "segments")) blk: {
                    const segs = state.segments();
                    if (segs.len != 1) return error.Clef2NeedsOneLaneWithoutDrafts;
                    break :blk segs[0].state;
                } else state;
                const change = try o.scratch.take(h.rows, h.width, .f32);
                const normalized = try o.take(h.rows, h.width);
                try k.ple(try o.gpu.encoder(), w, lane, state_slot, projections, h, change, normalized, o.gpu.last_state_only);
                return h;
            };
            const gated = try o.take(h.rows, h.width);
            const normed = try o.take(h.rows, h.width);
            const tail_rows = (c.ple_conv - 1) * c.ngram;
            if (@hasDecl(@TypeOf(state.*), "segments")) {
                const segs = state.segments();
                const batched = if (comptime @hasDecl(G, "batch_ops")) try G.batch_ops.pleBatch(o.gpu, w, segs, state_slot, projections, h, gated, normed) else false;
                if (!batched) {
                    var off: usize = 0;
                    for (segs) |seg| {
                        const n = seg.tokens.len;
                        const cin = try o.take(tail_rows + n, h.width);
                        try o.gpu.ple(o.scratch, w, seg.state, state_slot, try projections.subRows(off, n), try h.subRows(off, n), try gated.subRows(off, n), try normed.subRows(off, n), cin);
                        off += n;
                    }
                }
            } else {
                const cin = try o.take(tail_rows + h.rows, h.width);
                try o.gpu.ple(o.scratch, w, state, state_slot, projections, h, gated, normed, cin);
            }
            try o.note(phys_layer, "ple", "gated", gated);
            try o.note(phys_layer, "ple", "normed", normed);
            try o.note(phys_layer, "ple", "residual", h);
            return h;
        }
        fn lexicalRows(o: *Self, w: Model.Ple, history: []const u32, tokens: []const u32, embedding: Tensor, offset: usize) !void {
            if (comptime @hasDecl(G, "stagePle")) return o.gpu.stagePle(o.host, o.model.weights, w, tokens, embedding, offset, o.problem);
            const c = o.model.c;
            const heads = (c.ngram - 1) * c.ngram_heads;
            const width = c.ple_dim / heads;
            const ahead = @hasField(G, "ple_readahead") and o.gpu.ple_readahead;
            if (comptime @hasDecl(B, "beginStage")) {
                const rows = @import("ple_rows.zig");
                var window: rows.Window = .{};
                defer window.deinit(o.host);
                const ids_all = try window.select(o.host, w.policy, @intCast(c.ple_eos), history, tokens);
                if (ahead) rows.adviseIds(o.host, o.model.weights, w.table, ids_all, width, o.problem, .{}) catch {};
                const count = try std.math.mul(usize, tokens.len, c.ple_dim);
                const stage = try o.scratch.backend.beginStage(count * 2);
                errdefer o.scratch.backend.release(stage);
                const dst: [*]u16 = @ptrCast(@alignCast(stage.contents()));
                try o.model.weights.lookupPleBatch(w.table, ids_all, tokens.len, heads, width, dst[0..count], o.problem);
                try o.scratch.backend.commitStage(embedding.buffer, embedding.offset + offset * c.ple_dim * 2, stage, count * 2);
                return;
            }
            const segment = try o.host.alloc(u16, try std.math.mul(usize, tokens.len, c.ple_dim));
            defer o.host.free(segment);
            const sink: Staged = .{ .segment = segment, .dim = c.ple_dim, .width = width };
            try @import("ple_bound.zig").stage(o.host, o.gpu, o.model.weights, w.table, w.policy, @intCast(c.ple_eos), history, tokens, width, o.problem, sink, if (ahead) .{} else null);
            try o.scratch.backend.write(embedding.buffer, embedding.offset + offset * c.ple_dim * 2, std.mem.sliceAsBytes(segment));
        }
        const Staged = @import("ple_rows.zig").Staged;
        pub fn head(o: *Self, x: Tensor) !Tensor {
            try o.at(.head);
            const rows = try o.head_rows.range(x.rows);
            if (rows.count == 0) return x;
            const input = try x.subRows(rows.start, rows.count);
            if (comptime @hasDecl(G, "projectArgmax")) {
                if (o.fused_argmax) |target| {
                    if (o.trace == null) {
                        try o.gpu.projectArgmax(o.scratch, o.model.head, input, target.out_buffer, target.out_offset);
                        return input;
                    }
                }
            }
            const y = try o.project(o.model.head, input);
            try o.note(null, "", "head", y);
            return y;
        }
        const Routed = @import("gpu_routed.zig").Routed(G, Self);
        pub const routed = Routed.routed;
        pub const routedWithLogits = Routed.routedWithLogits;
        pub const routedMtp = Routed.routedMtp;
        pub const routedOnly = Routed.routedOnly;
        /// True when a non-final prefill chunk needs nothing after the final layer's mixer/KV write.
        pub fn skipFinalLayerPostAttention(o: *const Self, layer: usize) bool {
            if (o.head_rows != .none or o.trace != null or o.keep_final_residual or o.need_final_hidden or o.profile != null or o.fused_argmax != null) return false;
            if (comptime has_clef) if (o.gpu.clef != null) return false;
            if (o.taps) |t| {
                if (t.readout) return false;
                for (t.layers) |l| if (l == layer) return false;
            }
            return true;
        }
        pub fn finishLayer(o: *Self, h: Tensor) !void {
            const live = o.hidden orelse return error.Qwen4ResidualMissing;
            if (h.offset != live.offset or h.width != live.width or h.rows != live.rows) return error.Qwen4ResidualMoved;
            o.ane = null;
            // A queued attention or readout norm stays live across this rewind, as the unfused output would.
            try o.scratch.rewind(if (o.prompt_normed) |t| t.offset + t.allocation_bytes else o.layer_mark);
            o.finished += 1;
            // Periodic commits overlap later layer encoding; streaming EXL3 flushes per layer.
            if (comptime @hasDecl(G, "flush_every")) if (!((comptime @hasDecl(G, "isStreamingExl3")) and o.gpu.isStreamingExl3()) and o.profile == null and o.finished % G.flush_every == 0) try o.gpu.flush();
        }
    };
}
