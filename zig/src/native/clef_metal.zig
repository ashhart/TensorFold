//! Synchronize the single Metal lane before the joint head reads its BF16 rows and shared output embedding.
const std = @import("std");
const Api = @import("engine_api");
const schema = @import("tensorfold").joint_schema;
const Allocator = std.mem.Allocator;
const width = 2048;
const vocab = 248320;
const questions = 64;
const options = 1024;

pub fn Decision(comptime Engine: type, comptime L: type) type {
    return struct {
        const Self = @This();
        a: Allocator,
        io: std.Io,
        head: schema.load.Head,
        engine: *Engine,
        info: L.readout.Info,
        gb10: bool,

        const Request = struct {
            rec: schema.reference.Record,
            groups: [options]u32,
            hidden: []u16,
            filled: usize = 0,
        };

        fn limit(cap: usize) u32 {
            return @intCast(@min(cap, 8192));
        }

        pub fn admission(a: Allocator, io: std.Io, o: Api.Open, cap: usize, uses_tfp6: bool) !u64 {
            const path = try std.fs.path.join(a, &.{ o.dir, "joint_head_config.json" });
            defer a.free(path);
            std.Io.Dir.cwd().access(io, path, .{}) catch |err| return if (err == error.FileNotFound) 0 else err;
            if (o.drafts or o.lanes != 1) return error.Clef2NeedsOneLaneWithoutDrafts;
            if (uses_tfp6) return error.Clef2MetalRequiresBf16;
            var why: schema.Problem = .{};
            var hd = try schema.load.open(a, io, o.dir, &why);
            defer hd.close(io);
            const cfg = hd.weights.cfg;
            if (cfg.hidden_size != width or cfg.width != 1024 or cfg.heads != 16 or cfg.layers != 4 or cfg.routing_layers != 2 or cfg.feedforward != 4096) return error.UnknownDecisionShape;
            const rows: usize = limit(cap);
            const head_bytes = hd.file.map.memory.len + @sizeOf(Request) + rows * width * 2 + schema.accelerate.scratchBytes(rows, questions, options);
            return head_bytes + Engine.Gpu.decision_workspace;
        }

        pub fn attach(a: Allocator, io: std.Io, dir: []const u8, e: *Engine, adapter: anytype, uses_tfp6: bool, vision: bool, gb10: bool) !void {
            if (uses_tfp6 or e.model.head.params.format != .bf16 or e.c.hidden != width or e.c.vocab != vocab or !e.reader.stats.routed.isBf16()) return error.Clef2IncompatibleBackbone;
            try e.gpu.enableClef(gb10);
            var why: schema.Problem = .{};
            const j = try a.create(Self);
            errdefer a.destroy(j);
            j.* = .{
                .a = a,
                .io = io,
                .engine = e,
                .gb10 = gb10,
                .head = try schema.load.open(a, io, dir, &why),
                .info = .{ .vision = vision, .max_rows = limit(e.o.capacity), .max_questions = questions, .max_options = options },
            };
            adapter.joint = .{ .ptr = j, .info = j.info, .open = begin, .consume = consume, .finish = finish, .close = release, .deinit = deinit };
            std.log.info("Clef-2 BF16 Metal backbone and joint projections, host reductions", .{});
        }

        fn from(ctx: *anyopaque) *Self {
            return @ptrCast(@alignCast(ctx));
        }
        fn request(st: *anyopaque) *Request {
            return @ptrCast(@alignCast(st));
        }
        fn begin(ctx: *anyopaque, spec: *const L.readout.Spec, ids: []const u32, _: ?Engine.State.Vision, rows_out: *?*const Engine.Tensor) anyerror!*anyopaque {
            const j = from(ctx);
            try spec.validate(j.info, ids, j.info.max_rows);
            if (j.engine.gpu.clef) |*k| k.record_rows = ids.len;
            if (j.engine.gpu.attention) |*att| {
                if (att.decision) |*k| k.record_rows = @intCast(ids.len);
            }
            for (ids) |id| if (id >= vocab) return error.InvalidDecisionToken;
            const r = try j.a.create(Request);
            errdefer j.a.destroy(r);
            r.hidden = try j.a.alloc(u16, ids.len * width);
            r.filled = 0;
            const groups = r.groups[0..spec.option_question.len];
            for (groups, spec.option_question) |*dst, src| dst.* = src;
            r.rec = .{ .ids = ids, .question_spans = spec.question_spans, .question_types = spec.question_types, .option_spans = spec.option_spans, .option_question = groups };
            rows_out.* = null;
            return @ptrCast(r);
        }
        fn consume(ctx: *anyopaque, st: *anyopaque, t: Engine.Tensor, start: usize, n: usize) anyerror!void {
            const j = from(ctx);
            const r = request(st);
            if (start != r.filled or n == 0 or n > r.rec.ids.len - r.filled or t.rows != n or t.width != width or t.kind != .bf16) return error.InvalidDecisionRows;
            // read drains Metal before the prefill arena can be reused.
            try j.engine.backend.read(t.buffer, t.offset, std.mem.sliceAsBytes(r.hidden[start * width ..][0 .. n * width]));
            r.filled += n;
        }
        // Projections reuse the backbone arena once the final rows are resident on the host.
        fn project(ctx: *anyopaque, a: Allocator, input: []const f64, rows: usize, w: schema.tensors.Tensor, bias: ?schema.tensors.Tensor, first: usize, cols: usize) anyerror![]f64 {
            const j = from(ctx);
            const e = j.engine;
            // Split memory projections like CUDA for one-row GEMV tails. K/V and other products use the full matrix.
            const memory = w.bytes.ptr == j.head.weights.memory.bytes.ptr;
            const piece = @import("qwen4").family.native_admission.serving_window;
            const width_in = w.dim(1);
            const y = try a.alloc(f64, rows * cols);
            const k = if (e.gpu.clef) |*v| v else return error.Clef2MissingKernels;
            const block = @min(if (memory) @as(usize, piece) else 256, rows);
            const arena = &e.scratch;
            try arena.rewind(0);
            const matrix = try arena.take(cols, width_in, .bf16);
            const b = try arena.take(1, cols, .bf16);
            const x = try arena.take(block, width_in, .bf16);
            const out = try arena.take(block, cols, .bf16);
            const data = arena.buffer.contents();
            @memcpy(data[matrix.offset..][0 .. cols * width_in * 2], w.bytes[first * width_in * 2 ..][0 .. cols * width_in * 2]);
            if (bias) |v| {
                @memcpy(data[b.offset..][0 .. cols * 2], v.bytes[first * 2 ..][0 .. cols * 2]);
            } else @memset(data[b.offset..][0 .. cols * 2], 0);
            var start: usize = 0;
            while (start < rows) : (start += block) {
                const n = @min(block, rows - start);
                const xs = std.mem.bytesAsSlice(u16, data[x.offset..][0 .. n * width_in * 2]);
                for (xs, input[start * width_in ..][0..xs.len]) |*v, f| {
                    v.* = @import("tensorfold").bf16_round.bits(@floatCast(f));
                }
                {
                    try e.gpu.begin();
                    errdefer e.gpu.discard();
                    try k.headProduct(try e.gpu.encoder(), try x.subRows(0, n), matrix, b, try out.subRows(0, n), if (memory) n else rows, if (memory) 0 else start);
                    try e.gpu.submit();
                }
                e.backend.drain() catch |err| {
                    e.fail();
                    return err;
                };
                const values = std.mem.bytesAsSlice(u16, data[out.offset..][0 .. n * cols * 2]);
                for (y[start * cols ..][0..values.len], values) |*v, u| v.* = @as(f32, @bitCast(@as(u32, u) << 16));
            }
            return y;
        }
        fn finish(ctx: *anyopaque, st: *anyopaque, out: []u16) anyerror!void {
            const j = from(ctx);
            const r = request(st);
            if (r.filled != r.rec.ids.len or out.len != r.rec.option_spans.len) return error.IncompleteReadout;
            const table = j.engine.model.head.weight;
            if (table.length() < vocab * width * 2) return error.InvalidDecisionTable;
            try schema.accelerate.projected(j.a, &j.head.weights, r.hidden, r.rec, .{ .bytes = table.contents()[0 .. vocab * width * 2], .rows = vocab }, out, .{ .ptr = ctx, .apply = project }, j.gb10);
        }
        fn release(ctx: *anyopaque, st: *anyopaque) void {
            const j = from(ctx);
            const r = request(st);
            j.a.free(r.hidden);
            j.a.destroy(r);
        }
        fn deinit(ctx: *anyopaque) void {
            const j = from(ctx);
            j.head.close(j.io);
            j.a.destroy(j);
        }
    };
}

test {
    _ = @import("qwen4_vision.zig");
}

test "Clef-2 Metal admission checks the joint head before loading weights" {
    const F = @import("qwen4").family;
    const E = F.engine.Engine(F.metal_gpu.Gpu(@import("metal")));
    const D = Decision(E, @import("tensorfold").lanes);
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    defer a.free(dir);
    var o = Api.Open{ .dir = dir, .model_type = "qwen4_exp", .lanes = 1, .drafts = true };
    try std.testing.expectEqual(@as(u64, 0), try D.admission(a, io, o, 8192, false));
    try tmp.dir.writeFile(io, .{ .sub_path = "joint_head_config.json", .data = "{}" });
    try std.testing.expectError(error.Clef2NeedsOneLaneWithoutDrafts, D.admission(a, io, o, 8192, false));
    o.drafts = false;
    o.lanes = 2;
    try std.testing.expectError(error.Clef2NeedsOneLaneWithoutDrafts, D.admission(a, io, o, 8192, false));
    o.lanes = 1;
    try std.testing.expectError(error.Clef2MetalRequiresBf16, D.admission(a, io, o, 8192, true));
}

test "Clef GB10 replay requires explicit opt-in and leaves the default Metal sources strict" {
    const env = @import("sys").environment;
    const name = "TF_CLEF_METAL_GB10";
    const src = @import("qwen4").family.metal_gpu.clef_sources;
    const t = std.testing;
    try t.expect(!try env.value(bool, name, null, false));
    try t.expect(!try env.value(bool, name, "0", false));
    try t.expect(try env.value(bool, name, "1", false));
    inline for (.{ "", " 1", "true", "2" }) |v| try t.expectError(error.InvalidEnvironment, env.value(bool, name, v, false));
    inline for (.{ "text", "gdn", "attention", "vision" }) |entry| {
        const strict = src.select(entry, false);
        try t.expectEqualStrings(@field(src, entry), strict);
        try t.expect(std.mem.indexOf(u8, strict, "clef_fma(") != null);
        try t.expect(std.mem.indexOf(u8, strict, "aligned_term(") == null);
        try t.expect(std.mem.indexOf(u8, src.select(entry, true), "aligned_term(") != null);
    }
}
