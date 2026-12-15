//! Single-lane Clef-2 readout. The Metal backbone produces final rows in
//! prefill order. The joint head reads them after synchronization, using
//! the same shared BF16 output embedding as the backbone.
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
            return hd.file.map.memory.len + @sizeOf(Request) + rows * width * 2 + schema.accelerate.scratchBytes(rows, questions, options);
        }

        pub fn attach(a: Allocator, io: std.Io, dir: []const u8, e: *Engine, adapter: anytype, uses_tfp6: bool, vision: bool) !void {
            if (uses_tfp6 or e.model.head.params.format != .bf16 or e.c.hidden != width or e.c.vocab != vocab or !e.reader.stats.routed.isBf16()) return error.Clef2IncompatibleBackbone;
            try e.gpu.enableClef();
            var why: schema.Problem = .{};
            const j = try a.create(Self);
            errdefer a.destroy(j);
            j.* = .{
                .a = a,
                .io = io,
                .engine = e,
                .head = try schema.load.open(a, io, dir, &why),
                .info = .{ .vision = vision, .max_rows = limit(e.o.capacity), .max_questions = questions, .max_options = options },
            };
            adapter.joint = .{ .ptr = j, .info = j.info, .open = begin, .consume = consume, .finish = finish, .close = release, .deinit = deinit };
            std.log.info("Clef-2 BF16 Metal backbone, Accelerate joint head", .{});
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
        fn finish(ctx: *anyopaque, st: *anyopaque, out: []u16) anyerror!void {
            const j = from(ctx);
            const r = request(st);
            if (r.filled != r.rec.ids.len or out.len != r.rec.option_spans.len) return error.IncompleteReadout;
            const table = j.engine.model.head.weight;
            if (table.length() < vocab * width * 2) return error.InvalidDecisionTable;
            try schema.accelerate.forward(j.a, &j.head.weights, r.hidden, r.rec, .{ .bytes = table.contents()[0 .. vocab * width * 2], .rows = vocab }, out);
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
