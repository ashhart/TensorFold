//! Prompt-only lane adapter for mistral_contrastive (text, image, and video embeddings).
const std = @import("std");
const lanes = @import("lanes");
const be = lanes.backend;
const Stream = lanes.Stream;
const Allocator = std.mem.Allocator;

pub fn PromptWithApi(comptime Engine: type, comptime engine_api: type) type {
    return struct {
        const Self = @This();

        gpa: Allocator,
        engine: *Engine,
        slots: std.AutoHashMapUnmanaged(*Stream, []f32) = .empty,
        table: be.Backend.VTable = .{
            .embedding = embedding,
            .prefill = prefill,
            .prefill_step = prefillStep,
            .first = first,
            .queue = queue,
            .read = read,
            .verify = verify,
            .keep = keep,
            .draft = draft,
            .release = release,
        },

        pub fn init(gpa: Allocator, engine: *Engine) Self {
            return .{ .gpa = gpa, .engine = engine };
        }

        pub fn deinit(p: *Self) void {
            var it = p.slots.valueIterator();
            while (it.next()) |rows| p.gpa.free(rows.*);
            p.slots.deinit(p.gpa);
        }

        pub fn backend(p: *Self) be.Backend {
            return .{ .ptr = p, .vtable = &p.table, .chunk_invariant = true };
        }

        fn of(ptr: *anyopaque) *Self {
            return @ptrCast(@alignCast(ptr));
        }

        fn prefillStep(ptr: *anyopaque, s: *Stream, _: u32) anyerror!bool {
            const p = of(ptr);
            const batch: engine_api.EmbeddingBatch = s.embedding orelse return error.PromptOnly;
            const d = p.engine.spec.projection_dim;
            const rows = try p.gpa.alloc(f32, batch.count() * d);
            errdefer p.gpa.free(rows);
            try p.engine.runBatch(s.prompt(), batch, rows);
            const slot = try p.slots.getOrPut(p.gpa, s);
            if (slot.found_existing) p.gpa.free(slot.value_ptr.*);
            slot.value_ptr.* = rows;
            return true;
        }

        fn prefill(ptr: *anyopaque, s: *Stream) anyerror!void {
            _ = try prefillStep(ptr, s, 0);
        }

        fn embedding(ptr: *anyopaque, s: *Stream, out: []f32) anyerror!void {
            const p = of(ptr);
            const rows = p.slots.get(s) orelse return error.EmbeddingNotFilled;
            if (rows.len != out.len) return error.EmbeddingShape;
            @memcpy(out, rows);
        }

        fn release(ptr: *anyopaque, s: *Stream) void {
            const p = of(ptr);
            if (p.slots.fetchRemove(s)) |kv| p.gpa.free(kv.value);
        }

        fn first(_: *anyopaque, _: *Stream, _: u64) anyerror!u64 {
            return error.PromptOnly;
        }
        fn queue(_: *anyopaque, _: *Stream, _: be.Feed, _: u64) anyerror!u64 {
            return error.PromptOnly;
        }
        fn read(_: *anyopaque, _: u64) anyerror!u32 {
            return error.PromptOnly;
        }
        fn verify(_: *anyopaque, _: []const be.Window, _: []be.Verified) anyerror!void {
            return error.PromptOnly;
        }
        fn keep(_: *anyopaque, _: []const be.Window, _: []const []const u32) anyerror!void {
            return error.PromptOnly;
        }
        fn draft(_: *anyopaque, _: []const be.DraftRequest) anyerror!void {
            return error.PromptOnly;
        }
    };
}
