//! Host lifecycle proofs for Hy4-flash --no-drafts mode, drafter scratch cleanup, and residency hygiene.
const std = @import("std");
const mtl = @import("metal");
const lanes = @import("tensorfold").lanes;
const hy4 = @import("tensorfold").hy4_flash;
const t = std.testing;

const NoDraftFixture = if (@hasDecl(mtl, "Record")) struct {
    const Self = @This();
    record: mtl.Record,
    metal: hy4.Metal,
    cache: *hy4.Cache,

    fn init(self: *Self, a: std.mem.Allocator) !void {
        self.record = .{ .gpa = a };
        errdefer self.record.deinit();
        self.metal = undefined;
        self.metal.gpa = a;
        self.metal.device = self.record.device();
        self.metal.queue = self.record.queue();
        self.metal.capacity = 8;
        self.metal.chunk = 512;
        self.metal.vocab = 8;
        self.metal.draft_state = null;
        self.metal.draft_ms = 0;
        self.metal.sliding = try a.dupe(bool, &.{ true, false });
        errdefer a.free(self.metal.sliding);
        self.metal.caches = .empty;
        self.metal.kept = null;
        self.metal.release_hook = null;
        self.metal.releasing = null;
        self.metal.follow = null;
        self.metal.vision = null;
        self.cache = try self.metal.newCache();
    }

    fn deinit(self: *Self) void {
        self.cache.deinit(self.metal.gpa);
        self.metal.gpa.destroy(self.cache);
        self.metal.caches.deinit(self.metal.gpa);
        self.metal.gpa.free(self.metal.sliding);
        self.record.deinit();
    }
} else struct {};

test "hy4 lifecycle: --no-drafts disables MTP facts, config drafts, and runDraft without GPU work" {
    if (comptime !@hasDecl(mtl, "Record")) return error.SkipZigTest;
    const a = t.allocator;
    var f: NoDraftFixture = undefined;
    try f.init(a);
    defer f.deinit();
    const facts = f.metal.facts();
    try t.expect(!facts.mtp);
    try t.expect(!facts.speculate);
    try t.expectEqual(@as(u32, 0), facts.drafts);
    try t.expectEqual(@as(u32, 1), facts.exact_width);
    try t.expectEqual(@as(usize, 1), facts.window_costs.len);
    try t.expectEqual(@as(f64, 0), facts.mtp_step_ms);
    try t.expectEqual(@as(u32, 0), f.metal.draftCount());
    try t.expectEqual(@as(u32, 0), f.metal.draftWidth());
    var cfg = try lanes.Config.init(a, facts, 1, 0);
    defer cfg.deinit(a);
    // Calling runDraft with drafts disabled clears held drafts and does not crash or touch GPU.
    f.cache.nheld = 2;
    try f.metal.runDraft(f.cache, 0, 1, 3);
    try t.expectEqual(@as(u32, 0), f.cache.nheld);
}

test "hy4 lifecycle: --no-drafts snapshot saves zero-draft states and refuses held drafts or drafted images" {
    if (comptime !@hasDecl(mtl, "Record")) return error.SkipZigTest;
    const a = t.allocator;
    var f: NoDraftFixture = undefined;
    try f.init(a);
    defer f.deinit();
    const tokens = [_]u32{ 1, 2, 3, 4 };
    f.cache.len = 4;
    try f.cache.hist.appendSlice(a, &tokens);
    f.cache.anchor = 3;
    f.cache.nheld = 0;
    const saved = try hy4.snapshot.save(&f.metal, f.cache, 4);
    defer hy4.snapshot.drop(&f.metal, saved);
    const hdr = try hy4.snapshot.decodeHeader(&f.metal, saved);
    try t.expectEqual(@as(u32, 0), hdr.draft_width);
    try t.expectEqual(@as(u32, 0), hdr.nheld);
    // Refuses saving non-zero held drafts when drafting is disabled.
    f.cache.nheld = 1;
    try t.expectError(error.SnapshotOutOfStep, hy4.snapshot.save(&f.metal, f.cache, 4));
    f.cache.nheld = 0;
    // Refuses restoring a --no-drafts snapshot into a drafted metal instance (draft_width mismatch).
    f.metal.draft_state = hy4.serve_draft.State.stub(2, 1);
    try t.expectError(error.DiskLayout, hy4.snapshot.restore(&f.metal, f.cache, saved));
    f.metal.draft_state = null;
}

test "hy4 lifecycle: DraftState.Scratch.init rolls back every allocation cleanly on OOM" {
    if (comptime !@hasDecl(mtl, "Record")) return error.SkipZigTest;
    var fail_index: usize = 0;
    while (fail_index < 32) : (fail_index += 1) {
        var fa = t.FailingAllocator.init(t.allocator, .{ .fail_index = fail_index });
        const a = fa.allocator();
        var rec: mtl.Record = .{ .gpa = t.allocator };
        defer rec.deinit();
        const placeholder = try rec.device().buffer(16, mtl.ResourceOptions.shared);
        defer placeholder.deinit();
        const res = hy4.serve_draft.State.Scratch.init(a, rec.device(), 4, 3, 64, placeholder);
        if (res) |*sc_const| {
            var sc = sc_const.*;
            sc.deinit(a);
            break;
        } else |err| {
            try t.expectEqual(error.OutOfMemory, err);
        }
    }
    try t.expect(fail_index > 0 and fail_index < 32);
}
