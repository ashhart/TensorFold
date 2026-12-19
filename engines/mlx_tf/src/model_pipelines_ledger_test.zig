//! Host checks that Pipelines.compile releases every library and pipeline it took when a later step fails.
const std = @import("std");
const model = @import("model.zig");
const mtl = model.mtl;
const Pipelines = @import("model_pipelines.zig").Pipelines;
const Arch = model.cfg_mod.Arch;
const Id = @FieldType(mtl.Library, "id");

const max_ids = 512;

/// Stands in for mtl.Context: hands out numbered resources and fails the acquisition numbered `fail_at`.
const Fake = struct {
    force_simd: bool = false,
    has_tensor_ops: bool = false,
    m4: bool = true,
    fail_at: ?usize = null,
    attempts: usize = 0,
    created: usize = 0,
    released: usize = 0,
    live: [max_ids]bool = @splat(false),

    fn take(f: *Fake) !Id {
        const n = f.attempts;
        f.attempts += 1;
        if (f.fail_at == n) return error.Injected;
        f.created += 1;
        std.debug.assert(f.created < max_ids);
        f.live[f.created] = true;
        return @ptrFromInt(f.created * 16);
    }

    fn index(id: Id) usize {
        return @intFromPtr(id) / 16;
    }

    pub fn compileSource(f: *Fake, _: []const u8, _: mtl.MathPrecision) !mtl.Library {
        return .{ .id = try f.take() };
    }

    pub fn compileSourceM4(f: *Fake, source: []const u8, precision: mtl.MathPrecision) !mtl.Library {
        if (!f.m4) return error.Unsupported;
        return f.compileSource(source, precision);
    }

    pub fn makePipeline(f: *Fake, lib: mtl.Library, _: []const u8) !mtl.Pipeline {
        std.debug.assert(f.live[index(lib.id)]);
        return .{ .id = try f.take() };
    }

    pub fn release(f: *Fake, r: anytype) void {
        const i = index(r.id);
        std.debug.assert(f.live[i]);
        f.live[i] = false;
        f.released += 1;
    }

    fn liveCount(f: *const Fake) usize {
        return f.created - f.released;
    }
};

/// Libraries and pipelines a compiled Pipelines holds; each must still be live in `f`.
fn held(f: *const Fake, v: anytype) usize {
    const T = @TypeOf(v);
    if (T == mtl.Library or T == mtl.Pipeline) {
        std.debug.assert(f.live[Fake.index(v.id)]);
        return 1;
    }
    return switch (@typeInfo(T)) {
        .optional => if (v) |inner| held(f, inner) else 0,
        .array => blk: {
            var n: usize = 0;
            for (v) |e| n += held(f, e);
            break :blk n;
        },
        .@"struct" => |s| blk: {
            var n: usize = 0;
            inline for (s.field_names) |name| n += held(f, @field(v, name));
            break :blk n;
        },
        else => 0,
    };
}

const Case = struct { arch: Arch, tfq3: bool, tfq5: bool, swiglu: bool, m4: bool, force_simd: bool, nosplit: bool };

const cases = [_]Case{
    .{ .arch = .qwen35_hybrid, .tfq3 = false, .tfq5 = false, .swiglu = true, .m4 = true, .force_simd = false, .nosplit = true },
    .{ .arch = .nemotron_h, .tfq3 = true, .tfq5 = true, .swiglu = false, .m4 = true, .force_simd = false, .nosplit = false },
    .{ .arch = .qwen2_dense, .tfq3 = false, .tfq5 = true, .swiglu = false, .m4 = false, .force_simd = false, .nosplit = true },
    .{ .arch = .ergo, .tfq3 = true, .tfq5 = false, .swiglu = false, .m4 = true, .force_simd = true, .nosplit = false },
};

fn run(c: Case, fail_at: ?usize) struct { f: Fake, ok: bool } {
    model.Model.use_nosplit = c.nosplit;
    defer model.Model.use_nosplit = false;
    var f: Fake = .{ .m4 = c.m4, .force_simd = c.force_simd, .fail_at = fail_at };
    const p = Pipelines.compileOn(&f, c.arch, c.tfq3, c.tfq5, c.swiglu) catch return .{ .f = f, .ok = false };
    std.debug.assert(f.liveCount() == held(&f, p));
    return .{ .f = f, .ok = true };
}

test "Pipelines.compile keeps exactly what it returns" {
    for (cases) |c| {
        const r = run(c, null);
        try std.testing.expect(r.ok);
        try std.testing.expectEqual(@as(usize, 0), r.f.released);
        try std.testing.expectEqual(r.f.attempts, r.f.created);
    }
}

test "Pipelines.compile releases every acquired resource when any staged step fails" {
    for (cases) |c| {
        const total = run(c, null).f.attempts;
        var failed: usize = 0;
        for (0..total) |k| {
            const r = run(c, k);
            if (r.ok) continue;
            failed += 1;
            // Every acquisition before step k succeeded once, and all of them are released exactly once.
            try std.testing.expectEqual(k, r.f.created);
            try std.testing.expectEqual(k, r.f.released);
            try std.testing.expectEqual(@as(usize, 0), r.f.liveCount());
        }
        try std.testing.expect(failed > 0);
    }
}

test "a failed optional tensor-op pipeline releases its incomplete group and compile still succeeds" {
    // Attempt 6 is the first optional M4 library; 7 and 8 are qk_16 and qk_32 within it.
    const c = cases[0];
    const r = run(c, 8);
    try std.testing.expect(r.ok);
    try std.testing.expectEqual(@as(usize, 2), r.f.released);
    try std.testing.expect(!r.f.has_tensor_ops);
}

test "the last mandatory pipeline after NAX libraries fails with every NAX resource released" {
    const c = cases[0];
    const ok = run(c, null);
    try std.testing.expect(ok.f.has_tensor_ops);
    const last = ok.f.attempts - 1;
    const r = run(c, last);
    try std.testing.expect(!r.ok);
    try std.testing.expectEqual(last, r.f.released);
}

test {
    _ = @import("model_qk.zig");
    _ = @import("model_pipelines_ledger.zig");
}
