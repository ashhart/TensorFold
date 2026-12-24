//! ArchDesc: the supported architectures as data over one table of kernels, checked while the program compiles.
const std = @import("std");
const desc = @import("desc.zig");
const table = @import("table.zig");

pub const forms = @import("forms.zig");
pub const families = @import("families.zig");
pub const ArchDesc = desc.ArchDesc;
pub const Backend = desc.Backend;
pub const Family = desc.Family;
pub const Gap = desc.Gap;
pub const Need = desc.Need;
pub const Op = desc.Op;
pub const Shape = desc.Shape;
pub const Kernel = table.Kernel;

/// The kernels of a step on a backend, one per family that has its own arithmetic there.
pub fn kernels(op: Op, backend: Backend) []const Kernel {
    const row = table.row(op);
    return switch (backend) {
        .metal => row.metal,
        .cuda => row.cuda,
    };
}

/// The kernel that reproduces a family's bits, or null when the backend has none.
pub fn kernel(op: Op, backend: Backend, like: Family) ?Kernel {
    for (kernels(op, backend)) |k| if (k.of == like) return k;
    return null;
}

/// The released architecture a configuration's model_type names.
pub fn find(model_type: []const u8) ?ArchDesc {
    for (families.all) |d| for (d.model_types) |name| {
        if (std.mem.eql(u8, name, model_type)) return d;
    };
    return null;
}

/// The steps a backend could not run for this architecture, in order. Out holds as many as the architecture has.
pub fn missing(d: ArchDesc, backend: Backend, out: []Need) []Need {
    var n: usize = 0;
    for (d.needs) |need| {
        if (kernel(need.op, backend, need.like) != null or d.gap(backend, need.op) != null) continue;
        out[n] = need;
        n += 1;
    }
    return out[0..n];
}

/// A kernel for every step, null where the architecture says the step runs elsewhere. Anything else won't compile.
pub fn plan(comptime d: ArchDesc, comptime backend: Backend) [d.needs.len]?Kernel {
    return comptime blk: {
        @setEvalBranchQuota(20_000);
        const where = d.title ++ " on " ++ @tagName(backend) ++ ": ";
        if (!d.runs(backend)) @compileError(where ++ "not a backend this architecture claims");
        var out: [d.needs.len]?Kernel = undefined;
        for (d.needs, &out) |need, *slot| {
            slot.* = kernel(need.op, backend, need.like);
            const gap = d.gap(backend, need.op) != null;
            if (slot.* == null and !gap) @compileError(where ++ "no kernel runs " ++ @tagName(need.op));
            if (slot.* != null and gap) @compileError(where ++ "a kernel and a gap for " ++ @tagName(need.op));
        }
        break :blk out;
    };
}

comptime {
    @setEvalBranchQuota(100_000);
    for (families.all) |d| for (d.backends) |backend| {
        _ = plan(d, backend);
    };
}

test {
    _ = @import("arch_desc_test.zig");
}
