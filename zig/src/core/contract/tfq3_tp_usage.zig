//! TP scalar kernels measured with CUDA 13.0.88 and 13.3.73 on all five release targets, without spills.
const std = @import("std");
const reg = @import("registry.zig");
const limits = @import("limits.zig");
const U = @FieldType(reg.CudaRecord, "usage");
const measured_130 = [_]struct { []const u8, U }{
    .{ "tfq3 tf_tfq3_moe_down", .{ .{ .regs = 56, .static = 512, .bound = 0 }, .{ .regs = 54, .static = 512, .bound = 0 }, .{ .regs = 54, .static = 512, .bound = 0 }, .{ .regs = 43, .static = 512, .bound = 0 }, .{ .regs = 43, .static = 512, .bound = 0 } } },
    .{ "tfq3 tf_tfq3_moe_gu_softcap", .{ .{ .regs = 32, .static = 1024, .bound = 0 }, .{ .regs = 40, .static = 1024, .bound = 0 }, .{ .regs = 40, .static = 1024, .bound = 0 }, .{ .regs = 43, .static = 1024, .bound = 0 }, .{ .regs = 43, .static = 1024, .bound = 0 } } },
    .{ "tfq3 tf_tfq3_moe_gu_swiglu", .{ .{ .regs = 32, .static = 1024, .bound = 0 }, .{ .regs = 40, .static = 1024, .bound = 0 }, .{ .regs = 40, .static = 1024, .bound = 0 }, .{ .regs = 46, .static = 1024, .bound = 0 }, .{ .regs = 46, .static = 1024, .bound = 0 } } },
};
const measured_133 = [_]struct { []const u8, U }{
    .{ "tfq3 tf_tfq3_moe_down", .{ .{ .regs = 56, .static = 512, .bound = 0 }, .{ .regs = 54, .static = 512, .bound = 0 }, .{ .regs = 54, .static = 512, .bound = 0 }, .{ .regs = 43, .static = 512, .bound = 0 }, .{ .regs = 43, .static = 512, .bound = 0 } } },
    .{ "tfq3 tf_tfq3_moe_gu_softcap", .{ .{ .regs = 32, .static = 1024, .bound = 0 }, .{ .regs = 40, .static = 1024, .bound = 0 }, .{ .regs = 40, .static = 1024, .bound = 0 }, .{ .regs = 40, .static = 1024, .bound = 0 }, .{ .regs = 40, .static = 1024, .bound = 0 } } },
    .{ "tfq3 tf_tfq3_moe_gu_swiglu", .{ .{ .regs = 32, .static = 1024, .bound = 0 }, .{ .regs = 40, .static = 1024, .bound = 0 }, .{ .regs = 40, .static = 1024, .bound = 0 }, .{ .regs = 43, .static = 1024, .bound = 0 }, .{ .regs = 43, .static = 1024, .bound = 0 } } },
};

pub fn lookup(name: []const u8, release: ?limits.Nvcc) ?U {
    var owns = false;
    for (measured_130) |m| owns = owns or std.mem.eql(u8, m[0], name);
    if (!owns) return null;
    const rel = release orelse return null;
    if (rel.major != 13 or (rel.minor != 0 and rel.minor != 3)) return reg.none;
    const set = if (rel.minor == 3) &measured_133 else &measured_130;
    for (set) |m| if (std.mem.eql(u8, m[0], name)) return m[1];
    unreachable;
}
