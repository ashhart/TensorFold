//! A NemoChonk EXL3 quant's admission on HIP: tensors and geometry, HIP kernel widths, and bytes by role.
const std = @import("std");
const core = @import("core");
const config = @import("../config.zig");
const names = @import("names.zig");

const exl3 = core.exl3_load;
const st = core.safetensors;
const Config = config.Config;
const Role = names.Role;

/// Halves (2 * bits) the HIP EXL3 linear kernels are built for (`zig/src/hip/launches/exl3.zig` widths).
pub const hip_halves = [_]u16{ 4, 6, 8, 10, 12, 14, 16 };
pub const roles = std.enums.values(Role).len;

pub const Report = struct {
    needs: usize = 0,
    groups: usize = 0,
    refused_groups: usize = 0, // trellis tensors core's scan refused: the embedding's row codec is one
    halves: [17]usize = @splat(0), // needed groups by halves
    missing_width: [17]usize = @splat(0), // needed groups whose halves no HIP EXL3 kernel takes yet
    bytes: [roles]u64 = @splat(0), // every stored tensor's bytes, by role
    expert_halves: u16 = 0, // the routed experts' one width (mixed widths are refused for now)
    embed_bits: u8 = 0,
    has_vision: bool = false,

    pub fn of(r: *const Report, role: Role) u64 {
        return r.bytes[@backingInt(role)];
    }
    /// One routed expert's bytes (w1 and w2, their scales and markers), every routed expert being one width.
    pub fn expertBytes(r: *const Report, c: *const Config) u64 {
        return r.of(.routed_expert) / (@as(u64, c.num_moe) * c.experts);
    }
};

/// What a refusal names: the first missing or mis-shaped tensor, copied so it outlives the scan.
pub const Problem = struct {
    buf: [192]u8 = undefined,
    len: usize = 0,
    detail: []const u8 = "",

    pub fn name(p: *const Problem) []const u8 {
        return p.buf[0..p.len];
    }
};

fn plainDType(d: names.DType) st.DType {
    return switch (d) {
        .f16 => .f16,
        .bf16 => .bf16,
        .f32 => .f32,
    };
}

/// Check `ck` (and its scan) against `c`; `problem` names the first refusal. Pure over the opened checkpoint.
pub fn checkOpened(gpa: std.mem.Allocator, scan: *exl3.Scan, c: *const Config, problem: *Problem) !Report {
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    var r: Report = .{ .groups = scan.groups.len, .refused_groups = scan.bad };

    var by_name: std.StringHashMapUnmanaged(usize) = .empty;
    try by_name.ensureTotalCapacity(a, @intCast(scan.groups.len));
    for (scan.groups, 0..) |g, i| by_name.putAssumeCapacity(g.prefix, i);

    var needs: std.ArrayList(names.Need) = .empty;
    try names.collect(a, c, &needs);
    r.needs = needs.items.len;
    for (needs.items) |n| switch (n.want) {
        .trellis => |w| {
            const gi = by_name.get(n.name) orelse return refuse(problem, n.name, "missing trellis group");
            const g = scan.groups[gi];
            if (g.k != w.k or g.n != w.n) return refuse(problem, n.name, "trellis k or n differs from the config");
            if (g.codebook != .mul1 or !g.suh or g.bias) return refuse(problem, n.name, "not a mul1 group with fp16 scales");
            r.halves[g.halves] += 1;
            if (std.mem.indexOfScalar(u16, &hip_halves, g.halves) == null) r.missing_width[g.halves] += 1;
            if (names.role(n.name) == .routed_expert) {
                if (r.expert_halves != 0 and r.expert_halves != g.halves) return refuse(problem, n.name, "mixed expert widths");
                r.expert_halves = g.halves;
            }
        },
        .plain => |w| {
            if (!scan.ck.has(n.name)) return refuse(problem, n.name, "missing tensor");
            const t = try scan.ck.get(n.name);
            if (!t.is(plainDType(w.dtype), w.shape[0..w.rank])) return refuse(problem, n.name, "dtype or shape differs");
        },
    };
    r.embed_bits = try embedding(scan, c, problem);
    for (scan.ck.files.items) |*f| for (f.names.keys(), f.names.values()) |name, e| {
        const role = names.role(name);
        r.bytes[@backingInt(role)] += e.end - e.begin;
        if (role == .vision) r.has_vision = true;
    };
    return r;
}

/// The token table: `groups` rings of 256 a row, each (1 + 256 K / 16) words, and their fp16 sign vectors.
fn embedding(scan: *exl3.Scan, c: *const Config, problem: *Problem) !u8 {
    const stem = "model.language_model.embed_tokens";
    if (!scan.ck.has(stem ++ ".trellis") or !scan.ck.has(stem ++ ".signs")) return refuse(problem, stem, "missing row table");
    const groups: usize = (c.hidden + 255) / 256;
    const t = try scan.ck.get(stem ++ ".trellis");
    const s = try scan.ck.get(stem ++ ".signs");
    if (!s.is(.f16, &.{ groups, 256 })) return refuse(problem, stem ++ ".signs", "signs shape differs");
    if (t.dtype != .i16 or t.rank != 2 or t.dim(0) != c.vocab or t.dim(1) % groups != 0) {
        return refuse(problem, stem ++ ".trellis", "row table shape differs");
    }
    const words = t.dim(1) / groups; // 1 + 256 K / 16 = 1 + 16 K
    if (words < 17 or (words - 1) % 16 != 0 or (words - 1) / 16 > 8) return refuse(problem, stem ++ ".trellis", "ring width");
    return @intCast((words - 1) / 16);
}

fn refuse(problem: *Problem, name: []const u8, detail: []const u8) error{NemochonkExl3Refused} {
    problem.len = @min(name.len, problem.buf.len);
    @memcpy(problem.buf[0..problem.len], name[0..problem.len]);
    problem.detail = detail;
    return error.NemochonkExl3Refused;
}

/// Open `dir`, scan its groups and check them; `problem` names the first refusal.
pub fn check(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, c: *const Config, problem: *Problem) !Report {
    var scan = try exl3.scan(gpa, io, dir);
    defer scan.deinit();
    return checkOpened(gpa, &scan, c, problem);
}

test "NemoChonk HIP admission: the real 3.12 bpw quant, when TF_NEMOCHONK_EXL3 names its folder" {
    const dir = std.mem.span(std.c.getenv("TF_NEMOCHONK_EXL3") orelse return error.SkipZigTest);
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    const c = try @import("../config_hf.zig").loadFromDir(gpa, io, dir);
    var problem: Problem = .{};
    const r = check(gpa, io, dir, &c, &problem) catch |err| {
        std.debug.print("refused: {s}: {s}\n", .{ problem.name(), problem.detail });
        return err;
    };
    const gib = 1024.0 * 1024.0 * 1024.0;
    std.debug.print("needs {d}, groups {d} (refused {d}), embedding {d} bits, vision {}\n", .{ r.needs, r.groups, r.refused_groups, r.embed_bits, r.has_vision });
    for (r.halves, 0..) |n, h| if (n > 0) std.debug.print("  {d} halves: {d} groups, {d} without a HIP kernel\n", .{ h, n, r.missing_width[h] });
    for (std.enums.values(Role)) |role| {
        std.debug.print("  {s}: {d:.2} GiB\n", .{ @tagName(role), @as(f64, @floatFromInt(r.of(role))) / gib });
    }
    std.debug.print("  one routed expert: {d} bytes\n", .{r.expertBytes(&c)});
    try std.testing.expectEqual(@as(u16, 6), r.expert_halves);
    try std.testing.expectEqual(@as(usize, 28 * 512 * 2 + 512 * 2), r.halves[6]);
}
