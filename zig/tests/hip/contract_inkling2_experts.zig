//! Inkling 2's HIP routed experts (zig/kernels/hip/inkling2/experts.hip) under the contract, with controls.
const std = @import("std");
const hip = @import("hip");
const core = @import("core");
const K = @import("inkling2_experts_hip");
const Profile = @import("contract_entry.zig").Profile;
const factors = @import("contract_inkling2_experts_factors.zig");
const moe = @import("contract_inkling2_experts_moe.zig");

const g = core.contract.gates;

/// The `inkling2_experts` contract entry (contract_families.zig): the kernels, then the controls.
pub fn run(a: std.mem.Allocator, _: std.Io, profile: Profile) anyerror!g.Tally {
    var r = try hip.Runtime.open();
    defer r.close();
    var ctx = try hip.Context.init(&r, 0);
    defer ctx.deinit();
    var s = try hip.Stream.init(&r);
    defer s.deinit();
    var k = try K.Kernels.load(&r, hip.kernels.images[@backingInt(hip.kernels.Group.inkling2_experts)]);
    defer k.unload();
    var list: std.ArrayList(g.Kernel) = .empty;
    defer list.deinit(a);
    var set: Set = .{};
    try set.init(a, &r, s, &k, profile, &list);
    defer set.deinit();
    var t: g.Tally = .{};
    try g.runAll(a, list.items, 0x6b65, &t);
    return t;
}

/// Every registration, each with its own buffers: the kernels first and the controls after.
pub const Set = struct {
    factors: [2]factors.Factors = undefined,
    cells: [forms.len]moe.Moe = undefined,
    made: bool = false,

    /// A registration's kind, planted fault, what its inputs cover and its geometry.
    const Form = struct { moe.Kind, moe.Plant, moe.Cover, moe.Geo };

    /// Every registration; the controls register last.
    const forms = [_]Form{
        .{ .nv_down, .none, .plain, .mini },
        .{ .mx_down, .none, .plain, .mini },
        .{ .mx_down, .none, .decode, .mini },
        .{ .nv_down, .none, .decode, .mini },
        .{ .nv_down, .late_scale, .plain, .mini },
        .{ .nv_gu, .none, .plain, .mini },
        .{ .mx_gu, .none, .plain, .mini },
        .{ .nv_gu, .halves, .plain, .mini },
        .{ .mx_gu, .x_ulp, .plain, .mini },
        .{ .combine, .none, .plain, .mini },
        .{ .combine, .bf16_weights, .plain, .mini },
        .{ .nv_gu, .none, .distinct, .mini },
        .{ .mx_gu, .none, .distinct, .mini },
        .{ .nv_down, .none, .distinct, .mini },
        .{ .mx_down, .none, .distinct, .mini },
        // tiny-inkling2-mini: each cell with its own control
        .{ .nv_down, .none, .plain, .tiny_mini },
        .{ .nv_down, .late_scale, .plain, .tiny_mini },
        .{ .mx_down, .none, .plain, .tiny_mini },
        .{ .mx_down, .x_ulp, .plain, .tiny_mini },
        .{ .nv_gu, .none, .plain, .tiny_mini },
        .{ .nv_gu, .halves, .plain, .tiny_mini },
        .{ .mx_gu, .none, .plain, .tiny_mini },
        .{ .mx_gu, .x_ulp, .plain, .tiny_mini },
        .{ .combine, .none, .plain, .tiny_mini },
        .{ .combine, .bf16_weights, .plain, .tiny_mini },
        .{ .nv_gu, .none, .distinct, .tiny_mini },
        .{ .nv_gu, .late_scale, .distinct, .tiny_mini },
        .{ .mx_gu, .none, .distinct, .tiny_mini },
        .{ .mx_gu, .halves, .distinct, .tiny_mini },
        .{ .nv_down, .none, .distinct, .tiny_mini },
        .{ .nv_down, .x_ulp, .distinct, .tiny_mini },
        .{ .mx_down, .none, .distinct, .tiny_mini },
        .{ .mx_down, .late_scale, .distinct, .tiny_mini },
    } ++ orderForms(.mini) ++ orderForms(.tiny_mini);

    /// HIP-DOT-Q4's order cells at a geometry, each projection with one control for every other order.
    fn orderForms(comptime geo: moe.Geo) [4 * 7]Form {
        const plants = [_]moe.Plant{ .none, .serial, .w32, .quarters, .seq_join, .right_join, .unfused };
        var out: [4 * plants.len]Form = undefined;
        for ([_]moe.Kind{ .nv_gu, .mx_gu, .nv_down, .mx_down }, 0..) |k, i| for (plants, 0..) |p, j| {
            out[i * plants.len + j] = .{ k, p, .order, geo };
        };
        return out;
    }

    // every registration its own name; every tiny-inkling2-mini or order cell its own control, every control a cell
    comptime {
        @setEvalBranchQuota(10_000_000);
        for (forms, 0..) |f, i| {
            const name = moe.spec(f[3], f[0], f[1], f[2], .full).name;
            for (forms[0..i]) |o| if (std.mem.eql(u8, name, moe.spec(o[3], o[0], o[1], o[2], .full).name)) @compileError("two registrations named " ++ name);
            const control = f[1] != .none;
            if (!control and f[3] != .tiny_mini and f[2] != .order) continue;
            var paired = false;
            for (forms) |o| if ((o[1] != .none) != control and o[0] == f[0] and o[2] == f[2] and o[3] == f[3]) {
                paired = true;
            };
            if (!paired) @compileError((if (control) "a control without its cell: " else "a cell without its own control: ") ++ name);
        }
    }

    pub fn init(set: *Set, a: std.mem.Allocator, r: *const hip.Runtime, s: hip.Stream, k: *const K.Kernels, profile: Profile, list: *std.ArrayList(g.Kernel)) !void {
        for (&set.factors, 0..) |*x, i| x.* = .{ .rig = .{ .a = a, .r = r, .s = s }, .k = k, .native = i == 1 };
        for (&set.cells, forms) |*x, f| x.* = .{ .rig = .{ .a = a, .r = r, .s = s }, .k = k, .geo = f[3], .kind = f[0], .plant = f[1], .cover = f[2], .profile = profile };
        set.made = true;
        try list.append(a, set.factors[0].kernel());
        for (&set.cells) |*x| if (x.plant == .none) try list.append(a, x.kernel());
        try list.append(a, set.factors[1].kernel());
        for (&set.cells) |*x| if (x.plant != .none) try list.append(a, x.kernel());
    }

    pub fn deinit(set: *Set) void {
        if (!set.made) return;
        for (&set.factors) |*x| x.deinit();
        for (&set.cells) |*x| x.deinit();
        set.made = false;
    }
};

test {
    _ = @import("contract_inkling2_experts_ref.zig");
}
