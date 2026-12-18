//! Nemotron 3.5 Decision's CUDA kernels under the contract: one case per launch and its planted control.
const std = @import("std");
const cuda = @import("cuda");
const check = @import("check.zig");
const g = @import("core").contract.gates;
const common = @import("contract_nemotron_decision_common.zig");
const Fp8 = common.fam.attention_fp8.Fp8Attention;

fn Cases(comptime T: type, comptime K: type) type {
    return struct {
        items: [2 * std.enums.values(T.Which).len]T = undefined,
        used: usize = 0,

        fn append(self: *@This(), gpu: check.Gpu, s: cuda.Stream, k: *const K, a: std.mem.Allocator, list: *std.ArrayList(g.Kernel)) !void {
            for (std.enums.values(T.Which)) |which| for ([_]bool{ false, true }) |control| {
                const item = &self.items[self.used];
                item.* = try T.init(gpu, s, k, which, control);
                self.used += 1;
                try list.append(a, item.kernel());
            };
        }

        fn deinit(self: *@This()) void {
            for (self.items[0..self.used]) |*item| item.deinit();
        }
    };
}

pub const Set = struct {
    gpa: std.mem.Allocator,
    kernels: common.nd.Kernels,
    rms: Cases(@import("contract_nemotron_decision_rms.zig").Case, common.nd.Kernels) = .{},
    rope: Cases(@import("contract_nemotron_decision_rope.zig").Case, common.nd.Kernels) = .{},
    rows: Cases(@import("contract_nemotron_decision_rows.zig").Case, common.nd.Kernels) = .{},
    attention: Cases(@import("contract_nemotron_decision_attn.zig").Case, common.nd.Kernels) = .{},
    quant: Cases(@import("contract_nemotron_decision_quant.zig").Case, common.nd.Kernels) = .{},
    /// The opt-in FP8 attention, where this build holds its sm_120a-class image.
    fp8: ?Fp8 = null,
    fp8_cases: Cases(@import("contract_nemotron_decision_fp8.zig").Case, Fp8) = .{},

    pub fn init(gpu: check.Gpu, s: cuda.Stream, a: std.mem.Allocator, list: *std.ArrayList(g.Kernel)) !*Set {
        const set = try gpu.gpa.create(Set);
        errdefer gpu.gpa.destroy(set);
        set.* = .{ .gpa = gpu.gpa, .kernels = try common.nd.Kernels.load(gpu.d) };
        errdefer set.kernels.unload();
        const start = list.items.len;
        errdefer {
            list.shrinkRetainingCapacity(start);
            set.freeCases();
        }
        try set.rms.append(gpu, s, &set.kernels, a, list);
        try set.rope.append(gpu, s, &set.kernels, a, list);
        try set.rows.append(gpu, s, &set.kernels, a, list);
        try set.attention.append(gpu, s, &set.kernels, a, list);
        try set.quant.append(gpu, s, &set.kernels, a, list);
        set.fp8 = try Fp8.load(gpu.d);
        if (set.fp8) |*f| try set.fp8_cases.append(gpu, s, f, a, list);
        return set;
    }

    fn freeCases(set: *Set) void {
        set.fp8_cases.deinit();
        if (set.fp8) |*f| f.unload();
        set.fp8 = null;
        set.quant.deinit();
        set.attention.deinit();
        set.rows.deinit();
        set.rope.deinit();
        set.rms.deinit();
    }

    pub fn deinit(set: *Set) void {
        set.freeCases();
        set.kernels.unload();
        set.gpa.destroy(set);
    }
};
