//! Every explicit single-chunk variant uses the real replacement, FP64, shape and sum gates.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const check = @import("check.zig");
const fact = @import("contract_nvfp4_fact.zig");
const Fx = cuda.experts.Nvfp4Experts;
pub const Group = struct {
    a: std.mem.Allocator,
    baseline: Fx,
    variants: [3]?Fx,
    entries: [10]fact.Experts,
    pub fn create(a: std.mem.Allocator, gpu: check.Gpu, stream: cuda.Stream, sms: usize, router: cuda.grouped.Router, kernels: *std.ArrayList(core.contract.gates.Kernel)) !*Group {
        const self = try a.create(Group);
        errdefer a.destroy(self);
        self.a = a;
        self.baseline = try Fx.loadWarps(gpu.d, sms, 4);
        errdefer self.baseline.unload();
        self.variants = @splat(null);
        errdefer for (&self.variants) |*v| {
            if (v.*) |*x| x.unload();
        };
        for (&self.variants, 0..) |*v, i| {
            v.* = Fx.loadOptions(gpu.d, sms, i != 0, i != 1) catch |err| switch (err) {
                error.GlmNativeFpUnavailable => null,
                else => return err,
            };
            if (v.* == null) check.pass("NVFP4 native prompt contract unchecked: rebuild with -Dnative-fp-decode on sm_120a+", .{});
        }
        for (self.entries[0..9], 0..) |*x, i| x.* = .{ .rig = .{ .gpu = gpu, .s = stream }, .kind = ([_]fact.Kind{ .prompt_relu, .prompt_up, .prompt_down })[i % 3], .k = &self.baseline, .k1 = &self.baseline, .router = router };
        self.entries[9] = .{ .rig = .{ .gpu = gpu, .s = stream }, .kind = .prompt_control, .k = &self.baseline, .k1 = &self.baseline, .router = router, .prompt_variant = &self.variants[0].?, .prompt_name = "control: FACT gate-up posing as tf_nvfp4_prompt_swiglu" };
        errdefer for (&self.entries) |*x| x.deinit();
        const names = [3][3][]const u8{
            .{ "cuda tf_nvfp4_prompt_relu2_s3", "cuda tf_nvfp4_prompt_swiglu_s3", "cuda tf_nvfp4_prompt_down_s3" },
            .{ "cuda tf_nvfp4_prompt_relu2_native", "cuda tf_nvfp4_prompt_swiglu_native", "cuda tf_nvfp4_prompt_down_native" },
            .{ "cuda tf_nvfp4_prompt_relu2_native_s3", "cuda tf_nvfp4_prompt_swiglu_native_s3", "cuda tf_nvfp4_prompt_down_native_s3" },
        };
        for (self.entries[0..9], 0..) |*x, i| if (self.variants[i / 3]) |*v| {
            x.prompt_variant = v;
            x.prompt_name = names[i / 3][i % 3];
            try kernels.append(a, try x.kernel());
        };
        try kernels.append(a, try self.entries[9].kernel());
        return self;
    }
    pub fn destroy(self: *Group) void {
        for (&self.entries) |*x| x.deinit();
        for (&self.variants) |*v| if (v.*) |*x| x.unload();
        self.baseline.unload();
        self.a.destroy(self);
    }
};
