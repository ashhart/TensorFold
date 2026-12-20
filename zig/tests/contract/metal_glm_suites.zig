//! GLM contract suites grouped outside metal_main.zig to keep it under the 600-line cap.
const std = @import("std");
const mtl = @import("metal");
const contract = @import("contract");

const g = contract.gates;
const DflashOpt = @import("metal_glm_dflash_opt.zig").Suite;
const DflashHead = @import("metal_glm_dflash_head.zig").Suite;
const DflashAttention = @import("metal_glm_dflash_attention.zig").Suite;
const DflashTopk = @import("metal_glm_dflash_topk.zig").Suite;
const DflashAccept = @import("metal_glm_dflash_accept.zig").Suite;
const DflashFollow = @import("metal_glm_dflash_follow.zig").Suite;
const Sh8 = @import("metal_glm_sh8.zig").Suite;
const MtpOpt = @import("metal_glm_mtp_opt.zig").Suite;

/// Owns the GLM DFlash, sh8, and MTP contract suites for the lifetime of the runner.
pub const Suite = struct {
    a: std.mem.Allocator,
    dflash_opt: *DflashOpt,
    dflash_head: DflashHead,
    dflash_attention: DflashAttention,
    dflash_topk: DflashTopk,
    dflash_accept: DflashAccept,
    dflash_follow: DflashFollow,
    sh8: *Sh8,
    mtp_opt: *MtpOpt,

    pub fn create(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, kernels: *std.ArrayList(g.Kernel), only: ?[]const u8) !*Suite {
        const s = try a.create(Suite);
        errdefer a.destroy(s);
        s.a = a;
        s.dflash_opt = try DflashOpt.create(a, device, queue, kernels, only);
        errdefer s.dflash_opt.destroy();
        s.dflash_head = .{ .a = a, .device = device, .queue = queue, .kernels = kernels };
        errdefer s.dflash_head.deinit();
        try s.dflash_head.collect(only);
        s.dflash_attention = .{ .a = a, .device = device, .queue = queue, .kernels = kernels };
        errdefer s.dflash_attention.deinit();
        try s.dflash_attention.collect(only);
        s.dflash_topk = .{ .a = a, .device = device, .queue = queue, .kernels = kernels };
        errdefer s.dflash_topk.deinit();
        try s.dflash_topk.collect(only);
        s.dflash_accept = .{ .a = a, .device = device, .queue = queue, .kernels = kernels };
        errdefer s.dflash_accept.deinit();
        try s.dflash_accept.collect(only);
        s.dflash_follow = .{ .a = a, .device = device, .queue = queue, .kernels = kernels };
        errdefer s.dflash_follow.deinit();
        try s.dflash_follow.collect(only);
        s.sh8 = try Sh8.create(a, device, queue, kernels, only);
        errdefer s.sh8.destroy();
        s.mtp_opt = try MtpOpt.create(a, device, queue, kernels, only);
        return s;
    }

    pub fn destroy(s: *Suite) void {
        s.mtp_opt.destroy();
        s.sh8.destroy();
        s.dflash_follow.deinit();
        s.dflash_accept.deinit();
        s.dflash_topk.deinit();
        s.dflash_attention.deinit();
        s.dflash_head.deinit();
        s.dflash_opt.destroy();
        s.a.destroy(s);
    }
};
