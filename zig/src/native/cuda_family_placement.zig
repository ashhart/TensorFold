//! Family weight sizing and placement estimates used by CUDA admission.
const std = @import("std");
const api = @import("engine_api");
const budget = @import("cuda_memory.zig");
const Allocator = std.mem.Allocator;

/// The loader's peak allocation plan. Checkpoint cache credit is kept separate from placement bytes.
pub const Placement = struct {
    device_weights: u64,
    device_staging: u64 = 0,
    pinned_host: u64 = 0,
    checkpoint_cache_bytes: u64,

    pub fn devicePeak(p: Placement) ?u64 {
        return std.math.add(u64, p.device_weights, p.device_staging) catch null;
    }
};

/// `F`'s weight bytes on this rank: tensors or files, a split's share, a tower beside; null if tensors are unreadable.
pub fn weights(comptime F: type, a: Allocator, io: std.Io, o: api.Open, problem: *[]const u8) !?u64 {
    // Only the counts escape. Release index and shard metadata before loading, keeping diagnostics in the caller.
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    const scratch = arena.allocator();
    // a family that counts some formats by tensor (`textWeightBytes`, null for the rest) before the files
    const counted: ?u64 = if (@hasDecl(F, "textWeightBytes")) F.textWeightBytes(scratch, io, o.dir) catch |err| {
        problem.* = try std.fmt.allocPrint(a, "cannot read checkpoint tensor sizes ({s})", .{@errorName(err)});
        return null;
    } else null;
    const whole = if (counted) |t| t else if (@hasDecl(F, "tensorWeightBytes")) F.tensorWeightBytes(scratch, io, o.dir, o.vision != null) catch |err| {
        problem.* = try std.fmt.allocPrint(a, "cannot read checkpoint tensor sizes ({s})", .{@errorName(err)});
        return null;
    } else budget.weightBytes(scratch, io, o.dir) catch |err| {
        problem.* = try std.fmt.allocPrint(a, "cannot estimate checkpoint weight files ({s}); refusing CUDA admission", .{@errorName(err)});
        return null;
    };
    const takes_drafter = if (@hasDecl(F, "takes_drafter")) F.takes_drafter else false;
    const share_drafts = o.drafts and (!takes_drafter or o.drafter == null);
    const text = if (@hasDecl(F, "placementWeightBytes")) try F.placementWeightBytes(scratch, io, o.dir, o.tp, o.rank, o.drafts and (!@hasDecl(F, "drafterWeightBytes") or o.drafter == null)) else if (@hasDecl(F, "weightShare")) share(F, scratch, io, o.dir, whole, share_drafts, o.rank, o.tp) catch |err| {
        problem.* = (if (@hasDecl(F, "explains_open")) F.explain(null, err) else null) orelse try std.fmt.allocPrint(a, "cannot size this rank's weights ({s})", .{@errorName(err)});
        return null;
    } else whole;
    const adapter: u64 = if (@hasDecl(F, "adapterWeightBytes")) F.adapterWeightBytes(scratch, io, o) catch |err| {
        problem.* = try std.fmt.allocPrint(a, "cannot size the loop adapter ({s}): give its .safetensors file with its .json beside it, and the base checkpoint's config.json", .{@errorName(err)});
        return null;
    } else 0;
    const drafter: u64 = if (@hasDecl(F, "drafterWeightBytes")) F.drafterWeightBytes(scratch, io, o) catch |err| {
        problem.* = (if (@hasDecl(F, "explains_open")) F.explain(null, err) else null) orelse try std.fmt.allocPrint(a, "cannot size the drafter ({s})", .{@errorName(err)});
        return null;
    } else 0;
    const tower = @import("cuda_vision_offer.zig").weightBytes(F, scratch, io, o) catch |err| {
        problem.* = (if (@hasDecl(F, "explains_open")) F.explain(null, err) else null) orelse try std.fmt.allocPrint(a, "cannot size the vision tower ({s})", .{@errorName(err)});
        return null;
    };
    const with_adapter = std.math.add(u64, text, adapter) catch return error.WeightSizeOverflow;
    const with_drafter = std.math.add(u64, with_adapter, drafter) catch return error.WeightSizeOverflow;
    return std.math.add(u64, with_drafter, tower) catch return error.WeightSizeOverflow;
}

/// `F.weightShare`, plain bytes or an error union (a family whose split settings can be refused).
fn share(comptime F: type, a: Allocator, io: std.Io, dir: []const u8, whole: u64, drafts: bool, rank: u32, tp: u32) anyerror!u64 {
    return F.weightShare(a, io, dir, whole, drafts, rank, tp);
}

/// A placement-aware peak estimate; the original checkpoint size remains the page-cache credit on unified memory.
pub fn estimate(comptime F: type, a: Allocator, io: std.Io, o: api.Open, problem: *[]const u8) !?Placement {
    const checkpoint = try weights(F, a, io, o, problem) orelse return null;
    if (comptime @hasDecl(F, "cudaPlacement")) {
        const own = F.cudaPlacement(a, io, o, checkpoint) catch |err| {
            problem.* = (if (@hasDecl(F, "explain")) F.explain(null, err) else null) orelse try std.fmt.allocPrint(a, "cannot estimate {s}'s CUDA memory placement ({s})", .{ o.model_type, @errorName(err) });
            return null;
        };
        return .{
            .device_weights = own.device_weights,
            .device_staging = own.device_staging,
            .pinned_host = own.pinned_host,
            .checkpoint_cache_bytes = checkpoint,
        };
    }
    return .{ .device_weights = checkpoint, .checkpoint_cache_bytes = checkpoint };
}

/// Fits one loader peak against the CUDA pool and, on discrete devices, the separate physical host pool.
pub fn placementFits(p: Placement, device_room: u64, host_room: ?u64, unified: bool) bool {
    const device = p.devicePeak() orelse return false;
    if (unified) {
        const total = std.math.add(u64, device, p.pinned_host) catch return false;
        return total <= device_room;
    }
    if (device > device_room) return false;
    return p.pinned_host == 0 or (host_room != null and p.pinned_host <= host_room.?);
}

/// Bytes charged to the CUDA cap after load; unified mapped allocations share the device pool's physical budget.
pub fn effectiveHeld(device_bytes: u64, pinned_host_bytes: u64, unified: bool) ?u64 {
    return std.math.add(u64, device_bytes, if (unified) pinned_host_bytes else 0) catch null;
}

/// Whether an explicitly host-mapped placement is disallowed for this family on unified memory.
pub fn requiresDiscreteHostMapping(comptime F: type, host_mapping_requested: bool) bool {
    if (!host_mapping_requested) return false;
    if (comptime @hasDecl(F, "hostMappingRequiresDiscreteDevice")) return F.hostMappingRequiresDiscreteDevice;
    return false;
}

/// A family's resident pinned receipt excludes staging pools; other families use the measured live allocation delta.
pub fn pinnedResidentBytes(comptime F: type, loaded: anytype, before: u64, after: u64) ?u64 {
    if (comptime @hasDecl(F, "cudaPinnedResidentBytes")) return F.cudaPinnedResidentBytes(loaded);
    return std.math.sub(u64, after, before) catch null;
}

pub const AdmissionRefusal = enum { device_peak_overflow, host_room_unavailable, unified_budget, pinned_host_budget, device_budget };

/// Classifies a placement refusal without CUDA state so every memory branch has a host regression test.
pub fn admissionRefusal(p: Placement, device_room: u64, host_room: ?u64, unified: bool) ?AdmissionRefusal {
    const device_peak = p.devicePeak() orelse return .device_peak_overflow;
    if (!unified and p.pinned_host > 0 and host_room == null) return .host_room_unavailable;
    if (placementFits(p, device_room, host_room, unified)) return null;
    if (unified) return .unified_budget;
    if (device_peak <= device_room) return .pinned_host_budget;
    return .device_budget;
}

pub const PlacementAdmission = struct { device_room: u64, refusal: ?AdmissionRefusal };

/// Applies live-allocation accounting and returns the exact room used by placement admission and its diagnostics.
pub fn placementAdmission(
    p: Placement,
    pool_now: budget.Pool,
    held_device: u64,
    held_host: u64,
    host_room: ?u64,
) ?PlacementAdmission {
    const held = effectiveHeld(held_device, held_host, pool_now.unified) orelse return null;
    const device_room = pool_now.room(held);
    return .{ .device_room = device_room, .refusal = admissionRefusal(p, device_room, host_room, pool_now.unified) };
}

pub fn toGib(bytes: u64) f64 {
    return @as(f64, @floatFromInt(bytes)) / @as(f64, 1 << 30);
}
