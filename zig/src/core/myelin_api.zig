//! Backend-neutral HTTP/SSE control surface and idle-evolution hook for the TensorFold Myelin runtime.
const std = @import("std");
const Allocator = std.mem.Allocator;

pub const MyelinMode = enum(u8) { myelin = 0, baseline = 1 };

pub const MyelinInstallSpec = struct {
    shape_id: u32 = 0,
    open_id: u32 = 0,
    source: []const u8 = "",
    label: []const u8 = "CUSTOM",
    row_mult: u8 = 1,
    tile_mult: u8 = 1,
    sg_m: u8 = 1,
    compact_m1: bool = false,
    inline_sums: bool = false,
    sk_override: u8 = 0,
    force_if_exact: bool = false,
    allow_sk: bool = false,
};

/// HTTP and SSE interface exposed by engines running with --myelin.
pub const MyelinApi = struct {
    ctx: *anyopaque,
    vtable: *const VTable,

    pub const VTable = struct {
        status_json: *const fn (ctx: *anyopaque, a: Allocator) Allocator.Error![]u8,
        source_json: *const fn (ctx: *anyopaque, a: Allocator, shape_id: u32) Allocator.Error!?[]u8,
        source_open_json: *const fn (ctx: *anyopaque, a: Allocator, open_id: u32) Allocator.Error!?[]u8,
        events_sse: *const fn (ctx: *anyopaque, a: Allocator, after_seq: u64, last_seq: *u64) Allocator.Error![]u8,
        install_json: *const fn (ctx: *anyopaque, a: Allocator, spec: MyelinInstallSpec) Allocator.Error![]u8,
        uninstall_json: *const fn (ctx: *anyopaque, a: Allocator, shape_id: u32, open_id: u32) Allocator.Error![]u8,
        check_json: *const fn (ctx: *anyopaque, a: Allocator, shape_id: u32, open_id: u32) Allocator.Error![]u8,
        receipts_json: *const fn (ctx: *anyopaque, a: Allocator) Allocator.Error![]u8,
        graph_json: *const fn (ctx: *anyopaque, a: Allocator) Allocator.Error![]u8,
        inspect_graph_json: *const fn (ctx: *anyopaque, a: Allocator, dir: []const u8) Allocator.Error![]u8,
        fuse_json: *const fn (ctx: *anyopaque, a: Allocator, pass_name: []const u8, width: u32) Allocator.Error![]u8,
        export_pckg_json: *const fn (ctx: *anyopaque, a: Allocator, shape_id: u32, open_id: u32) Allocator.Error!?[]u8,
        request_profile: *const fn (ctx: *anyopaque) void,
        set_mode: *const fn (ctx: *anyopaque, mode: MyelinMode) void,
        set_continuous: *const fn (ctx: *anyopaque, enabled: bool) void,
        rollback: *const fn (ctx: *anyopaque, shape_id: u32) void,
        trigger_step: *const fn (ctx: *anyopaque) void,
        reset: *const fn (ctx: *anyopaque, clear_cache: bool) void,
    };

    pub fn statusJson(m: MyelinApi, a: Allocator) Allocator.Error![]u8 {
        return m.vtable.status_json(m.ctx, a);
    }

    pub fn sourceJson(m: MyelinApi, a: Allocator, shape_id: u32) Allocator.Error!?[]u8 {
        return m.vtable.source_json(m.ctx, a, shape_id);
    }

    pub fn sourceOpenJson(m: MyelinApi, a: Allocator, open_id: u32) Allocator.Error!?[]u8 {
        return m.vtable.source_open_json(m.ctx, a, open_id);
    }

    pub fn eventsSse(m: MyelinApi, a: Allocator, after_seq: u64, last_seq: *u64) Allocator.Error![]u8 {
        return m.vtable.events_sse(m.ctx, a, after_seq, last_seq);
    }

    pub fn installJson(m: MyelinApi, a: Allocator, spec: MyelinInstallSpec) Allocator.Error![]u8 {
        return m.vtable.install_json(m.ctx, a, spec);
    }

    pub fn uninstallJson(m: MyelinApi, a: Allocator, shape_id: u32, open_id: u32) Allocator.Error![]u8 {
        return m.vtable.uninstall_json(m.ctx, a, shape_id, open_id);
    }

    pub fn checkJson(m: MyelinApi, a: Allocator, shape_id: u32, open_id: u32) Allocator.Error![]u8 {
        return m.vtable.check_json(m.ctx, a, shape_id, open_id);
    }

    pub fn receiptsJson(m: MyelinApi, a: Allocator) Allocator.Error![]u8 {
        return m.vtable.receipts_json(m.ctx, a);
    }

    pub fn graphJson(m: MyelinApi, a: Allocator) Allocator.Error![]u8 {
        return m.vtable.graph_json(m.ctx, a);
    }

    pub fn inspectGraphJson(m: MyelinApi, a: Allocator, dir: []const u8) Allocator.Error![]u8 {
        return m.vtable.inspect_graph_json(m.ctx, a, dir);
    }

    pub fn fuseJson(m: MyelinApi, a: Allocator, pass_name: []const u8, width: u32) Allocator.Error![]u8 {
        return m.vtable.fuse_json(m.ctx, a, pass_name, width);
    }

    pub fn exportPckgJson(m: MyelinApi, a: Allocator, shape_id: u32, open_id: u32) Allocator.Error!?[]u8 {
        return m.vtable.export_pckg_json(m.ctx, a, shape_id, open_id);
    }

    pub fn requestProfile(m: MyelinApi) void {
        m.vtable.request_profile(m.ctx);
    }

    pub fn setMode(m: MyelinApi, mode: MyelinMode) void {
        m.vtable.set_mode(m.ctx, mode);
    }

    pub fn setContinuous(m: MyelinApi, enabled: bool) void {
        m.vtable.set_continuous(m.ctx, enabled);
    }

    pub fn rollback(m: MyelinApi, shape_id: u32) void {
        m.vtable.rollback(m.ctx, shape_id);
    }

    pub fn triggerStep(m: MyelinApi) void {
        m.vtable.trigger_step(m.ctx);
    }

    pub fn reset(m: MyelinApi, clear_cache: bool) void {
        m.vtable.reset(m.ctx, clear_cache);
    }
};

/// Engine-thread hook allowing LaneHost to run non-disruptive GPU verification and hot-swaps while idle.
pub const MyelinHook = struct {
    api: MyelinApi,
    has_work: *const fn (ctx: *anyopaque) bool,
    step: *const fn (ctx: *anyopaque, yield_ctx: ?*anyopaque, should_yield: *const fn (?*anyopaque) bool) bool,
};
