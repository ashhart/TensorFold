//! Resident Q8 MTP draft index; the forward pointer is set only for a supported short decode and cleared on exit.
const fz = @import("replay.zig");
const mtl = @import("metal");
const platform = @import("sys");

const Pocket = struct {
    pipe: ?mtl.Pipeline = null,
    compare: ?mtl.Pipeline = null,
    reference: [2]fz.Buf = undefined,
    stats: mtl.Buffer = undefined,
    allocated: bool = false,
    mode: u32 = 0,
    rows: usize = 0,
    main: usize = 0,
    mtp: usize = 0,

    fn select(q: *Pocket, r: *fz.Run, mode: u32) !void {
        if (mode > 2) return error.BadPocketMode;
        if (mode != 0) {
            if (r.attn2 == null or (r.has_mtp and r.attn2_mtp == null) or r.shape.heads != 16 or r.shape.head_dim != 256 or r.shape.kv_heads != 2 or !r.serial) return error.BadPocketGeometry;
            if (q.pipe == null) {
                const lib = try mtl.Library.fromSource(r.device, @embedFile("q8_pocket.metal"), mtl.CompileOptions.mlx());
                defer lib.deinit();
                const pipe = try r.ownResource(try mtl.Pipeline.init(r.device, lib, "pocket", false));
                const original = r.roles.get("q4_attn_parts#[24, 256]|1") orelse return error.NoSite;
                if (!try @import("attn2.zig").same(r, original.v.pipe, pipe)) return error.BadPocketAttention;
                q.pipe = pipe;
                q.compare = try r.ownResource(try mtl.Pipeline.init(r.device, lib, "pocket_compare", false));
            }
            if (mode == 2) {
                if (!q.allocated) {
                    q.reference = .{ .{ .b = try r.buffer(256 * 16 * 16 * 256 * 4) }, .{ .b = try r.buffer(256 * 16 * 16 * 2 * 4) } };
                    q.stats = try r.buffer(8);
                    q.allocated = true;
                }
                @memset(q.stats.slice(u32, 2), 0);
            }
        }
        q.mode = mode;
        q.rows = 0;
        q.main = 0;
        q.mtp = 0;
    }
};

pub const Window = struct {
    pocket: Pocket = .{},
    orbit: @import("q8_orbit.zig").Filter = .{},
    facet: @import("q8_sieve.zig").Sieve = .{ .tighter = true, .requested = 1, .extra = true },

    pub fn screen(w: *Window) *@import("q8_sieve.zig").Sieve {
        return &w.facet;
    }

    pub fn start(m: *fz.Model) !?*Window {
        if ((try platform.environment.path("FZ_Q8_MTP_INDEX", platform.getenv("FZ_Q8_MTP_INDEX"))) == null) return null;
        const r = m.r;
        const sh = r.shape;
        if (r.tp != null or r.fsr != null or !r.serial or r.device.tensorUnits() or r.queue.m4 != null or
            r.attn2 == null or r.attn2_mtp == null or r.gdn_kept == null or r.gsel != null or m.mtp.gsel != null or
            sh.layers != 40 or sh.topk != 8 or sh.hidden != 2048 or sh.heads != 16 or sh.kv_heads != 2 or
            sh.head_dim != 256 or sh.experts != 256 or sh.expert_width != 512 or r.probe != null or
            m.mtp.ids_n != 79616) return null;
        const d = m.head.rows orelse return null;
        if (d.members.len != 1 or d.members[0].p.bits != 8 or d.members[0].p.group != 64) return null;
        if (r.q8_storage == null) {
            const w = try r.arena.create(Window);
            w.* = .{};
            r.q8_storage = w;
        }
        const w = r.q8_storage.?;
        errdefer stop(r);
        try w.pocket.select(r, 1);
        try w.orbit.reset(r, 5, false);
        try w.screen().select(m, true);
        try r.q8_hc.focus.select(r, true);
        try r.q8_route.select(r, 1, false);
        try r.q8_hc.select(r, 3, false);
        w.orbit.resetPages();
        r.q8_band4 = true;
        r.q8_unpack = true;
        r.q8_window = w;
        return w;
    }
    pub fn stop(r: *fz.Run) void {
        r.q8_window = null;
        r.q8_band4 = false;
        r.q8_unpack = false;
        r.q8_route.mode = 0;
        r.q8_hc.mode = 0;
        r.q8_hc.focus.enabled = false;
    }
};
