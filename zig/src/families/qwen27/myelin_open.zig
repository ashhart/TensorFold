//! Shared lightweight --myelin Open-Kernel dispatch hook supporting declarative Metal 4 launch overrides.
const mtl = @import("metal");

/// Resolved pipeline + optional declarative `// MYELIN_TG:` / `// MYELIN_TGEM:` launch geometry.
pub const Dispatch = struct {
    pipe: mtl.Pipeline,
    tg_x: u32 = 0,
    tg_y: u32 = 1,
    tg_z: u32 = 1,
    tgem_bytes: u32 = 0,

    pub fn tg(d: Dispatch, def_x: u32, def_y: u32, def_z: u32) mtl.Size {
        if (d.tg_x == 0) return mtl.Size.of(def_x, def_y, def_z);
        return mtl.Size.of(d.tg_x, @max(d.tg_y, 1), @max(d.tg_z, 1));
    }

    pub fn bind(d: Dispatch, e: mtl.ComputeEncoder) void {
        e.setPipeline(d.pipe);
        if (d.tgem_bytes > 0) e.setThreadgroupMemory(d.tgem_bytes, 0);
    }
};

pub const Hook = struct {
    ctx: *anyopaque,
    dispatch: *const fn (ctx: *anyopaque, kind: u8, k: u32, n: u32, xs: bool, src: []const u8, base: mtl.Pipeline, rows: u32) Dispatch,

    /// An open kernel replaces `base` only at the rows its check ran (core/myelin/exact.zig); `rows` is the dispatch's.
    pub fn resolve(h: ?Hook, kind: u8, k: u32, n: u32, xs: bool, src: []const u8, base: mtl.Pipeline, rows: u32) Dispatch {
        if (h) |mh| return mh.dispatch(mh.ctx, kind, k, n, xs, src, base, rows);
        return .{ .pipe = base };
    }
};
