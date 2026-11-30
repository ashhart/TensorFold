//! EXL3 small-M compact-TG V3 decode pipeline loader and row-count selector (rows <= 8, 0-ULP).
const mtl = @import("metal");

pub const max_rows: u32 = 8;
pub const threads: usize = 256;

fn tryPipe(d: mtl.Device, lib: mtl.Library, name: [:0]const u8) ?mtl.Pipeline {
    const p = mtl.Pipeline.init(d, lib, name, false) catch return null;
    if (p.maxThreads() >= threads) return p;
    p.deinit();
    return null;
}

pub const Set = struct {
    m1: ?mtl.Pipeline = null,
    m2: ?mtl.Pipeline = null,
    m4: ?mtl.Pipeline = null,
    m8: ?mtl.Pipeline = null,

    pub fn load(d: mtl.Device, lib: mtl.Library) Set {
        return .{
            .m1 = tryPipe(d, lib, "tf_exl3_units_v3_m1_1kb"),
            .m2 = tryPipe(d, lib, "tf_exl3_units_v3_m2_2kb"),
            .m4 = tryPipe(d, lib, "tf_exl3_units_v3_m4_4kb"),
            .m8 = tryPipe(d, lib, "tf_exl3_units_v3_m8_8kb"),
        };
    }

    pub fn deinit(s: *Set) void {
        if (s.m8) |p| p.deinit();
        if (s.m4) |p| p.deinit();
        if (s.m2) |p| p.deinit();
        if (s.m1) |p| p.deinit();
        s.* = .{};
    }

    /// Selects the tightest safe compact-TG pipeline for `rows` (count <= rows is guaranteed by top-8 uniqueness).
    pub fn pick(s: *const Set, rows: u32) ?mtl.Pipeline {
        if (rows == 0 or rows > max_rows) return null;
        if (rows == 1) return s.m1;
        if (rows == 2) return s.m2;
        if (rows <= 4) return s.m4;
        return s.m8;
    }
};
