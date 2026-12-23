//! The prompt experts' contract cases, apart from the card code so a host test joins them to the built images.

/// The expert weight formats the prompt GEMMs take.
pub const Fmt = enum { nvfp4, mxfp8 };

/// The geometries the nGEN images are built for (zig/build/xpu_contract.zig): hidden and expert width.
pub const Geo = enum {
    mini,
    tiny,
    ckpt,

    pub fn dims(geo: Geo) [2]u32 {
        return switch (geo) {
            .mini => .{ 2304, 1152 },
            .tiny => .{ 512, 256 },
            .ckpt => .{ 256, 256 },
        };
    }
};

/// What the rows are checked against: the host model of the card's arithmetic, or the decode path row by row.
pub const Mode = enum { reference, decode };
/// Planted build of one GEMM (ink2_exp_prompt.hpp ctl): kernel slot in images and its fault.
pub const Plant = enum { none, gu_p_c1, gu_p_c2, gu_p_c3, gu_s_c1, gu_s_c2, dn_p_c2, gu_m_c1, dn_m_c1 };
pub const Options = struct { fmt: Fmt, geo: Geo, mode: Mode, plant: Plant = .none };

pub const registrations = [_]Options{
    .{ .fmt = .nvfp4, .geo = .tiny, .mode = .reference },
    .{ .fmt = .mxfp8, .geo = .tiny, .mode = .reference },
    .{ .fmt = .nvfp4, .geo = .mini, .mode = .reference },
    .{ .fmt = .mxfp8, .geo = .mini, .mode = .reference },
    .{ .fmt = .nvfp4, .geo = .ckpt, .mode = .reference },
    .{ .fmt = .mxfp8, .geo = .ckpt, .mode = .reference },
    .{ .fmt = .nvfp4, .geo = .tiny, .mode = .decode },
    .{ .fmt = .mxfp8, .geo = .tiny, .mode = .decode },
    .{ .fmt = .nvfp4, .geo = .mini, .mode = .decode },
    .{ .fmt = .mxfp8, .geo = .mini, .mode = .decode },
    .{ .fmt = .nvfp4, .geo = .ckpt, .mode = .decode },
    .{ .fmt = .mxfp8, .geo = .ckpt, .mode = .decode },
    .{ .fmt = .nvfp4, .geo = .tiny, .mode = .reference, .plant = .gu_p_c1 },
    .{ .fmt = .nvfp4, .geo = .tiny, .mode = .reference, .plant = .gu_p_c2 },
    .{ .fmt = .nvfp4, .geo = .tiny, .mode = .reference, .plant = .gu_p_c3 },
    .{ .fmt = .nvfp4, .geo = .tiny, .mode = .reference, .plant = .gu_s_c1 },
    .{ .fmt = .nvfp4, .geo = .tiny, .mode = .reference, .plant = .gu_s_c2 },
    .{ .fmt = .nvfp4, .geo = .tiny, .mode = .reference, .plant = .dn_p_c2 },
    .{ .fmt = .mxfp8, .geo = .tiny, .mode = .reference, .plant = .gu_m_c1 },
    .{ .fmt = .mxfp8, .geo = .tiny, .mode = .reference, .plant = .dn_m_c1 },
};
