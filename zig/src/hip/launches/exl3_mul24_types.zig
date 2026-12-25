//! POD kernel argument structs for exact-activation FP16 EXL3 mul24 (0x00DCD12D) HIP launches.

pub const max_group: usize = 4;

pub const PrepackF16GroupArgs = extern struct {
    t: [max_group]u64 = @splat(0),
    b: [max_group]u64 = @splat(0),
    stride_k: [max_group]c_longlong = @splat(0),
    n_nb: [max_group]c_int = @splat(0),
    n_k16: c_int,
    count: c_int,
};

pub const DenseF16Args = extern struct {
    xh: u64,
    t: u64,
    stride_k: c_longlong,
    stride_nb: c_longlong,
    svh: u64,
    y: u64,
    y_kind: c_int,
    m: c_int,
    k: c_int,
    n: c_int,
    m0: c_int = 0,
    m_count: c_int = 0,
    nb0: c_int = 0,
};

pub const MoeGuF16Args = extern struct {
    xg: u64,
    xu: u64,
    tg_base: u64,
    tu_base: u64,
    tg_ptrs: u64,
    tu_ptrs: u64,
    stride_e: c_longlong,
    stride_k: c_longlong,
    stride_nb: c_longlong,
    items: u64,
    item_count: u64,
    svh_g: u64,
    svh_u: u64,
    suh_d: u64,
    xd: u64,
    k: c_int,
    n: c_int,
    limit: f32,
    act_mode: c_int,
    item_start: c_int = 0,
};

pub const MoeDnF16Args = extern struct {
    xd: u64,
    td_base: u64,
    td_ptrs: u64,
    stride_e: c_longlong,
    stride_k: c_longlong,
    stride_nb: c_longlong,
    items: u64,
    item_count: u64,
    members: u64,
    svh_d: u64,
    y: u64,
    y_kind: c_int,
    k: c_int,
    d: c_int,
    item_start: c_int = 0,
};

pub const MmArgs = extern struct {
    x: u64,
    suh: u64,
    t: u64,
    stride_k: c_longlong,
    stride_nb: c_longlong,
    svh: u64,
    y: u64,
    z: u64 = 0,
    flags: u64 = 0,
    n: c_int,
    x_kind: c_int,
    y_kind: c_int,
    m: c_int,
    k: c_int,
    sk: c_int = 1,
    rot: c_int = 1,
};

pub const GroupMat = extern struct {
    suh: u64 = 0,
    t: u64 = 0,
    stride_k: c_longlong = 0,
    stride_nb: c_longlong = 0,
    svh: u64 = 0,
    y: u64 = 0,
    n: c_int = 0,
    nb_off: c_int = 0,
    k2: c_int = 8,
    _pad: c_int = 0,
};

pub const GroupArgs = extern struct {
    x: u64,
    mats: [max_group]GroupMat,
    z: u64 = 0,
    flags: u64 = 0,
    count: c_int,
    x_kind: c_int,
    y_kind: c_int,
    m: c_int,
    k: c_int,
    sk: c_int = 1,
};

pub const RotF16Args = extern struct {
    x: u64,
    suh: [max_group]u64 = @splat(0),
    xh: [max_group]u64 = @splat(0),
    count: c_int,
    x_kind: c_int,
    m: c_int,
    k: c_int,
};

pub const PrF16Mat = extern struct {
    xh: u64 = 0,
    t: u64 = 0,
    stride_k: c_longlong = 0,
    stride_nb: c_longlong = 0,
    svh: u64 = 0,
    y: u64 = 0,
    n: c_int = 0,
    nb_off: c_int = 0,
    k2: c_int = 8,
    _pad: c_int = 0,
};

pub const PrF16Args = extern struct {
    mat: PrF16Mat,
    z: u64 = 0,
    flags: u64 = 0,
    y_kind: c_int,
    m: c_int,
    k: c_int,
    sk: c_int = 1,
};

pub const PrF16GroupArgs = extern struct {
    mats: [max_group]PrF16Mat = @splat(.{}),
    z: u64 = 0,
    flags: u64 = 0,
    count: c_int,
    y_kind: c_int,
    m: c_int,
    k: c_int,
    sk: c_int = 1,
};
