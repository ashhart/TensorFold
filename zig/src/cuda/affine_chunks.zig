//! Row chunks for affine decode projections, shared by production dispatch and qualification.

pub const decode_rows_per_tile: usize = 16;

pub const Chunk = struct { x: u64, xs: u64, out: u64, rows: usize };

pub const ProjectionChunks = struct {
    x: u64,
    xs: u64,
    out: u64,
    rows: usize,
    n: usize,
    k: usize,
    tile: usize,
    at: usize = 0,

    pub fn init(x: u64, xs: u64, out: u64, rows: usize, n: usize, k: usize, tile: usize) error{InvalidChunkGeometry}!ProjectionChunks {
        if (rows > 0 and (n == 0 or k == 0 or k % 64 != 0 or tile == 0)) return error.InvalidChunkGeometry;
        return .{ .x = x, .xs = xs, .out = out, .rows = rows, .n = n, .k = k, .tile = tile };
    }

    pub fn next(chunks: *ProjectionChunks) ?Chunk {
        if (chunks.at >= chunks.rows) return null;
        const at = chunks.at;
        const rows = @min(chunks.tile, chunks.rows - at);
        chunks.at += rows;
        return .{
            .x = chunks.x + @as(u64, @intCast(at * chunks.k * 2)),
            .xs = chunks.xs + @as(u64, @intCast(at * (chunks.k / 64) * 4)),
            .out = chunks.out + @as(u64, @intCast(at * chunks.n * 2)),
            .rows = rows,
        };
    }
};
