//! MiniMax-M3.1's forward layer schedule over a backend binding `b`, shared by CUDA and Metal.
const std = @import("std");

/// A forward's launches: embed, images, the input norm, every layer's attention and feed-forward, then the head.
pub fn run(b: anytype) !void {
    try b.embed();
    try b.images();
    try b.inputNorm();
    const last = b.layers() - 1;
    for (0..b.layers()) |i| {
        // `b.tail()` is a prompt tail's first read row: earlier rows write caches but nothing reads them
        const from: usize = if (i == last) b.tail() else 0;
        try b.attnInputs(i);
        try b.attend(i, from);
        if (b.rows() > from) {
            try b.attnOut(i, from);
            try b.feedForward(i, from);
        }
        try b.afterLayer(i);
    }
    try b.finish();
}
