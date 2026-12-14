//! Compiles codec_net.zig, tts.zig, forward.zig and weight_names.zig schedules over every backend's bindings.
const d3 = @import("drama3");

comptime {
    const C = d3.codec.Codec;
    for (.{ &C.load, &C.fork, &C.poison, &C.destroy, &C.reset, &C.decode, &C.encode }) |f| _ = f;
    const T = d3.tts.Tts;
    for (.{ &T.create, &T.fork, &T.destroy, &T.encodeWav, &T.flush, &T.speak }) |f| _ = f;
    const O = d3.tts.CodecOnly;
    for (.{ &O.open, &O.close, &O.decode, &O.encode, &O.weightBytes }) |f| _ = f;
    const F = d3.forward;
    _ = &F.laneBB;
    _ = &F.laneTW;
    _ = &F.backboneLayer;
    _ = &F.towerLayer;
    _ = &F.enqueueFrame;
    _ = &F.enqueueFrameGuided;
    _ = &d3.weights.load;
}
