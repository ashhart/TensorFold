//! Extra owned Q8 packs and top-k scratch, reserved only for the optional tensor-unit drafter.
pub fn bytes(g: anytype) usize {
    var input = g.fusion.bytes.len + g.hidden_projection.bytes.len;
    for (g.layers) |layer| {
        input += layer.attention.k.bytes.len + layer.attention.v.bytes.len;
        inline for (.{ layer.attention.q, layer.attention.k, layer.attention.v, layer.attention.o, layer.mlp.gate, layer.mlp.up, layer.mlp.down, layer.attention_conv.projection, layer.mlp_conv.projection }) |tensor| input += tensor.bytes.len;
    }
    return input / 2 + input / 32 + 266240;
}

pub fn forDevice(g: anytype, metal4: bool, tensor: bool) usize {
    return if (metal4 and tensor) bytes(g) else 0;
}
