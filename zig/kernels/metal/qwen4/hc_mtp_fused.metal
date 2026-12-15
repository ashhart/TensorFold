// Fused hyper-connection and MTP draft kernels; the build splices the shared weight-only header at the marker.
#include <metal_stdlib>
using namespace metal;
#define TF_INLINE inline
#define TF_DATA device
#define TF_INDEX ulong
#define TF_FROM_BITS as_type<float>
#define TF_TO_BITS as_type<uint>
#define TF_LDEXP ldexp
#define TF_FMA fma
#define TF_HALF(bits) float(as_type<half>(ushort(bits)))
// TF_WEIGHT_ONLY_HEADER

struct TfHcNormP { uint rows, hidden, streams; float eps; };
struct TfHcWbNormP { uint rows, hidden, streams, round_mid; float eps; uint pad0, pad1, pad2; };
struct TfHcMoeMixWbNormP { uint rows, hidden, streams, top, round_mid; float eps; uint pad0, pad1; };
struct TfHcDownInjP { uint rows, k, n_down, n_inj, format, streams, pad0, pad1; };
struct TfHcUpMixP { uint rows, hidden, k, streams, format, pad0, pad1, pad2; };
struct TfMtpRouteP { uint width, top_k, pad0, pad1; };
struct TfMtpMoeP { uint k, inter, hidden, top_k; };
struct TfMtpEmbedNormP { uint rows, hidden, group, format, tok_offset; float eps; uint pad0, pad1; };
struct TfEmbedStreamsP { uint rows, hidden, streams, group, format, use_buf, tok_offset, vocab; uint tokens[16]; };

TF_INLINE float4 tf_wo_bf4(ushort4 v) {
    return float4(tf_wo_bf(v.x), tf_wo_bf(v.y), tf_wo_bf(v.z), tf_wo_bf(v.w));
}
