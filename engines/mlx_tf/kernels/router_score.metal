#include <metal_stdlib>
using namespace metal;

// A router score as its sort key: NaN goes below every number, told by its bits since macOS 14 compiles with fast math.
static inline float router_score(float v) {
  return (as_type<uint>(v) & 0x7FFFFFFFu) > 0x7F800000u ? -INFINITY : v;
}
