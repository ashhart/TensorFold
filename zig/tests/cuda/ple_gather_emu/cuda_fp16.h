// Host stand-in for the one half-precision name gemma4_ple_gather.cu uses: an exact widening to fp32.
#pragma once
#include <cstdint>
#include <cstring>
struct __half { uint16_t x; };
inline float __half2float(__half v) {
  _Float16 h;
  std::memcpy(&h, &v.x, 2);
  return (float)h;
}
