#pragma once

#include <hip/hip_runtime.h>

// No entry is callable on an unqualified architecture. Keep a bound and a real trap for the object audit.
#define TF_NC_TRAP(name, threads) extern "C" __global__ void __launch_bounds__(threads) name() { __builtin_trap(); }
