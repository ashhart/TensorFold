// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 TensorFold Contributors

#ifndef CTENSORFOLD_POSIX_H
#define CTENSORFOLD_POSIX_H

#include <sys/types.h>

/// Non-variadic wrapper around POSIX `openat(2)` for safe Swift invocation on arm64/x86_64.
int tf_openat_mode(int dir_fd, const char *path, int flags, mode_t mode);

#endif // CTENSORFOLD_POSIX_H
