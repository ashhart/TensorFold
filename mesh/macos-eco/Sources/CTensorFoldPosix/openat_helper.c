// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 TensorFold Contributors

#include "CTensorFoldPosix.h"

#include <fcntl.h>

int tf_openat_mode(int dir_fd, const char *path, int flags, mode_t mode) {
    return openat(dir_fd, path, flags, (unsigned int)mode);
}
