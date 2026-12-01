/* What MSVC-style __try did in the ported files, for GCC: a read of memory that may not be mapped. nvn_guard_cur holds a __builtin_setjmp buffer while
   the guarded code runs; the vectored handler in nvn_host.c continues there on an access violation. */
#pragma once
#include "swr_tls.h"
/* the buffer lives in the thread's own block (swr_tls.h): a thread-local here was two calls into libkernel per guarded read */
#define NVN_GUARDED(fail) void *gb_[5]; swr_tls *const gt_ = swr_tls_get(); if (__builtin_setjmp(gb_)) { gt_->guard = 0; fail; } gt_->guard = gb_;
#define NVN_GUARD_END() (gt_->guard = 0)
