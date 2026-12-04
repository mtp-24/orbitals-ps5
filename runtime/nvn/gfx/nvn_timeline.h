// A timeline of the frame's wait chain for offline analysis (NXRT_NVN_TIMELINE=1, off by default): recordings, submissions, the translation workers'
// spans, fences and the game's sync waits, each with the time and the thread. Recorded in short windows (TL_LEN_S every TL_EVERY_S from TL_FROM_S)
// into a preallocated ring without a lock, written to <exe dir>/timeline.txt once the last window has passed (nvn_tl_poll, on the translation thread)
#pragma once
#include <stdint.h>
enum {
    TL_SUBMIT = 1,   // a: seq  b: lists  c: queue serial
    TL_SUBLIST,      // a: seq  b: list handle  c: index
    TL_QFENCE,       // a: sync  b: value (AQ_SEQ | seq while queued)
    TL_OP_BEGIN,     // worker 0 takes an op. a: seq  b: kind (1 submit, 2 present)  c: lists it translates (fewer when split)
    TL_OP_END,       // a: seq  b: kind
    TL_SPLIT,        // a: seq  b: draws and dispatches in all  c: before the cut (0: not split)
    TL_W1_BEGIN,     // a worker k >= 1 takes a piece of a split. a: seq, b: k
    TL_W1_WALKED,    // a: seq (its state walk over the first half is done)
    TL_W1_END,       // a: seq
    TL_DONE,         // an op counts as done. a: seq  b: timeline value
    TL_WAIT_BEGIN,   // a game thread's nvnSyncWait. a: sync  b: its kind << 62 | value  c: timeout
    TL_WAIT_TR,      // its translation part is over. a: sync
    TL_WAIT_END,     // a: sync  b: result
    TL_BEGINREC,     // a: command buffer
    TL_ENDREC,       // a: command buffer  b: handle  c: bytes recorded
    TL_CBFENCE,      // the replay meets a fence recorded in a command buffer. a: sync
    TL_PUBLISH,      // a commit fences a sync. a: sync  b: value
};
extern volatile int g_tl_state;   // 0 not started or off, 1 inside a window, 2 between windows, 3 written
void nvn_tl_(int type, uint64_t a, uint64_t b, uint64_t c);
void nvn_tl_poll(void);
#define NVN_TL(t, a, b, c) do { if (__builtin_expect(g_tl_state == 1, 0)) nvn_tl_((t), (uint64_t)(a), (uint64_t)(b), (uint64_t)(c)); } while (0)
