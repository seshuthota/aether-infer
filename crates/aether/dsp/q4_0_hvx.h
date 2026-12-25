// What every product on HVX uses (qx_hvx.h has the products), as inline
// functions: included by aether_dsp.c and by the simulator tests in
// dsp/sim/ (which run them on the PC with the SDK's hexagon-sim), so they
// need only the HVX intrinsics.
#ifndef AETHER_Q4_0_HVX_H
#define AETHER_Q4_0_HVX_H

#include "AEEStdDef.h"
#include "hexagon_types.h"
#include "hvx_hexagon_protos.h"

// Asks the L2 for `bytes` from p on (rows of 4 KB), without waiting.
static inline void prefetch(const void *p, uint32 bytes) {
    uint32 rows = (bytes + 4095) / 4096;
    Q6_l2fetch_AP((void *) p, (uint64) 4096 << 32 | 4096 << 16 | (rows > 0xffff ? 0xffff : rows));
}

static inline HVX_Vector splat_f(float f) {
    union { float f; int32 i; } u = {f};
    return Q6_V_vsplat_R(u.i);
}

// acc + (the block's sums) * (rows' scales) * (x's scale).
static inline HVX_Vector block_acc(HVX_Vector acc, HVX_Vector s, HVX_Vector scales, HVX_Vector xd) {
    return Q6_Vsf_vadd_VsfVsf(acc, Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(s), Q6_Vsf_vmpy_VsfVsf(scales, xd)));
}

#endif
