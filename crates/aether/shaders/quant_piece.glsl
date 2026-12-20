// One 32-value piece of x to 8 bits, as quant_x.comp stores it (read that
// first): the 32 codes in `a` and `b`, d's bits and the codes' two sums in
// `c`. `pairs`: the codes in the order of a nibble word's masked halves.
// Shared by quant_x.comp and the steps that end in quantizing their result
// (norm_add_quant.comp, geglu_quant.comp).

// gguf-py's np_roundf: half away from zero.
ivec4 roundf(vec4 v) {
    vec4 a = abs(v), f = floor(a);
    return ivec4(sign(v) * (f + floor(2.0 * (a - f))));
}

void quant_piece(vec4 v[8], bool pairs, out uvec4 a, out uvec4 b, out uvec4 c) {
    vec4 m = vec4(0.0);
    for (uint k = 0; k < 8; k++) m = max(m, abs(v[k]));
    float d = max(max(m.x, m.y), max(m.z, m.w)) / 127.0;
    float inv = d == 0.0 ? 0.0 : 1.0 / d;
    uint w[8];
    int s[2] = int[2](0, 0);
    ivec4 qv[8];
    for (uint k = 0; k < 8; k++) {
        qv[k] = roundf(v[k] * inv);
        s[k / 4] += qv[k].x + qv[k].y + qv[k].z + qv[k].w;
    }
    for (uint k = 0; k < 8; k++) {
        ivec4 q = qv[k];
        if (pairs) {
            ivec4 e = qv[k & ~1u], o = qv[k | 1u];
            q = (k & 1u) == 0 ? ivec4(e.x, e.z, o.x, o.z) : ivec4(e.y, e.w, o.y, o.w);
        }
        uvec4 u = uvec4(q) & 255u;
        w[k] = u.x | u.y << 8 | u.z << 16 | u.w << 24;
    }
    a = uvec4(w[0], w[1], w[2], w[3]);
    b = uvec4(w[4], w[5], w[6], w[7]);
    c = uvec4(floatBitsToUint(d), uint(s[0]), uint(s[1]), 0);
}
