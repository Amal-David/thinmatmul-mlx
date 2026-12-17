// One SIMD group per row. Reuse every weight across both output columns.
uint t = thread_position_in_grid.x;
uint row = t >> 5;
uint lane = t & 31;
float2 acc = 0.0f;
for (uint j=lane; j<K; j+=32) {
    float w = float(lhs[row*K+j]);
    acc = fma(float2(w),float2(float(rhs[2*j]),float(rhs[2*j+1])),acc);
}
acc = simd_sum(acc);
if (lane==0) {
    dst[row*2] = acc.x;
    dst[row*2+1] = acc.y;
}
