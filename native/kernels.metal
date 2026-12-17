#include <metal_stdlib>
using namespace metal;
#define INPUTS(T) device const T *lhs [[buffer(0)]], device const T *rhs [[buffer(1)]]
#define WIDTH constant uint &K [[buffer(3)]]
#define GROUP uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]], uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]]
#define POS uint3 thread_position_in_grid [[thread_position_in_grid]]
kernel void pair32(INPUTS(float), device float *dst [[buffer(2)]], WIDTH, GROUP) {
#include "../pair.metal"
}
kernel void pair16(INPUTS(half), device float *dst [[buffer(2)]], WIDTH, GROUP) {
#include "../pair.metal"
}
kernel void direct32(INPUTS(float), device float *dst [[buffer(2)]], WIDTH, POS) {
#include "../direct.metal"
}
kernel void direct16(INPUTS(half), device half *dst [[buffer(2)]], WIDTH, POS) {
#include "../direct.metal"
}
inline float2 reduce_row(device const float2 *partial, uint K, uint t) {
    uint row = t / 32, lane = t % 32;
    float2 total = 0;
    for (uint j=lane; j<K/32; j+=32)
        total += partial[row*(K/32)+j];
    return simd_sum(total);
}
#define REDUCE(T) device const float2 *partial [[buffer(0)]], device T *dst [[buffer(2)]], WIDTH, POS
kernel void finish32(REDUCE(float2)) {
    uint t = thread_position_in_grid.x;
    float2 result = reduce_row(partial,K,t);
    if (t%32==0) dst[t/32] = result;
}
kernel void finish16(REDUCE(half2)) {
    uint t = thread_position_in_grid.x;
    float2 result = reduce_row(partial,K,t);
    if (t%32==0) dst[t/32] = half2(result);
}
