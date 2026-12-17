// One 256-thread group per 16 x 32 tile. Each half-SIMD handles one row.
uint t = thread_position_in_threadgroup.x;
uint i = t >> 4, j = t & 15;
uint row = threadgroup_position_in_grid.y * 16;
uint tile = threadgroup_position_in_grid.x;
uint k = tile * 32;
threadgroup float bt[16][17];
threadgroup float4 trans[16][17];
float a = float(lhs[(row+i)*K+k+j]);
bt[i][j] = float(lhs[(row+i)*K+k+16+j]);
threadgroup_barrier(mem_flags::mem_threadgroup);
float b = bt[j][i];
float x = float(rhs[2*(k+j)]);
float y = float(rhs[2*(k+j)+1]);
float u = float(rhs[2*(k+16+i)]);
float v = float(rhs[2*(k+16+i)+1]);
float p = a*(x+v), q = b*(y+u), r = (a+b)*(y+v);
trans[i][j] = float4(q,r-p,b,a);
threadgroup_barrier(mem_flags::mem_threadgroup);
float4 f = float4(p,r-q,a,b);
float4 g = trans[j][i];
for (ushort d=8; d>0; d>>=1) {
    f += simd_shuffle_xor(f,d);
    g += simd_shuffle_xor(g,d);
}
if (j==0) {
    float xi = float(rhs[2*(k+i)]);
    float yi = float(rhs[2*(k+i)+1]);
    uint outidx = ((row+i)*(K/32)+tile)*2;
    dst[outidx] = (f.x-f.z*v)+(g.x-g.z*yi);
    dst[outidx+1] = (f.y-(f.z+f.w)*v+f.w*u)+(g.y-(g.z+g.w)*yi+g.w*xi);
}
