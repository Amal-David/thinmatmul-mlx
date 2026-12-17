#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <math.h>
#include <time.h>
#include <stdio.h>
#include <stdlib.h>

extern void *prepare(const float *, const float *, int, int);
extern void run_mlx(void *);
extern const float *read_mlx(void *);
extern void release_mlx(void *);
extern void print_version(void);
enum { RUNS=31 };
typedef id<MTLComputePipelineState> Pipeline;
typedef id<MTLBuffer> Buffer;
static void check(BOOL ok, NSString *msg) {
    if (!ok) { NSLog(@"%@",msg); exit(1); }
}
static Pipeline pipeline(id<MTLDevice> dev, id<MTLLibrary> lib, NSString *name, int bits) {
    NSError *err = nil;
    id<MTLFunction> f = [lib newFunctionWithName:[name stringByAppendingFormat:@"%d",bits]];
    check(f!=nil,name);
    Pipeline p = [dev newComputePipelineStateWithFunction:f error:&err];
    check(p!=nil,err.description);
    check(p.threadExecutionWidth==32 && p.maxTotalThreadsPerThreadgroup>=256,
          @"Requires 32-wide SIMD and 256 threads per group");
    return p;
}
static double metal(id<MTLCommandQueue> queue, Pipeline main, Pipeline finish,
                    Buffer a, Buffer b, Buffer out, Buffer partial, unsigned n) {
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:main];
    [enc setBuffer:a offset:0 atIndex:0];
    [enc setBuffer:b offset:0 atIndex:1];
    [enc setBuffer:(finish ? partial : out) offset:0 atIndex:2];
    [enc setBytes:&n length:sizeof n atIndex:3];
    MTLSize rows = MTLSizeMake(n/8,1,1), group = MTLSizeMake(256,1,1);
    MTLSize first = finish ? MTLSizeMake(n/32,n/16,1) : rows;
    [enc dispatchThreadgroups:first threadsPerThreadgroup:group];
    if (finish) {
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        [enc setComputePipelineState:finish];
        [enc setBuffer:partial offset:0 atIndex:0];
        [enc setBuffer:out offset:0 atIndex:2];
        [enc dispatchThreadgroups:rows threadsPerThreadgroup:group];
    }
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    check(cb.status==MTLCommandBufferStatusCompleted,cb.error.description);
    return (cb.GPUEndTime-cb.GPUStartTime)*1e3;
}
static int compare(const void *x,const void *y) {
    double a=*(const double*)x,b=*(const double*)y;
    return (a>b)-(a<b);
}
static double median(double *v) {
    qsort(v,RUNS,sizeof(double),compare);
    return v[RUNS/2];
}
static uint32_t seed=42;
static Buffer inputs(id<MTLDevice> dev,float *host,size_t count,int bits,float scale) {
    Buffer x=[dev newBufferWithLength:count*(bits/8) options:MTLResourceStorageModeShared];
    check(x!=nil,@"Allocation failed");
    for(size_t i=0;i<count;i++) {
        seed ^= seed<<13; seed ^= seed>>17; seed ^= seed<<5;
        float value=((seed>>8)*0x1p-23f-1)*scale;
        if(bits==16) value=((_Float16*)x.contents)[i]=(_Float16)value;
        else ((float*)x.contents)[i]=value;
        host[i]=value;
    }
    return x;
}
static void bench(id<MTLDevice> dev,id<MTLCommandQueue> queue,id<MTLLibrary> lib,int n,int bits) {
    Pipeline pair=pipeline(dev,lib,@"pair",bits), direct=pipeline(dev,lib,@"direct",bits);
    Pipeline finish=pipeline(dev,lib,@"finish",bits);
    float *a=malloc(sizeof(float)*n*n), *b=malloc(sizeof(float)*n*2);
    check(a && b,@"Host allocation failed");
    Buffer lhs=inputs(dev,a,n*n,bits,1/sqrtf(n)),rhs=inputs(dev,b,2*n,bits,1);
    Buffer dst=[dev newBufferWithLength:2*n*(bits/8) options:MTLResourceStorageModeShared];
    Buffer tmp=[dev newBufferWithLength:(n/32)*n*2*sizeof(float) options:MTLResourceStorageModePrivate];
    check(tmp && dst,@"Output allocation failed");
    void *ctx=prepare(a,b,n,bits);
    double wall[3][RUNS],gpu[3][RUNS],error[3]={0};
    for(int round=-6;round<RUNS;round++) {
        for(int j=0;j<3;j++) @autoreleasepool {
            int mode=(j+round+6)%3;
            double deviceTime=0;
            uint64_t start=clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
            if(!mode) run_mlx(ctx);
            else deviceTime=metal(queue,mode==1?pair:direct,mode==1?finish:nil,lhs,rhs,dst,tmp,n);
            double elapsed=(clock_gettime_nsec_np(CLOCK_UPTIME_RAW)-start)*1e-6;
            if(round>=0) {
                wall[mode][round]=elapsed;
                gpu[mode][round]=deviceTime;
            }
            if(round==-6) {
                const float *ref=mode?NULL:read_mlx(ctx);
                for(int i=0;i<2*n;i++) {
                    double sum=0;
                    for(int k=0;k<n;k++) sum+=(double)a[(i/2)*n+k]*b[k*2+i%2];
                    double value=ref?ref[i]:(bits==16?((_Float16*)dst.contents)[i]:((float*)dst.contents)[i]);
                    check(isfinite(value),@"Non-finite output");
                    error[mode]=fmax(error[mode],fabs(sum-value));
                }
                check(error[mode]<(bits==16?0.005:0.001),
                      [NSString stringWithFormat:@"Accuracy failure n=%d mode=%d error=%g",n,mode,error[mode]]);
            }
        }
    }
    double base=median(wall[0]);
    const char *names[]={"mlx","pair","direct"};
    for(int i=0;i<3;i++) {
        double ms=median(wall[i]);
        printf("%d,%d,%s,%.6f,",n,bits,names[i],ms);
        if(i) printf("%.6f",median(gpu[i]));
        printf(",%.4f,%.8g\n",base/ms,error[i]);
    }
    fflush(stdout);
    release_mlx(ctx);
    free(a); free(b);
}
int main(void) {
    @autoreleasepool {
        id<MTLDevice> dev=MTLCreateSystemDefaultDevice();
        check(dev!=nil,@"No accessible Metal device. Cannot run GPU benchmark.");
        NSLog(@"%@",dev.name);
        print_version();
        NSError *err=nil;
        id<MTLLibrary> lib=[dev newLibraryWithURL:[NSURL fileURLWithPath:@"build/kernels.metallib"] error:&err];
        check(lib!=nil,err.description);
        id<MTLCommandQueue> queue=[dev newCommandQueue];
        check(queue!=nil,@"No Metal queue");
        puts("n,bits,method,wall_ms,gpu_ms,speedup_vs_mlx,max_abs_error");
        for(int bits=16;bits<=32;bits*=2)
            for(int n=512;n<=8192;n*=2) @autoreleasepool { bench(dev,queue,lib,n,bits); }
    }
    return 0;
}
