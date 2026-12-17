#include <mlx/mlx.h>
#include <mlx/version.h>
#include <optional>
#include <cstdio>
namespace mx = mlx::core;
struct Baseline {
    mx::array a, b;
    std::optional<mx::array> out;
};
extern "C" void *prepare(const float *a, const float *b, int n, int bits) {
    auto dtype = bits == 16 ? mx::float16 : mx::float32;
    auto *p = new Baseline{mx::astype(mx::array(a,{n,n}),dtype,mx::Device::gpu),
                           mx::astype(mx::array(b,{n,2}),dtype,mx::Device::gpu),{}};
    mx::eval(p->a,p->b);
    return p;
}
extern "C" void run_mlx(void *ctx) {
    auto &p = *static_cast<Baseline *>(ctx);
    p.out.emplace(mx::matmul(p.a,p.b,mx::Device::gpu));
    mx::eval(*p.out);
}
extern "C" const float *read_mlx(void *ctx) {
    auto &p = *static_cast<Baseline *>(ctx);
    auto result = mx::astype(*p.out,mx::float32);
    mx::eval(result);
    p.out = result;
    return p.out->data<float>();
}
extern "C" void release_mlx(void *ctx) { delete static_cast<Baseline *>(ctx); }
extern "C" void print_version() { fprintf(stderr,"MLX %s\n",std::string(mx::version()).c_str()); }
