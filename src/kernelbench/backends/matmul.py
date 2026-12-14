"""CANN 9.0.1 multi-core FP32 ND Matmul support for the Host generator."""
from .spec import MatmulTiling


MATMUL_HELPER = """#include "tiling/tiling_api.h"

// Use the SDK's M/N partition, without split-K partial sums.
static bool ConfigureMatmul(const platform_ascendc::PlatformAscendC& platform,
                            int32_t m, int32_t n, int32_t k, bool transA, bool transB,
                            bool bias, uint32_t maxBlocks, optiling::TCubeTiling& cube) {
    using namespace matmul_tiling;
    MultiCoreMatmulTiling api(platform);
    const uint32_t cap = std::min(maxBlocks, platform.GetCoreNumAic());
    if (cap == 0 || api.SetDim(cap) < 0) return false;
    api.EnableMultiCoreSplitK(false);
    if (api.SetAType(TPosition::GM, CubeFormat::ND, DataType::DT_FLOAT, transA) < 0 ||
        api.SetBType(TPosition::GM, CubeFormat::ND, DataType::DT_FLOAT, transB) < 0 ||
        api.SetCType(TPosition::GM, CubeFormat::ND, DataType::DT_FLOAT) < 0 ||
        api.SetBiasType(TPosition::GM, CubeFormat::ND, DataType::DT_FLOAT) < 0 ||
        api.SetOrgShape(m, n, k) < 0 || api.SetShape(m, n, k) < 0 ||
        api.EnableBias(bias) < 0 || api.SetBufferSpace(-1, -1, -1) < 0 ||
        api.GetTiling(cube) != 0) return false;
    const int64_t rows = cube.get_singleCoreM();
    const int64_t cols = cube.get_singleCoreN();
    return rows > 0 && cols > 0 && cube.get_singleCoreK() == k &&
           (m + rows - 1) / rows * ((n + cols - 1) / cols) == cube.get_usedCoreNum() &&
           cube.get_usedCoreNum() <= cap;
}
"""


def render_matmul_setup(mm: MatmulTiling) -> str:
    """Validate actual shapes and derive the logical M/N grid at launch."""
    bias_guard = ""
    if mm.bias is not None:
        bias_guard = f"""
    const auto* bias = context->GetInputShape({mm.bias});
    if (!bias || bias->GetOriginShape().GetDimNum() != 1 ||
        bias->GetOriginShape().GetDim(0) != n) return ge::GRAPH_FAILED;
"""
    return f"""
    const auto* a = context->GetInputShape({mm.a});
    const auto* b = context->GetInputShape({mm.b});
    const auto* c = context->GetOutputShape(0);
    if (!a || !b || !c || !context->GetPlatformInfo()) return ge::GRAPH_FAILED;
    const auto& lhs = a->GetOriginShape();
    const auto& rhs = b->GetOriginShape();
    const auto& dst = c->GetOriginShape();
    if (lhs.GetDimNum() != 2 || rhs.GetDimNum() != 2 || dst.GetDimNum() != 2)
        return ge::GRAPH_FAILED;
    const int64_t m = lhs.GetDim({int(mm.transpose_a)});
    const int64_t k = lhs.GetDim({int(not mm.transpose_a)});
    const int64_t n = rhs.GetDim({int(not mm.transpose_b)});
    if (m < 1 || n < 1 || k < 1 || m > INT32_MAX || n > INT32_MAX || k > INT32_MAX ||
        k != rhs.GetDim({int(mm.transpose_b)}) || dst.GetDim(0) != m || dst.GetDim(1) != n)
        return ge::GRAPH_FAILED;
{bias_guard}
    platform_ascendc::PlatformAscendC platform(context->GetPlatformInfo());
    if (!ConfigureMatmul(platform, m, n, k, {str(mm.transpose_a).lower()},
                         {str(mm.transpose_b).lower()}, {str(mm.bias is not None).lower()},
                         block_dim, tiling.cube)) return ge::GRAPH_FAILED;
    context->SetBlockDim(tiling.cube.get_usedCoreNum());
    auto* sizes = context->GetWorkspaceSizes(1);
    const uint64_t system_bytes = platform.GetLibApiWorkSpaceSize();
    if (!sizes || user_bytes > INT64_MAX - system_bytes) return ge::GRAPH_FAILED;
    sizes[0] = system_bytes + user_bytes;
    if (!context->GetRawTilingData() ||
        context->GetRawTilingData()->GetCapacity() < tiling.GetDataSize())
        return ge::GRAPH_FAILED;"""
