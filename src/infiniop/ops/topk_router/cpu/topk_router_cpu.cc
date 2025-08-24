#include "topk_router_cpu.h"
#include "../../../devices/cpu/common_cpu.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace op::topk_router::cpu {

Descriptor::~Descriptor() {}

// create函数，严格模仿rms_norm
infiniStatus_t Descriptor::create(
    infiniopHandle_t handle,
    Descriptor **desc_ptr,
    infiniopTensorDescriptor_t indices_desc,
    infiniopTensorDescriptor_t weights_desc,
    infiniopTensorDescriptor_t input_desc,
    size_t top_k) {
    // auto result = TopKRouterInfo::create(indices_desc, weights_desc, input_desc, top_k);
    // CHECK_RESULT(result);
    // *desc_ptr = new Descriptor(nullptr, result.take(), 0, handle->device, handle->device_id);
    // return INFINI_STATUS_SUCCESS;
        auto result = TopKRouterInfo::create(indices_desc, weights_desc, input_desc, top_k);
    if (!result) {
        fprintf(stderr, "[Descriptor::create][CPU] create failed, status=%d\n", (int)result.status());
        return result.status();
    }
    *desc_ptr = new Descriptor(nullptr, result.take(), 0, handle->device, handle->device_id);
    return INFINI_STATUS_SUCCESS;
}

// 实际的计算kernel (这部分逻辑是正确的，保持不变)
template <typename T>
void topk_router_kernel(
    int32_t *indices_out, T *weights_out, const T *input_in,
    size_t num_tokens, size_t num_experts, size_t top_k) {
    
#pragma omp parallel for
    for (size_t i = 0; i < num_tokens; ++i) {
        const T* row_in_T = input_in + i * num_experts;
        
        std::vector<float> row_float(num_experts);
        for(size_t j = 0; j < num_experts; ++j) {
            row_float[j] = utils::cast<float>(row_in_T[j]);
        }
        
        float* row_input = row_float.data();
        
        float max_val = -std::numeric_limits<float>::infinity();
        for (size_t j = 0; j < num_experts; ++j) max_val = std::max(max_val, row_input[j]);
        
        float sum_exp = 0.0f;
        for (size_t j = 0; j < num_experts; ++j) {
            row_input[j] = std::exp(row_input[j] - max_val);
            sum_exp += row_input[j];
        }
        float inv_sum_exp = 1.0f / (sum_exp + 1e-20f);
        for (size_t j = 0; j < num_experts; ++j) {
            row_input[j] *= inv_sum_exp;
        }

        std::vector<std::pair<float, int32_t>> indexed_row(num_experts);
        for(size_t j = 0; j < num_experts; ++j) {
            indexed_row[j] = {row_input[j], (int32_t)j};
        }

        std::partial_sort(indexed_row.begin(), indexed_row.begin() + top_k, indexed_row.end(), std::greater<std::pair<float, int32_t>>());
        
        for(size_t k = 0; k < top_k; ++k) {
            weights_out[i * top_k + k] = utils::cast<T>(indexed_row[k].first);
            indices_out[i * top_k + k] = indexed_row[k].second;
        }
    }
}

// 【核心修正】: calculate函数，严格模仿rms_norm的if-else if结构
infiniStatus_t Descriptor::calculate(
    void *workspace, size_t workspace_size,
    void *indices, void *weights, const void *input,
    void *stream) const {

    auto num_tokens = _info.input_shape[0];
    auto num_experts = _info.input_shape[1];

    if (_info.dtype == INFINI_DTYPE_F32) {
        topk_router_kernel((int32_t*)indices, (float*)weights, (const float*)input, num_tokens, num_experts, _info.top_k);
    } else if (_info.dtype == INFINI_DTYPE_F16) {
        topk_router_kernel((int32_t*)indices, (fp16_t*)weights, (const fp16_t*)input, num_tokens, num_experts, _info.top_k);
    } else if (_info.dtype == INFINI_DTYPE_BF16) {
        topk_router_kernel((int32_t*)indices, (bf16_t*)weights, (const bf16_t*)input, num_tokens, num_experts, _info.top_k);
    } else {
        return INFINI_STATUS_BAD_TENSOR_DTYPE;
    }

    return INFINI_STATUS_SUCCESS;
}
} // namespace op::topk_router::cpu
