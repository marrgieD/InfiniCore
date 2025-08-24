#ifndef __TOPK_ROUTER_INFO_H__
#define __TOPK_ROUTER_INFO_H__

#include "../../../utils.h"
#include "../../tensor.h"
#include <vector>

namespace op::topk_router {

class TopKRouterInfo {
    TopKRouterInfo() = default;

public:
    infiniDtype_t dtype;
    size_t top_k;
    std::vector<size_t> input_shape;
    // 根据rms_norm模板，我们把strides也存起来，虽然暂时不用
    std::vector<ptrdiff_t> indices_strides;
    std::vector<ptrdiff_t> weights_strides;
    std::vector<ptrdiff_t> input_strides;


    static utils::Result<TopKRouterInfo> create(
        infiniopTensorDescriptor_t indices_desc,
        infiniopTensorDescriptor_t weights_desc,
        infiniopTensorDescriptor_t input_desc,
        size_t top_k) {

    fprintf(stderr, "[TopKRouterInfo::create] top_k=%zu\n", top_k);
    fprintf(stderr, "  input:  ndim=%d, dtype=%d, shape=[%zu,%zu]\n",
            (int)input_desc->ndim(), (int)input_desc->dtype(),
            input_desc->shape()[0], input_desc->shape()[1]);
    fprintf(stderr, "  weights:ndim=%d, dtype=%d, shape=[%zu,%zu]\n",
            (int)weights_desc->ndim(), (int)weights_desc->dtype(),
            weights_desc->shape()[0], weights_desc->shape()[1]);
    fprintf(stderr, "  indices:ndim=%d, dtype=%d, shape=[%zu,%zu]\n",
            (int)indices_desc->ndim(), (int)indices_desc->dtype(),
            indices_desc->shape()[0], indices_desc->shape()[1]);

        auto dtype = input_desc->dtype();
        // 参数校验，严格模仿rms_norm
        if (weights_desc->dtype() != dtype) {
            return INFINI_STATUS_BAD_TENSOR_DTYPE;
        }
        if (indices_desc->dtype() != INFINI_DTYPE_I32) {
            return INFINI_STATUS_BAD_TENSOR_DTYPE;
        }

        if (input_desc->ndim() != 2 || weights_desc->ndim() != 2 || indices_desc->ndim() != 2) {
            return INFINI_STATUS_BAD_TENSOR_SHAPE;
        }

        const auto &input_shape = input_desc->shape();
        size_t num_tokens = input_shape[0];
        size_t num_experts = input_shape[1];
        
        if (top_k == 0) {
            return INFINI_STATUS_BAD_TENSOR_SHAPE;}
        // 关键：top_k 不得大于专家数（即 input 的第二维）
        if (input_desc->ndim() < 2) {
            return INFINI_STATUS_BAD_TENSOR_SHAPE;
        }
        if (top_k > num_experts) {
            return INFINI_STATUS_BAD_TENSOR_SHAPE;
        }
        if (weights_desc->shape()[0] != num_tokens || weights_desc->shape()[1] != top_k ||
            indices_desc->shape()[0] != num_tokens || indices_desc->shape()[1] != top_k) {
            return INFINI_STATUS_BAD_TENSOR_SHAPE;
        }

        return utils::Result<TopKRouterInfo>(TopKRouterInfo{
            dtype,
            top_k,
            input_shape,
            indices_desc->strides(),
            weights_desc->strides(),
            input_desc->strides(),
        });
    }
};

} // namespace op::topk_router

#endif // __TOPK_ROUTER_INFO_H__
