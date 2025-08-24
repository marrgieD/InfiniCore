#ifndef __INFINIOP_TOPK_ROUTER_API_H__
#define __INFINIOP_TOPK_ROUTER_API_H__

#include "../operator_descriptor.h"

// 为新的 TopKRouter 算子定义一个描述符类型
typedef struct InfiniopDescriptor *infiniopTopKRouterDescriptor_t;

/**
 * @brief 创建 TopKRouter 算子描述符
 *
 * @param handle        硬件句柄
 * @param desc_ptr      指向将被初始化的算子描述符的指针
 * @param indices_desc  输出张量 topk_indices 的描述符. 形状: [num_tokens, top_k]
 * @param weights_desc  输出张量 topk_weights 的描述符. 形状: [num_tokens, top_k]
 * @param input_desc    输入张量 input (即gating scores) 的描述符. 形状: [num_tokens, num_experts]
 * @param top_k         每个 token 激活的专家数量
 */
__C __export infiniStatus_t infiniopCreateTopKRouterDescriptor(
    infiniopHandle_t handle,
    infiniopTopKRouterDescriptor_t *desc_ptr,
    infiniopTensorDescriptor_t indices_desc,
    infiniopTensorDescriptor_t weights_desc,
    infiniopTensorDescriptor_t input_desc,
    size_t top_k);

/**
 * @brief 获取TopKRouter算子计算所需的工作空间大小
 */
__C __export infiniStatus_t infiniopGetTopKRouterWorkspaceSize(
    infiniopTopKRouterDescriptor_t desc,
    size_t *size);

/**
 * @brief 执行TopKRouter计算 (Softmax + TopK)
 *
 * @param desc          TopKRouter算子描述符
 * @param workspace     工作空间指针
 * @param workspace_size 工作空间大小
 * @param indices       输出张量 topk_indices 的数据指针 (类型应为 int32_t*)
 * @param weights       输出张量 topk_weights 的数据指针
 * @param input         输入张量 input (gating scores) 的数据指针
 * @param stream        计算流
 */
__C __export infiniStatus_t infiniopTopKRouter(
    infiniopTopKRouterDescriptor_t desc,
    void *workspace,
    size_t workspace_size,
    void *indices,
    void *weights,
    const void *input,
    void *stream);

/**
 * @brief 销毁TopKRouter算子描述符
 */
__C __export infiniStatus_t infiniopDestroyTopKRouterDescriptor(
    infiniopTopKRouterDescriptor_t desc);

#endif // __INFINIOP_TOPK_ROUTER_API_H__
