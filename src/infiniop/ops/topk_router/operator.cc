#include "../../operator.h"
#include "../../handle.h"
#include "infiniop/ops/topk_router.h"

#ifdef ENABLE_CPU_API
#include "cpu/topk_router_cpu.h"
#endif
#ifdef ENABLE_METAX_API
#include "metax/topk_router_metax.h"
#endif

__C infiniStatus_t infiniopCreateTopKRouterDescriptor(
    infiniopHandle_t handle,
    infiniopTopKRouterDescriptor_t *desc_ptr,
    infiniopTensorDescriptor_t indices_desc,
    infiniopTensorDescriptor_t weights_desc,
    infiniopTensorDescriptor_t input_desc,
    size_t top_k) {

#define CREATE(CASE, NAMESPACE)                                                   \
    case CASE:                                                                    \
        return op::topk_router::NAMESPACE::Descriptor::create(                    \
            handle,                                                               \
            reinterpret_cast<op::topk_router::NAMESPACE::Descriptor **>(desc_ptr), \
            indices_desc,                                                         \
            weights_desc,                                                         \
            input_desc,                                                           \
            top_k)

    switch (handle->device) {
#ifdef ENABLE_CPU_API
        CREATE(INFINI_DEVICE_CPU, cpu);
#endif
#ifdef ENABLE_METAX_API
        CREATE(INFINI_DEVICE_METAX, metax);
#endif
    }
#undef CREATE
    return INFINI_STATUS_DEVICE_TYPE_NOT_SUPPORTED;
}

__C infiniStatus_t infiniopGetTopKRouterWorkspaceSize(infiniopTopKRouterDescriptor_t desc, size_t *size) {
#define GET(CASE, NAMESPACE)                                                                      \
    case CASE:                                                                                    \
        *size = reinterpret_cast<op::topk_router::NAMESPACE::Descriptor *>(desc)->workspaceSize(); \
        return INFINI_STATUS_SUCCESS
    switch (desc->device_type) {
#ifdef ENABLE_CPU_API
        GET(INFINI_DEVICE_CPU, cpu);
#endif
#ifdef ENABLE_METAX_API
        GET(INFINI_DEVICE_METAX, metax);
#endif
    }
#undef GET
    return INFINI_STATUS_DEVICE_TYPE_NOT_SUPPORTED;
}

__C infiniStatus_t infiniopTopKRouter(infiniopTopKRouterDescriptor_t desc, void *workspace, size_t workspace_size,
                                   void *indices, void *weights, const void *input, void *stream) {
#define CALCULATE(CASE, NAMESPACE)                                                         \
    case CASE:                                                                             \
        return reinterpret_cast<op::topk_router::NAMESPACE::Descriptor *>(desc)->calculate( \
            workspace, workspace_size, indices, weights, input, stream)

    switch (desc->device_type) {
#ifdef ENABLE_CPU_API
        CALCULATE(INFINI_DEVICE_CPU, cpu);
#endif
#ifdef ENABLE_METAX_API
        CALCULATE(INFINI_DEVICE_METAX, metax);
#endif
    }
#undef CALCULATE
    return INFINI_STATUS_DEVICE_TYPE_NOT_SUPPORTED;
}

__C infiniStatus_t infiniopDestroyTopKRouterDescriptor(infiniopTopKRouterDescriptor_t desc) {
#define DESTROY(CASE, NAMESPACE)                                                \
    case CASE:                                                                  \
        delete reinterpret_cast<op::topk_router::NAMESPACE::Descriptor *>(desc); \
        return INFINI_STATUS_SUCCESS
    switch (desc->device_type) {
#ifdef ENABLE_CPU_API
        DESTROY(INFINI_DEVICE_CPU, cpu);
#endif
#ifdef ENABLE_METAX_API
        DESTROY(INFINI_DEVICE_METAX, metax);
#endif
    }
#undef DESTROY
    return INFINI_STATUS_DEVICE_TYPE_NOT_SUPPORTED;
}
