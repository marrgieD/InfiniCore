import torch
import ctypes
from ctypes import c_uint64, c_size_t
from libinfiniop import (
    LIBINFINIOP,
    TestTensor,
    get_test_devices,
    check_error,
    test_operator,
    get_args,
    debug,
    get_tolerance,
    profile_operation,
    TestWorkspace,
    InfiniDtype,
    InfiniDtypeNames,
    InfiniDeviceNames,
    infiniopOperatorDescriptor_t,
)

# ==============================================================================
#  测试用例配置
# ==============================================================================
_TEST_CASES_ = [
    # (input_shape, top_k)
    ((1, 8), 2),
    ((10, 8), 2),
    ((16, 32), 4),
    ((128, 64), 8),
]

# 测试的数据类型
_TENSOR_DTYPES = [InfiniDtype.F16, InfiniDtype.BF16, InfiniDtype.F32]

# 不同数据类型的精度容忍度
_TOLERANCE_MAP = {
    InfiniDtype.F16: {"atol": 2e-3, "rtol": 2e-3},
    InfiniDtype.BF16: {"atol": 8e-3, "rtol": 8e-3},
    InfiniDtype.F32: {"atol": 1e-6, "rtol": 1e-6},
}

DEBUG = False
PROFILE = False
NUM_PRERUN = 10
NUM_ITERATIONS = 1000

# ==============================================================================
#  标准答案计算函数 (Golden Reference)
# ==============================================================================
def topk_router(input_scores, top_k):
    """
    使用 PyTorch 计算 TopKRouter 的标准答案
    """
    # 1. 用 torch.softmax 计算概率
    probabilities = torch.softmax(input_scores.to(torch.float32), dim=-1)
    
    # 2. 用 torch.topk 找出索引和权重
    weights, indices = torch.topk(probabilities, top_k, dim=-1)
    
    return indices, weights.to(input_scores.dtype)

# ==============================================================================
#  主测试函数 (严格模仿 rms_norm.py)
# ==============================================================================
def test(
    handle,
    device,
    input_shape,
    top_k,
    dtype=InfiniDtype.F16,
    sync=None,
):
    num_tokens, num_experts = input_shape
    print(
        f"Testing TopKRouter on {InfiniDeviceNames[device]} with input_shape:{input_shape} "
        f"top_k:{top_k} dtype:{InfiniDtypeNames[dtype]}"
    )

    # 1. 创建输入和输出的 TestTensor
    # 输入张量
    input_tensor = TestTensor(input_shape, None, dtype, device, scale=1.0)
    
    # 输出张量
    output_indices_shape = (num_tokens, top_k)
    output_weights_shape = (num_tokens, top_k)
    output_indices = TestTensor(output_indices_shape, None, InfiniDtype.I32, device, mode="zeros")
    output_weights = TestTensor(output_weights_shape, None, dtype, device, mode="zeros")

    # 2. 计算标准答案
    ans_indices, ans_weights = topk_router(input_tensor.torch_tensor(), top_k)

    if sync is not None:
        sync()

    # 3. 创建 C++ 算子描述符
    descriptor = infiniopOperatorDescriptor_t()
    check_error(
        LIBINFINIOP.infiniopCreateTopKRouterDescriptor(
            handle,
            ctypes.byref(descriptor),
            output_indices.descriptor,
            output_weights.descriptor,
            input_tensor.descriptor,
            c_size_t(top_k),
        )
    )

    # 销毁描述符中的tensor信息，防止kernel直接使用 (模仿rms_norm.py)
    for tensor in [input_tensor, output_indices, output_weights]:
        tensor.destroy_desc()

    # 4. 获取并创建工作空间 (Workspace)
    workspace_size = c_uint64(0)
    check_error(
        LIBINFINIOP.infiniopGetTopKRouterWorkspaceSize(
            descriptor, ctypes.byref(workspace_size)
        )
    )
    workspace = TestWorkspace(workspace_size.value, device)

    # 5. 定义一个调用C++算子的函数
    def lib_topk_router():
        check_error(
            LIBINFINIOP.infiniopTopKRouter(
                descriptor,
                workspace.data(),
                workspace_size.value,
                output_indices.data(),
                output_weights.data(),
                input_tensor.data(),
                None, # stream
            )
        )

    # 6. 运行C++算子
    lib_topk_router()

    # 7. 对比结果
    atol, rtol = get_tolerance(_TOLERANCE_MAP, dtype)
    
    # 获取C++算子的实际输出
    actual_indices = output_indices.actual_tensor()
    actual_weights = output_weights.actual_tensor()

    if DEBUG:
        print("--- Indices ---")
        debug(actual_indices, ans_indices)
        print("--- Weights ---")
        debug(actual_weights, ans_weights, atol=atol, rtol=rtol)
    
    # 断言结果是否正确
    assert torch.equal(actual_indices, ans_indices)
    assert torch.allclose(actual_weights, ans_weights, atol=atol, rtol=rtol)

    # 8. 性能分析 (可选)
    if PROFILE:
        # fmt: off
        profile_operation("PyTorch", lambda: topk_router(input_tensor.torch_tensor(), top_k), device, NUM_PRERUN, NUM_ITERATIONS)
        profile_operation("    lib", lambda: lib_topk_router(), device, NUM_PRERUN, NUM_ITERATIONS)
        # fmt: on
    
    # 9. 销毁描述符
    check_error(LIBINFINIOP.infiniopDestroyTopKRouterDescriptor(descriptor))


# ==============================================================================
#  测试执行入口 (严格模仿 rms_norm.py)
# ==============================================================================
if __name__ == "__main__":
    args = get_args()

    # 配置测试选项
    DEBUG = args.debug
    PROFILE = args.profile
    NUM_PRERUN = args.num_prerun
    NUM_ITERATIONS = args.num_iterations

    # 执行测试
    for device in get_test_devices(args):
        test_operator(device, test, _TEST_CASES, _TENSOR_DTYPES)

    print("\033[92mTest passed!\033[0m")

