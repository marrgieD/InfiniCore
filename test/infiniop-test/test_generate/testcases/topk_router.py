import numpy as np
from typing import List
# 引入和rms_norm.py一样的测试框架库
from .. import InfiniopTestWriter, InfiniopTestCase, np_dtype_to_ggml

# PyTorch是生成标准答案最可靠的工具
import torch

def topk_router(input_scores: np.ndarray, top_k: int) -> (np.ndarray, np.ndarray):
    """
    使用torch计算topk_router的标准答案
    Args:
        input_scores: 输入的路由分数张量, 形状为 [num_tokens, num_experts]
        top_k: 需要选出的专家数量
    Returns:
        topk_indices: 选出的专家索引, 形状为 [num_tokens, top_k]
        topk_weights: 对应的归一化权重, 形状为 [num_tokens, top_k]
    """
    # 1. 将numpy输入转为torch tensor
    scores_tensor = torch.from_numpy(input_scores.astype(np.float32))
    
    # 2. 用torch.softmax计算概率
    probabilities = torch.softmax(scores_tensor, dim=-1)
    
    # 3. 用torch.topk计算索引和权重
    weights, indices = torch.topk(probabilities, top_k, dim=-1)
    
    # 4. 将结果转回numpy数组并返回
    return indices.numpy().astype(np.int32), weights.numpy().astype(input_scores.dtype)

class TopKRouterTestCase(InfiniopTestCase):
    def __init__(
        self,
        input_tensor: np.ndarray,
        top_k: int,
    ):
        super().__init__("topk_router")
        self.input = input_tensor
        self.top_k = top_k
        
    def write_test(self, test_writer: "InfiniopTestWriter"):
        super().write_test(test_writer)
        
        # 写入算子的属性 (top_k)
        test_writer.add_uint64(test_writer.gguf_key("top_k"), self.top_k)
        
        # 写入输入张量
        test_writer.add_tensor(
            test_writer.gguf_key("input"),
            self.input,
            raw_dtype=np_dtype_to_ggml(self.input.dtype),
        )
        
        # 计算标准答案
        ans_indices, ans_weights = topk_router(self.input, self.top_k)
        
        # 写入标准答案张量，供C++侧进行对比
        test_writer.add_tensor(
            test_writer.gguf_key("ans_indices"),
            ans_indices,
            raw_dtype=np_dtype_to_ggml(ans_indices.dtype),
        )
        test_writer.add_tensor(
            test_writer.gguf_key("ans_weights"),
            ans_weights,
            raw_dtype=np_dtype_to_ggml(ans_weights.dtype),
        )

        # 预先定义好输出张量的元信息，方便C++侧创建Tensor
        # 虽然是空张量，但shape和dtype信息会被写入gguf
        output_indices = np.empty(ans_indices.shape, dtype=ans_indices.dtype)
        output_weights = np.empty(ans_weights.shape, dtype=ans_weights.dtype)
        test_writer.add_tensor(
            test_writer.gguf_key("indices"),
            output_indices,
            raw_dtype=np_dtype_to_ggml(output_indices.dtype)
        )
        test_writer.add_tensor(
            test_writer.gguf_key("weights"),
            output_weights,
            raw_dtype=np_dtype_to_ggml(output_weights.dtype)
        )


if __name__ == "__main__":
    test_writer = InfiniopTestWriter("topk_router.gguf")
    test_cases = []

    # 定义各种测试场景
    _TEST_CASES_ = [
        # (num_tokens, num_experts, top_k)
        (1, 8, 2),
        (16, 8, 2),
        (128, 8, 4),
        (1024, 64, 8),
    ]
    _TENSOR_DTYPES_ = [np.float32, np.float16]

    for dtype in _TENSOR_DTYPES_:
        for num_tokens, num_experts, top_k in _TEST_CASES_:
            input_tensor = np.random.randn(num_tokens, num_experts).astype(dtype)
            test_case = TopKRouterTestCase(
                input_tensor=input_tensor,
                top_k=top_k
            )
            test_cases.append(test_case)

    test_writer.add_tests(test_cases)
    test_writer.save()

