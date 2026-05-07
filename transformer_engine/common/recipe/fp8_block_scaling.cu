/*************************************************************************
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See LICENSE for license information.
 ************************************************************************/

/**
 * @file fp8_block_scaling.cu
 * @brief FP8 块级缩放量化的 CUDA kernel 实现。
 *
 * 本文件实现 FP8 块级缩放（block scaling）量化的两个核心 CUDA kernel：
 *   1. fp8_block_scaling_compute_partial_amax_kernel：计算输入张量每个块的绝对值最大值（amax）。
 *   2. fp8_block_scaling_partial_cast_kernel：使用计算好的缩放因子，将输入张量量化为 FP8 格式。
 *
 * 核心思想：将张量划分为固定大小的 tile（128x128），每个 tile 独立计算缩放因子，
 * 然后使用该缩放因子将该 tile 内的数据量化为 FP8。
 */

#include <transformer_engine/recipe.h>

#include <cassert>

#include "../common.h"
#include "../utils.cuh"

namespace transformer_engine {
namespace fp8_block_scaling_recipe {

/**
 * @brief tile（块）的维度，即每个块的大小为 kTileDim x kTileDim。
 * 每个块对应一个缩放因子。
 */
constexpr int kTileDim = 128;

/**
 * @brief 每个 thread block 中的线程数。
 * 256 个线程分布在 8 个 warp 中（每个 warp 32 线程）。
 */
constexpr int kThreadsPerBlock = 256;

/**
 * @brief 计算部分张量的每个 tile 内的绝对值最大值（amax）的 kernel。
 *
 * 这个 kernel 处理输入张量中 [start_offset, start_offset + len) 范围内的元素，
 * 将输入张量划分为 kTileDim x kTileDim 的 tile，计算每个 tile 内部的最大绝对值。
 * amax 将用于后续量化过程中的缩放因子计算。
 *
 * @tparam IType 输入数据类型（如 float16, bfloat16 等非 FP8 类型）
 * @param input      输入张量指针
 * @param amax_ptr   输出 amax 张量指针（float 类型）
 * @param amax_stride_h  amax 张量在行方向上的 stride
 * @param amax_stride_w  amax 张量在列方向上的 stride
 * @param h          逻辑张量的高度（行数）
 * @param w          逻辑张量的宽度（列数）
 * @param start_offset  当前分片的起始偏移量
 * @param len        当前分片的元素总数（input 张量的 numel）
 */
template <typename IType>
__global__ void __launch_bounds__(kThreadsPerBlock)
    fp8_block_scaling_compute_partial_amax_kernel(const IType *input, float *amax_ptr,
                                                  const size_t amax_stride_h,
                                                  const size_t amax_stride_w, const size_t h,
                                                  const size_t w, const size_t start_offset,
                                                  const size_t len) {
  // 每个 warp 的线程数
  constexpr int kThreadsPerWarp = 32;
  // 每个线程在行方向上需要处理的元素数（128 / 32 = 4）
  constexpr int kLoopsPerRow = kTileDim / kThreadsPerWarp;
  // thread block 内的 warp 数（256 / 32 = 8）
  constexpr int kNumWarps = kThreadsPerBlock / kThreadsPerWarp;
  // 每个 warp 在列方向上需要处理的元素行数（128 / 8 = 16）
  constexpr int kLoopsPerCol = kTileDim / kNumWarps;

  const int tile_col = blockIdx.x;   // 当前 block 处理的 tile 列索引
  const int tile_row = blockIdx.y;   // 当前 block 处理的 tile 行索引
  const size_t end_offset = start_offset + len;  // 当前分片的结束偏移量（开区间）
  // 将输入指针偏移以便直接用 [start_offset, end_offset) 内的索引访问
  const IType *input_minus_offset = input - start_offset;

  // 共享内存，用于 warp 间归约（每个 warp 贡献一个 amax 值）
  __shared__ float smem[kNumWarps];
  float amax = 0.0f;  // 当前线程的局部 amax

  // 阶段 1：遍历当前 tile 内的所有元素，计算线程局部 amax
  for (int loop_col = 0; loop_col < kLoopsPerCol; ++loop_col) {
    size_t r = tile_row * kTileDim + loop_col * kNumWarps + threadIdx.x / kThreadsPerWarp;
    for (int loop_row = 0; loop_row < kLoopsPerRow; ++loop_row) {
      size_t c = tile_col * kTileDim + loop_row * kThreadsPerWarp + (threadIdx.x % kThreadsPerWarp);
      size_t idx = r * w + c;  // 一维展开索引
      // 确保索引在有效范围内，且在当前分片内
      if (r < h && c < w && idx >= start_offset && idx < end_offset) {
        float other_amax = fabs(static_cast<float>(input_minus_offset[idx]));
        __builtin_assume(amax >= 0);
        __builtin_assume(other_amax >= 0);
        amax = fmaxf(amax, other_amax);
      }
    }
  }

  // 阶段 2：warp 内归约 —— 通过 shuffle 指令将 amax 广播到 warp 内所有线程
  for (int delta = kThreadsPerWarp / 2; delta > 0; delta /= 2) {
    float other_amax = __shfl_down_sync(0xFFFFFFFF, amax, delta);
    __builtin_assume(amax >= 0);
    __builtin_assume(other_amax >= 0);
    amax = fmaxf(amax, other_amax);
  }

  // 每个 warp 的 lane 0 将归约结果写入共享内存
  if (threadIdx.x % kThreadsPerWarp == 0) {
    smem[threadIdx.x / kThreadsPerWarp] = amax;
  }

  __syncthreads();

  // 阶段 3：warp 间归约 —— 由线程 0 汇总所有 warp 的结果
  if (threadIdx.x == 0) {
    for (int i = 0; i < kNumWarps; ++i) {
      float other_amax = smem[i];
      __builtin_assume(amax >= 0);
      __builtin_assume(other_amax >= 0);
      amax = fmaxf(amax, other_amax);
    }
    // 将最终 amax 写入输出张量
    amax_ptr[tile_row * amax_stride_h + tile_col * amax_stride_w] = amax;
  }
}

/**
 * @brief 将部分张量的元素量化为 FP8 格式的 kernel。
 *
 * 这个 kernel 处理输入张量中 [start_offset, start_offset + len) 范围内的元素，
 * 使用预先计算好的缩放因子（scale），将输入数据从 IType 转换为 FP8 格式。
 * 转换流程：
 *   1. 将输入 tile 加载到共享内存，同时应用缩放因子并转换为 FP8。
 *   2. 判断该 tile 是否完全在当前分片之外，若是则提前返回。
 *   3. 将共享内存中的 FP8 数据写回输出张量。
 *
 * @tparam IType          输入数据类型（非 FP8，如 float16/bfloat16）
 * @tparam OType          FP8 输出类型（如 fp8e4m3, fp8e5m2）
 * @tparam kWidthAligned  宽度是否对齐到 kTileDim 的整数倍
 * @param input       输入张量指针
 * @param output      输出 FP8 张量指针
 * @param scale_ptr   缩放因子张量指针（每个 tile 一个 float 值）
 * @param scale_stride_h 缩放因子张量的行 stride
 * @param scale_stride_w 缩放因子张量的列 stride
 * @param h           逻辑张量的高度
 * @param w           逻辑张量的宽度
 * @param start_offset   当前分片的起始偏移量
 * @param len         当前分片的元素总数
 */
template <typename IType, typename OType, bool kWidthAligned>
__global__ void __launch_bounds__(kThreadsPerBlock)
    fp8_block_scaling_partial_cast_kernel(const IType *input, OType *output, const float *scale_ptr,
                                          const size_t scale_stride_h, const size_t scale_stride_w,
                                          const size_t h, const size_t w, const size_t start_offset,
                                          const size_t len) {
  using transformer_engine::Vec;

  static_assert(sizeof(OType) == 1);
  // FP8 每个 bank 的元素数，用于 Bank Conflict 优化，4 字节对齐
  constexpr int kNumOutputElemsPerBank = 4 / sizeof(OType);
  constexpr int kThreadsPerWarp = 32;
  constexpr int kLoopsPerRow = kTileDim / kThreadsPerWarp;
  constexpr int kNumWarps = kThreadsPerBlock / kThreadsPerWarp;
  // 每个 warp 垂直方向负责的行数
  constexpr int kRowsPerWarp = kTileDim / kNumWarps;

  // 共享内存：存储一个 tile 的 FP8 数据，+kNumOutputElemsPerBank 用于 Bank Conflict 填充
  __shared__ OType smem[kTileDim][kTileDim + kNumOutputElemsPerBank];

  const int tile_w = blockIdx.x;  // 当前 tile 的列索引
  const int tile_h = blockIdx.y;  // 当前 tile 的行索引
  const size_t end_offset = start_offset + len;
  // 指针偏移，便于直接使用 [start_offset, end_offset) 索引访问
  const IType *input_minus_offset = input - start_offset;
  OType *output_minus_offset = output - start_offset;

  // 当前 tile 对应的缩放因子
  const float scale = scale_ptr[tile_h * scale_stride_h + tile_w * scale_stride_w];

  // 阶段 1：从全局内存加载数据到共享内存，同时完成缩放和 FP8 转换
  bool skip_store = true;  // 标记该 tile 是否完全不在当前分片内
  for (int i = 0; i < kRowsPerWarp; ++i) {
    for (int j = 0; j < kLoopsPerRow; ++j) {
      const int h_in_smem = threadIdx.x / kThreadsPerWarp * kRowsPerWarp + i;
      const int w_in_smem = threadIdx.x % kThreadsPerWarp + kThreadsPerWarp * j;
      const int h_in_input = tile_h * kTileDim + h_in_smem;
      const int w_in_input = tile_w * kTileDim + w_in_smem;
      const size_t idx_in_input = static_cast<size_t>(h_in_input) * w + w_in_input;
      // 检查是否在张量边界内且在当前分片范围内
      if (h_in_input < h && w_in_input < w && idx_in_input >= start_offset &&
          idx_in_input < end_offset) {
        float inp = static_cast<float>(input_minus_offset[idx_in_input]) * scale;
        smem[h_in_smem][w_in_smem] = static_cast<OType>(inp);
        skip_store = false;  // 至少有一个元素在当前分片内
      }
    }
  }

  // warp 内归约 skip_store：如果 warp 内所有线程的 skip_store 都为 true，
  // 说明该 warp 覆盖的数据完全不在当前分片内
  for (int delta = kThreadsPerWarp / 2; delta > 0; delta /= 2) {
    bool other_skip_store = __shfl_down_sync(0xFFFFFFFF, skip_store, delta);
    skip_store = skip_store && other_skip_store;
  }
  skip_store = __shfl_sync(0xFFFFFFFF, skip_store, 0);
  // 如果整个 thread block 的所有数据都不在当前分片内，提前返回
  if (skip_store) {
    return;
  }

  // 阶段 2：将共享内存中的 FP8 数据写回全局内存（输出张量）
  // 注意：这里的写操作可能会"越界"写入当前分片之外的位置，但这是有意为之：
  //   1. 这里的"越界"仅限于跨过当前分片的边界（[start_offset, end_offset)），
  //      不会跨过整个输出张量的边界，因此不会导致非法内存访问。
  //   2. 后续的 all-gather 操作是 in-place 的，不应被更新的部分会被 all-gather 覆盖。
  // 这个技巧避免了在每个输出索引上都检查是否在 [start, end) 范围内，从而显著提升性能。
  Vec<OType, kNumOutputElemsPerBank> vec_output;
  for (int i = 0; i < kRowsPerWarp; ++i) {
    const int row_in_smem = threadIdx.x / kThreadsPerWarp * kRowsPerWarp + i;
    const int col_in_smem = threadIdx.x % kThreadsPerWarp * kNumOutputElemsPerBank;
    // 从共享内存加载向量
    for (int j = 0; j < kNumOutputElemsPerBank; ++j) {
      vec_output.data.elt[j] = smem[row_in_smem][col_in_smem + j];
    }
    const int row_in_output = tile_h * kTileDim + row_in_smem;
    const int col_in_output = tile_w * kTileDim + col_in_smem;
    const size_t idx_in_output = static_cast<size_t>(row_in_output) * w + col_in_output;
    // 只检查行边界，不检查列边界（与上述技巧对应）
    if (row_in_output < h) {
      if constexpr (kWidthAligned) {
        // 宽度对齐：可直接向量化存储
        vec_output.store_to(output_minus_offset + idx_in_output);
      } else {
        // 宽度未对齐：需处理边界处的部分元素
        int num = min(static_cast<size_t>(kNumOutputElemsPerBank),
                      static_cast<size_t>(col_in_output < w ? w - col_in_output : 0));
        vec_output.store_to_elts(output_minus_offset, idx_in_output, num);
      }
    }
  }
}

/**
 * @brief Host 端函数：启动 amax 计算 kernel。
 *
 * 将输入张量 inp 划分为 kTileDim x kTileDim 的 tile，
 * 对每个 tile 计算 (start_offset, start_offset+len) 范围内元素的最大绝对值，
 * 结果存储在 amax 张量中。
 *
 * @param inp            输入张量
 * @param amax           输出 amax 张量（float 类型）
 * @param h              逻辑张量的高度
 * @param w              逻辑张量的宽度
 * @param amax_stride_h  amax 张量的行 stride
 * @param amax_stride_w  amax 张量的列 stride
 * @param start_offset   当前分片的起始偏移量
 * @param block_len      块长度（当前仅支持 128）
 * @param stream         CUDA stream
 */
void fp8_block_scaling_compute_partial_amax(const Tensor inp, Tensor amax, size_t h, size_t w,
                                            size_t amax_stride_h, size_t amax_stride_w,
                                            size_t start_offset, size_t block_len,
                                            cudaStream_t stream) {
  NVTE_CHECK(block_len == 128, "Currently only block_len = 128 is supported");

  size_t len = inp.numel();

  assert(h > 0 && w > 0);
  assert(start_offset < h * w);
  assert(start_offset + len <= h * w);

  // 计算 grid 维度：向上取整以覆盖所有元素
  size_t blocks_x = (w + kTileDim - 1) / kTileDim;
  size_t blocks_y = (h + kTileDim - 1) / kTileDim;
  assert(blocks_x <= std::numeric_limits<unsigned int>::max());
  assert(blocks_y <= std::numeric_limits<unsigned int>::max());
  dim3 grid(blocks_x, blocks_y);

  // 通过宏根据输入数据类型实例化模板并启动 kernel
  TRANSFORMER_ENGINE_TYPE_SWITCH_NON_FP8ONLY(
      inp.dtype(), inp_dtype,
      fp8_block_scaling_compute_partial_amax_kernel<inp_dtype>
      <<<grid, kThreadsPerBlock, 0, stream>>>(reinterpret_cast<const inp_dtype *>(inp.data.dptr),
                                              reinterpret_cast<float *>(amax.data.dptr),
                                              amax_stride_h, amax_stride_w, h, w, start_offset,
                                              len);)
  NVTE_CHECK_CUDA(cudaGetLastError());
}

/**
 * @brief Host 端函数：启动 FP8 量化 cast kernel。
 *
 * 将输入张量 inp 中 [start_offset, start_offset+len) 范围内的元素，
 * 使用每个 tile 对应的缩放因子 scale 量化为 FP8 格式，结果写入 out 张量。
 *
 * @param inp            输入张量（非 FP8 类型）
 * @param out            输出 FP8 张量
 * @param scale          缩放因子张量（float 类型，每个 tile 一个值）
 * @param h              逻辑张量的高度
 * @param w              逻辑张量的宽度
 * @param scale_stride_h 缩放因子张量的行 stride
 * @param scale_stride_w 缩放因子张量的列 stride
 * @param start_offset   当前分片的起始偏移量
 * @param block_len      块长度（当前仅支持 128）
 * @param out_dtype      输出 FP8 数据类型（fp8e4m3 或 fp8e5m2）
 * @param stream         CUDA stream
 */
void fp8_block_scaling_partial_cast(const Tensor inp, Tensor out, const Tensor scale, size_t h,
                                    size_t w, size_t scale_stride_h, size_t scale_stride_w,
                                    size_t start_offset, size_t block_len, const DType out_dtype,
                                    cudaStream_t stream) {
  NVTE_CHECK(block_len == 128, "Currently only block_len = 128 is supported");

  size_t len = inp.numel();

  assert(h > 0 && w > 0);
  assert(start_offset < h * w);
  assert(start_offset + len <= h * w);

  // 计算 grid 维度
  size_t blocks_x = (w + kTileDim - 1) / kTileDim;
  size_t blocks_y = (h + kTileDim - 1) / kTileDim;
  assert(blocks_x <= std::numeric_limits<unsigned int>::max());
  assert(blocks_y <= std::numeric_limits<unsigned int>::max());
  dim3 grid(blocks_x, blocks_y);

  // 通过嵌套宏处理：输入类型 x 输出 FP8 类型 x 宽度是否对齐
  TRANSFORMER_ENGINE_TYPE_SWITCH_NON_FP8ONLY(
      inp.dtype(), inp_dtype,
      TRANSFORMER_ENGINE_TYPE_SWITCH_FP8ONLY(
          out_dtype, fp8_type,
          TRANSFORMER_ENGINE_SWITCH_CONDITION(
              w % kTileDim == 0, kWidthAligned,
              fp8_block_scaling_partial_cast_kernel<inp_dtype, fp8_type, kWidthAligned>
              <<<grid, kThreadsPerBlock, 0, stream>>>(
                  reinterpret_cast<const inp_dtype *>(inp.data.dptr),
                  reinterpret_cast<fp8_type *>(out.data.dptr),
                  reinterpret_cast<const float *>(scale.data.dptr), scale_stride_h, scale_stride_w,
                  h, w, start_offset, len);)))
  NVTE_CHECK_CUDA(cudaGetLastError());
}

}  // namespace fp8_block_scaling_recipe
}  // namespace transformer_engine

/**
 * @brief C API：FP8 块级缩放的 amax 计算入口。
 *
 * 封装 transformer_engine 命名空间内的函数，提供 C 语言接口。
 */
void nvte_fp8_block_scaling_compute_partial_amax(const NVTETensor inp, NVTETensor amax, size_t h,
                                                 size_t w, size_t amax_stride_h,
                                                 size_t amax_stride_w, size_t start_offset,
                                                 size_t block_len, cudaStream_t stream) {
  NVTE_API_CALL(nvte_fp8_block_scaling_compute_partial_amax);
  using namespace transformer_engine;
  fp8_block_scaling_recipe::fp8_block_scaling_compute_partial_amax(
      *convertNVTETensorCheck(inp), *convertNVTETensorCheck(amax), h, w, amax_stride_h,
      amax_stride_w, start_offset, block_len, stream);
}

/**
 * @brief C API：FP8 块级缩放的量化 cast 入口。
 *
 * 封装 transformer_engine 命名空间内的函数，提供 C 语言接口。
 */
void nvte_fp8_block_scaling_partial_cast(const NVTETensor inp, NVTETensor out,
                                         const NVTETensor scale, size_t h, size_t w,
                                         size_t scale_stride_h, size_t scale_stride_w,
                                         size_t start_offset, size_t block_len,
                                         const NVTEDType out_dtype, cudaStream_t stream) {
  NVTE_API_CALL(nvte_fp8_block_scaling_partial_cast);
  using namespace transformer_engine;
  fp8_block_scaling_recipe::fp8_block_scaling_partial_cast(
      *convertNVTETensorCheck(inp), *convertNVTETensorCheck(out), *convertNVTETensorCheck(scale), h,
      w, scale_stride_h, scale_stride_w, start_offset, block_len, static_cast<DType>(out_dtype),
      stream);
}
