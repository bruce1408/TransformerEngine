/*************************************************************************
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See LICENSE for license information.
 ************************************************************************/

/**
 * @file mxfp8_scaling.cu
 * @brief MXFP8（Microscaling FP8）量化方案的 CUDA kernel 实现。
 *
 * MXFP8 是一种双视角（dual-view）块级量化方案。对于同一个输入张量，
 * 同时产生两个量化视角：
 *   1. Row-wise（行视角）：每行按 32 列一组计算 scale，产生 [rows, cols/32] 的 scale 矩阵。
 *      每个元素被该行所属的 32 列组对应的 scale 量化，结果写入 output_rowwise。
 *   2. Column-wise（列视角）：每列按 32 行一组计算 scale，产生 [rows/32, cols] 的 scale 矩阵。
 *      每个元素被该列所属的 32 行组对应的 scale 量化，结果写入 output_colwise。
 *
 * 相比于 fp8_block_scaling 只产生一个量化输出，MXFP8 的双视角设计
 * 在后续计算中可以灵活选择或融合两种视角的量化结果，以获得更好的精度。
 *
 * 另一个关键区别是 scale 使用 E8M0 格式存储：
 *   E8M0 = 8 位指数，0 位尾数 → 表示 2 的幂（power-of-2 scales）
 *   这符合 OCP MX（Microscaling）标准的规范。
 *
 * 两个核心 kernel：
 *   1. mxfp8_scaling_compute_partial_amax_kernel：同时计算 row-wise 和 column-wise 的 amax
 *   2. mxfp8_scaling_partial_cast_kernel：使用 E8M0 scale_inv 完成双视角 FP8 量化
 */

#include <transformer_engine/recipe.h>

#include "../common.h"
#include "../util/ptx.cuh"
#include "../utils.cuh"

namespace transformer_engine {
namespace mxfp8_scaling_recipe {

// Row-wise scale/amax 张量的 padding 常量
//   行维度按 128 对齐，列维度按 4 对齐
//   这是因为 row-wise 的 shape 是 [rows, cols/32]，GPU 内存访问需要对齐以提升性能
constexpr int rowwise_row_padding = 128;
constexpr int rowwise_col_padding = 4;

// Column-wise scale/amax 张量的 padding 常量
//   行维度按 4 对齐，列维度按 128 对齐
//   因为 column-wise 的 shape 是 [rows/32, cols]
constexpr int colwise_row_padding = 4;
constexpr int colwise_col_padding = 128;

// 每个 thread block 处理的 tile 大小：32 行 × 128 列
constexpr int kRowsPerTile = 32;
constexpr int kColsPerTile = 128;

// 每个 thread block 的线程数 = kColsPerTile = 128
// 意味着每个线程负责一列数据
constexpr int kThreadsPerBlock = 128;

/**
 * @brief 计算 MXFP8 双视角 amax 的 CUDA kernel。
 *
 * 每个 thread block 处理一个 32×128 的 tile，同时计算：
 *   - Row-wise amax：对 tile 内的每一行，按 32 列一组（一个 warp），
 *     通过 shuffle 归约求出该组内的绝对值最大值。
 *     → shape: [rows, cols/32]
 *   - Column-wise amax：对 tile 内的每一列（即每个线程），
 *     累加 32 行中的绝对值最大值。
 *     → shape: [rows/32, cols]
 *
 * @tparam IType 输入数据类型（非 FP8，如 float16/bfloat16/float32）
 * @param input              输入张量指针
 * @param amax_rowwise       输出 row-wise amax 张量
 * @param amax_colwise       输出 column-wise amax 张量
 * @param amax_rowwise_stride row-wise amax 张量的 stride（第二维，即 cols/32）
 * @param amax_colwise_stride col-wise amax 张量的 stride（第二维，即 cols）
 * @param rows               逻辑张量的行数
 * @param cols               逻辑张量的列数
 * @param start_offset       当前分片的起始偏移量（用于张量并行）
 * @param len                 当前分片的元素总数
 */
template <typename IType>
__global__ void __launch_bounds__(kThreadsPerBlock)
    mxfp8_scaling_compute_partial_amax_kernel(const IType *input, IType *amax_rowwise,
                                              IType *amax_colwise, int amax_rowwise_stride,
                                              int amax_colwise_stride, int rows, int cols,
                                              size_t start_offset, size_t len) {
  // 共享内存：存储 32 行每行 4 个 warp 的 row-wise amax
  // 每个 warp 覆盖 32 列，128 列需要 4 个 warp，所以第二维 = 128/32 = 4
  __shared__ float smem_amax_rowwise[kRowsPerTile][kColsPerTile / 32];

  size_t end_offset = start_offset + len;
  const IType *input_minus_offset = input - start_offset;
  int warp_idx = threadIdx.x / 32;    // 当前线程所属的 warp 编号（0-3）
  int lane_idx = threadIdx.x % 32;    // 当前线程在 warp 内的 lane 编号（0-31）
  int c = blockIdx.x * kColsPerTile + threadIdx.x;  // 当前线程负责的列
  int r = blockIdx.y * kRowsPerTile;                 // 当前 block 起始行

  // col_amax：跨所有行的列局部 amax（每个线程独立跟踪自己负责的那一列）
  float col_amax = 0.0f;

  // 遍历当前 tile 内的所有 32 行
#pragma unroll
  for (int i = 0; i < kRowsPerTile; i++) {
    size_t idx = r * cols + c;
    float row_amax = 0.0f;  // row_amax：当前行在当前 32 列段内的局部 amax

    if (r < rows && c < cols && idx >= start_offset && idx < end_offset) {
      float abs_input = fabs(static_cast<float>(input_minus_offset[idx]));
      row_amax = fmaxf(row_amax, abs_input);
      col_amax = fmaxf(col_amax, abs_input);  // 累计到列 amax
    }

    // Warp 内 shuffle 归约：将 row_amax 归约为该 warp 覆盖的 32 列中的最大值
    // 归约后，warp 内所有线程都持有最大值
#pragma unroll
    for (int delta = 16; delta > 0; delta /= 2) {
      float other_row_amax = __shfl_down_sync(0xFFFFFFFF, row_amax, delta);
      row_amax = fmaxf(row_amax, other_row_amax);
    }

    // warp 的 lane 0 将归约结果写入共享内存
    // smem_amax_rowwise[i][warp_idx] = 第 i 行、第 warp_idx 个 32 列段的 amax
    if (lane_idx == 0) {
      smem_amax_rowwise[i][warp_idx] = row_amax;
    }

    r++;  // 前进到下一行
  }

  // 写回 column-wise amax（逐元素，每个线程写自己那列的 32 行累加结果）
  // 索引：blockIdx.y 是 32 行组的索引，c 是列索引
  amax_colwise[blockIdx.y * amax_colwise_stride + c] = static_cast<IType>(col_amax);

  __syncthreads();

  // 写回 row-wise amax：将共享内存中的数据分散写到全局内存
  // 这里用 threadIdx.x 来分摊读取共享内存并写入全局内存的工作
  // kColsPerTile / 32 = 4，所以一共 128 个线程，每个处理 32/4 个元素
  int r_ = threadIdx.x / (kColsPerTile / 32);  // 在共享内存中的行索引 (0-31)
  int c_ = threadIdx.x % (kColsPerTile / 32);  // 在共享内存中的列索引 (0-3)
  r = blockIdx.y * kRowsPerTile + r_;           // 全局行索引
  c = blockIdx.x * kColsPerTile / 32 + c_;     // 全局列组索引（每 32 列一组）
  amax_rowwise[r * amax_rowwise_stride + c] = static_cast<IType>(smem_amax_rowwise[r_][c_]);
}

/**
 * @brief MXFP8 双视角量化 cast 的 CUDA kernel。
 *
 * 使用 E8M0 格式的 scale_inv（倒数量化因子），将输入张量同时量化
 * 为 row-wise 和 column-wise 两个 FP8 视角。
 *
 * E8M0 格式：8 位指数、0 位尾数，表示 2 的幂
 *   scale_inv 以 E8M0 存储的是 log2(1/scale)，即编码了 1/scale 的以 2 为底的对数。
 *   解码时使用 ptx::exp2f_rcp 将其恢复为浮点 scale。
 *
 * 量化公式：
 *   output_rowwise = input * decode(rowwise_scale_inv)
 *   output_colwise = input * decode(colwise_scale_inv)
 *
 * @tparam IType 输入数据类型
 * @tparam OType FP8 输出类型（fp8e4m3）
 * @param input                  输入张量指针
 * @param output_rowwise         Row-wise 量化输出（FP8）
 * @param output_colwise         Column-wise 量化输出（FP8）
 * @param scale_inv_rowwise      Row-wise E8M0 scale_inv 张量，shape: [rows, cols/32]
 * @param scale_inv_colwise      Column-wise E8M0 scale_inv 张量，shape: [rows/32, cols]
 * @param scale_inv_rowwise_stride  row-wise scale_inv 的 stride
 * @param scale_inv_colwise_stride  col-wise scale_inv 的 stride
 * @param rows                   逻辑张量的行数
 * @param cols                   逻辑张量的列数
 * @param start_offset           当前分片的起始偏移量
 * @param len                     当前分片的元素总数
 */
template <typename IType, typename OType>
__global__ void __launch_bounds__(kThreadsPerBlock)
    mxfp8_scaling_partial_cast_kernel(const IType *input, OType *output_rowwise,
                                      OType *output_colwise, const e8m0_t *scale_inv_rowwise,
                                      const e8m0_t *scale_inv_colwise, int scale_inv_rowwise_stride,
                                      int scale_inv_colwise_stride, int rows, int cols,
                                      size_t start_offset, size_t len) {
  // 共享内存：缓存当前 tile 的 scale 因子
  //   smem_scales_rowwise: 32 行 × 4 组（每 32 列一组），每个元素是解码后的 float scale
  //   smem_scales_colwise: 128 个列，每个元素是解码后的 float scale
  __shared__ float smem_scales_rowwise[kRowsPerTile][kColsPerTile / 32];
  __shared__ float smem_scales_colwise[kColsPerTile];

  // —— 阶段 1：加载并解码 row-wise scale_inv ——
  // scale_inv_rowwise 以 E8M0 格式存储，需要解码为浮点 scale
  // ptx::exp2f_rcp 计算 2^(-x)，将 E8M0 的 log2(1/scale) 转换回 1/2^{log2(1/scale)} = scale
  {
    int r_ = threadIdx.x / (kColsPerTile / 32);  // 行索引 (0-31)
    int c_ = threadIdx.x % (kColsPerTile / 32);  // 列组索引 (0-3)
    int r = blockIdx.y * kRowsPerTile + r_;
    int c = blockIdx.x * kColsPerTile / 32 + c_;
    size_t idx = r * scale_inv_rowwise_stride + c;
    smem_scales_rowwise[r_][c_] = ptx::exp2f_rcp<float>(scale_inv_rowwise[idx]);
  }

  // —— 阶段 2：加载并解码 column-wise scale_inv ——
  // 每个线程独立加载自己负责的那一列的 scale
  // scale_inv_colwise 的索引：行是 blockIdx.y（每 32 行一组），列是 blockIdx.x*128 + threadIdx.x
  {
    int c_ = threadIdx.x;
    int r = blockIdx.y * kRowsPerTile / 32;
    int c = blockIdx.x * kColsPerTile + c_;
    size_t idx = r * scale_inv_colwise_stride + c;
    smem_scales_colwise[c_] = ptx::exp2f_rcp<float>(scale_inv_colwise[idx]);
  }

  __syncthreads();

  // —— 阶段 3：量化并写回 ——
  size_t end_offset = start_offset + len;
  const IType *input_minus_offset = input - start_offset;
  OType *output_rowwise_minus_offset = output_rowwise - start_offset;
  OType *output_colwise_minus_offset = output_colwise - start_offset;
  int warp_idx = threadIdx.x / 32;  // 当前线程所属 warp（决定使用哪个 row-wise scale）
  int c = blockIdx.x * kColsPerTile + threadIdx.x;  // 当前线程负责的列
  int r = blockIdx.y * kRowsPerTile;                 // 当前 block 起始行

  // 遍历 tile 内的所有行
#pragma unroll
  for (int i = 0; i < kRowsPerTile; i++) {
    size_t idx = r * cols + c;

    if (r < rows && c < cols && idx >= start_offset && idx < end_offset) {
      float inp = static_cast<float>(input_minus_offset[idx]);
      // Row-wise 量化：使用该行第 warp_idx 个 32 列组对应的 scale
      OType out_rowwise = static_cast<OType>(inp * smem_scales_rowwise[i][warp_idx]);
      // Column-wise 量化：使用该列对应的 scale
      OType out_colwise = static_cast<OType>(inp * smem_scales_colwise[threadIdx.x]);
      output_rowwise_minus_offset[idx] = out_rowwise;
      output_colwise_minus_offset[idx] = out_colwise;
    }

    r++;  // 前进到下一行
  }
}

/**
 * @brief Host 端函数：启动 MXFP8 双视角 amax 计算 kernel。
 *
 * 将输入张量划分为 32×128 的 tile，对每个 tile 同时计算
 * row-wise 和 column-wise 的 amax。
 *
 * 输入张量是 1D 展平存储，逻辑上视为 rows×cols 的 2D 矩阵。
 * 支持 partial（分片）模式：通过 start_offset 指定当前分片在逻辑矩阵中的起始位置。
 *
 * amax 输出张量的 shape 约束（含 padding）：
 *   amax_rowwise: [padded_rows, padded_cols/32]，其中 padded_rows ≥ rows 且是 128 的倍数
 *   amax_colwise: [padded_rows/32, padded_cols]，其中 padded_cols ≥ cols 且是 128 的倍数
 *
 * @param input          输入张量（1D 展平）
 * @param amax_rowwise   输出 row-wise amax（每个元素 = 32 列组内的最大值）
 * @param amax_colwise   输出 column-wise amax（每个元素 = 32 行组内的最大值）
 * @param rows           逻辑矩阵行数
 * @param cols           逻辑矩阵列数
 * @param start_offset   当前分片在逻辑矩阵中的起始偏移量
 * @param stream         CUDA stream
 */
void mxfp8_scaling_compute_partial_amax(const Tensor input, Tensor amax_rowwise,
                                        Tensor amax_colwise, int rows, int cols,
                                        size_t start_offset, cudaStream_t stream) {
  NVTE_CHECK(rows % 32 == 0, "rows must be divisible by 32");
  NVTE_CHECK(cols % 32 == 0, "cols must be divisible by 32");

  NVTE_CHECK(input.data.shape.size() == 1, "input must be a 1D tensor");
  NVTE_CHECK(start_offset + input.data.shape[0] <= static_cast<size_t>(rows) * cols,
             "Invalid start_offset");

  // 验证 amax_rowwise 张量的 shape 和 padding
  NVTE_CHECK(amax_rowwise.data.shape.size() == 2, "amax_rowwise must be a 2D tensor");
  NVTE_CHECK(amax_rowwise.data.shape[0] % rowwise_row_padding == 0,
             "Wrong padding of amax_rowwise's rows");
  NVTE_CHECK(amax_rowwise.data.shape[0] >= rows, "Invalid rows");
  NVTE_CHECK(amax_rowwise.data.shape[1] % rowwise_col_padding == 0,
             "Wrong padding of amax_rowwise's cols");
  NVTE_CHECK(amax_rowwise.data.shape[1] >= cols / 32, "Invalid cols");
  NVTE_CHECK(amax_rowwise.dtype() == input.dtype(), "Wrong dtype of amax_rowwise");

  // 验证 amax_colwise 张量的 shape 和 padding
  NVTE_CHECK(amax_colwise.data.shape.size() == 2, "amax_colwise must be a 2D tensor");
  NVTE_CHECK(amax_colwise.data.shape[0] % colwise_row_padding == 0,
             "Wrong padding of amax_colwise's rows");
  NVTE_CHECK(amax_colwise.data.shape[0] >= rows / 32, "Invalid rows");
  NVTE_CHECK(amax_colwise.data.shape[1] % colwise_col_padding == 0,
             "Wrong padding of amax_colwise's cols");
  NVTE_CHECK(amax_colwise.data.shape[1] >= cols, "Invalid cols");
  NVTE_CHECK(amax_colwise.dtype() == input.dtype(), "Wrong dtype of amax_colwise");

  // 计算 grid 维度
  int blocks_x = (cols + kColsPerTile - 1) / kColsPerTile;
  int blocks_y = (rows + kRowsPerTile - 1) / kRowsPerTile;
  dim3 grid(blocks_x, blocks_y);

  // 根据输入数据类型实例化模板并启动 kernel
  TRANSFORMER_ENGINE_TYPE_SWITCH_NON_FP8ONLY(
      input.dtype(), IType,
      mxfp8_scaling_compute_partial_amax_kernel<IType><<<grid, kColsPerTile, 0, stream>>>(
          reinterpret_cast<const IType *>(input.data.dptr),
          reinterpret_cast<IType *>(amax_rowwise.data.dptr),
          reinterpret_cast<IType *>(amax_colwise.data.dptr), amax_rowwise.data.shape[1],
          amax_colwise.data.shape[1], rows, cols, start_offset, input.data.shape[0]);)
}

/**
 * @brief Host 端函数：启动 MXFP8 双视角量化 cast kernel。
 *
 * 使用 E8M0 格式的 scale_inv（倒数量化因子），将输入张量同时量化为
 * row-wise 和 column-wise 两个 FP8 视角的输出。
 *
 * 量化公式（scale_inv 解码后）：
 *   output_rowwise[i] = (float)input[i] * decode(scale_inv_rowwise[row][col/32])
 *   output_colwise[i] = (float)input[i] * decode(scale_inv_colwise[row/32][col])
 *
 * @param input                  输入张量（1D 展平）
 * @param output_rowwise         Row-wise FP8 量化输出
 * @param output_colwise         Column-wise FP8 量化输出
 * @param scale_inv_rowwise      Row-wise E8M0 scale_inv 张量
 * @param scale_inv_colwise      Column-wise E8M0 scale_inv 张量
 * @param rows                   逻辑矩阵行数
 * @param cols                   逻辑矩阵列数
 * @param start_offset           当前分片起始偏移量
 * @param stream                 CUDA stream
 */
void mxfp8_scaling_partial_cast(const Tensor input, Tensor output_rowwise, Tensor output_colwise,
                                const Tensor scale_inv_rowwise, const Tensor scale_inv_colwise,
                                int rows, int cols, size_t start_offset, cudaStream_t stream) {
  NVTE_CHECK(rows % 32 == 0, "rows must be divisible by 32");
  NVTE_CHECK(cols % 32 == 0, "cols must be divisible by 32");

  NVTE_CHECK(input.data.shape.size() == 1, "input must be a 1D tensor");
  NVTE_CHECK(start_offset + input.data.shape[0] <= static_cast<size_t>(rows) * cols,
             "Invalid start_offset");

  // 验证输出张量
  NVTE_CHECK(output_rowwise.data.shape.size() == 1, "output_rowwise must be a 1D tensor");
  NVTE_CHECK(output_colwise.data.shape.size() == 1, "output_colwise must be a 1D tensor");
  NVTE_CHECK(output_rowwise.data.shape[0] == input.data.shape[0],
             "Size of input and output_rowwise mismatch");
  NVTE_CHECK(output_colwise.data.shape[0] == input.data.shape[0],
             "Size of input and output_colwise mismatch");

  NVTE_CHECK(output_rowwise.dtype() == DType::kFloat8E4M3 || output_rowwise.dtype() == DType::kByte,
             "output_rowwise should be e4m3 or uint8");
  NVTE_CHECK(output_colwise.dtype() == DType::kFloat8E4M3 || output_colwise.dtype() == DType::kByte,
             "output_colwise should be e4m3 or uint8");

  // 验证 scale_inv_rowwise 张量
  NVTE_CHECK(scale_inv_rowwise.data.shape.size() == 2, "scale_inv_rowwise must be a 2D tensor");
  NVTE_CHECK(scale_inv_rowwise.data.shape[0] % rowwise_row_padding == 0,
             "Wrong padding of scale_inv_rowwise's rows");
  NVTE_CHECK(scale_inv_rowwise.data.shape[0] >= rows, "Invalid rows");
  NVTE_CHECK(scale_inv_rowwise.data.shape[1] % rowwise_col_padding == 0,
             "Wrong padding of scale_inv_rowwise's cols");
  NVTE_CHECK(scale_inv_rowwise.data.shape[1] >= cols / 32, "Invalid cols");
  NVTE_CHECK(scale_inv_rowwise.dtype() == DType::kByte, "Wrong dtype of scale_inv_rowwise");

  // 验证 scale_inv_colwise 张量
  NVTE_CHECK(scale_inv_colwise.data.shape.size() == 2, "scale_inv_colwise must be a 2D tensor");
  NVTE_CHECK(scale_inv_colwise.data.shape[0] % colwise_row_padding == 0,
             "Wrong padding of scale_inv_colwise's rows");
  NVTE_CHECK(scale_inv_colwise.data.shape[0] >= rows / 32, "Invalid rows");
  NVTE_CHECK(scale_inv_colwise.data.shape[1] % colwise_col_padding == 0,
             "Wrong padding of scale_inv_colwise's cols");
  NVTE_CHECK(scale_inv_colwise.data.shape[1] >= cols, "Invalid cols");
  NVTE_CHECK(scale_inv_colwise.dtype() == DType::kByte, "Wrong dtype of scale_inv_colwise");

  // 计算 grid 维度
  int blocks_x = (cols + kColsPerTile - 1) / kColsPerTile;
  int blocks_y = (rows + kRowsPerTile - 1) / kRowsPerTile;
  dim3 grid(blocks_x, blocks_y);

  // 根据输入和输出数据类型实例化模板并启动 kernel
  // 输出固定为 fp8e4m3
  TRANSFORMER_ENGINE_TYPE_SWITCH_NON_FP8ONLY(
      input.dtype(), IType,
      mxfp8_scaling_partial_cast_kernel<IType, fp8e4m3><<<grid, kColsPerTile, 0, stream>>>(
          reinterpret_cast<const IType *>(input.data.dptr),
          reinterpret_cast<fp8e4m3 *>(output_rowwise.data.dptr),
          reinterpret_cast<fp8e4m3 *>(output_colwise.data.dptr),
          reinterpret_cast<const e8m0_t *>(scale_inv_rowwise.data.dptr),
          reinterpret_cast<const e8m0_t *>(scale_inv_colwise.data.dptr),
          scale_inv_rowwise.data.shape[1], scale_inv_colwise.data.shape[1], rows, cols,
          start_offset, input.data.shape[0]);)
}

}  // namespace mxfp8_scaling_recipe
}  // namespace transformer_engine

/**
 * @brief C API：MXFP8 双视角 amax 计算入口。
 */
void nvte_mxfp8_scaling_compute_partial_amax(const NVTETensor input, NVTETensor amax_rowwise,
                                             NVTETensor amax_colwise, int rows, int cols,
                                             size_t start_offset, cudaStream_t stream) {
  NVTE_API_CALL(nvte_mxfp8_scaling_compute_partial_amax);
  using namespace transformer_engine;
  mxfp8_scaling_recipe::mxfp8_scaling_compute_partial_amax(
      *convertNVTETensorCheck(input), *convertNVTETensorCheck(amax_rowwise),
      *convertNVTETensorCheck(amax_colwise), rows, cols, start_offset, stream);
}

/**
 * @brief C API：MXFP8 双视角量化 cast 入口。
 */
void nvte_mxfp8_scaling_partial_cast(const NVTETensor input, NVTETensor output_rowwise,
                                     NVTETensor output_colwise, const NVTETensor scale_inv_rowwise,
                                     const NVTETensor scale_inv_colwise, int rows, int cols,
                                     size_t start_offset, cudaStream_t stream) {
  NVTE_API_CALL(nvte_mxfp8_scaling_partial_cast);
  using namespace transformer_engine;
  mxfp8_scaling_recipe::mxfp8_scaling_partial_cast(
      *convertNVTETensorCheck(input), *convertNVTETensorCheck(output_rowwise),
      *convertNVTETensorCheck(output_colwise), *convertNVTETensorCheck(scale_inv_rowwise),
      *convertNVTETensorCheck(scale_inv_colwise), rows, cols, start_offset, stream);
}
