//============================================================================//
// AAML 2026 Final Project - BERT-Medium NPU                                  //
// file   : sw/project/masked_matmul.h                                        //
//----------------------------------------------------------------------------//
// Attention product P.V when every row of P holds at most two values: the    //
// zero point (real value 0) and one other value p. This is what a SOFTMAX    //
// with diff_min = 0 produces for any input (softmax_uniform.h).              //
//                                                                            //
// For one output row, with S = the positions k where P[k] = p:               //
//                                                                            //
//   sum_k (P[k] + in_off) * (V[k][j] + f_off)                                //
//     = (p + in_off) * ( sum_{k in S} V[k][j] + |S| * f_off )                //
//                                                                            //
// because P[k] + in_off = 0 outside S. Exact in int32 (distributivity), so   //
// the K multiplications become a sum of the selected rows of V. If the row   //
// of P is constant, S is every position and the sum is the column sum of V,  //
// computed once per head.                                                    //
// Checked against the reference loops by sw/host/masked_matmul_test.cc.      //
//============================================================================//
#ifndef PLATFORM_SW_PROJECT_MASKED_MATMUL_H_
#define PLATFORM_SW_PROJECT_MASKED_MATMUL_H_

#include <stdint.h>
#include <string.h>

#include "softmax_uniform.h"   // RowIsConstant, CountMax

namespace fast_ops {

// "Lanes": the sums of n columns in packed form. Each 32-bit word of a V row
// (4 int8) is split in two words of two 16-bit lanes (bytes 0/2 and 1/3), so
// 4 columns are added with two additions. Each byte is first made unsigned
// (x ^ 0x80 = x + 128); at most kMaskedMaxK = 257 rows fit in a lane
// (257 * 255 = 65535). n must be a multiple of 4 and rows 4-byte aligned.
constexpr int kMaskedMaxN = 128;
constexpr int kMaskedMaxK = 257;
constexpr int kMaskedLaneWords = kMaskedMaxN / 2;

#ifdef MASKED_MATMUL_COUNT
static long g_lane_rows = 0;                     // host test only: rows read
#define MASKED_COUNT_ROW() (++g_lane_rows)
#else
#define MASKED_COUNT_ROW() ((void)0)
#endif

// lanes = 0
inline void LanesClear(uint32_t* lanes, int n) { memset(lanes, 0, n / 2 * 4); }

// lanes = other
inline void LanesCopy(uint32_t* lanes, const uint32_t* other, int n) {
  memcpy(lanes, other, n / 2 * 4);
}

// lanes += row
inline void LanesAddRow(uint32_t* lanes, const int8_t* row, int n) {
  MASKED_COUNT_ROW();
  const uint32_t* w = reinterpret_cast<const uint32_t*>(row);
  for (const uint32_t* end = w + n / 4; w < end; ++w, lanes += 2) {
    const uint32_t u = *w ^ 0x80808080u;
    lanes[0] += u & 0x00FF00FFu;
    lanes[1] += (u >> 8) & 0x00FF00FFu;
  }
}

// lanes -= row. The row must be part of the sum: no lane goes below 0, so
// nothing is borrowed from the neighbour lane.
inline void LanesSubRow(uint32_t* lanes, const int8_t* row, int n) {
  MASKED_COUNT_ROW();
  const uint32_t* w = reinterpret_cast<const uint32_t*>(row);
  for (const uint32_t* end = w + n / 4; w < end; ++w, lanes += 2) {
    const uint32_t u = *w ^ 0x80808080u;
    lanes[0] -= u & 0x00FF00FFu;
    lanes[1] -= (u >> 8) & 0x00FF00FFu;
  }
}

// sum = lanes of the rows kk of v (k rows of n bytes, row kk at v + kk * n)
// where p_row[kk] == p. `count` is the number of such rows, and `total`
// already holds the lanes of all k rows.
inline void SumSelectedRows(const int8_t* v, int k, int n, const int8_t* p_row,
                            int8_t p, int count, const uint32_t* total,
                            uint32_t* sum) {
  if (count > k / 2) {                             // remove the few others
    LanesCopy(sum, total, n);
    for (int kk = 0; kk < k; ++kk) {
      if (p_row[kk] != p) LanesSubRow(sum, v + kk * n, n);
    }
  } else {                                         // add the few selected
    LanesClear(sum, n);
    for (int kk = 0; kk < k; ++kk) {
      if (p_row[kk] == p) LanesAddRow(sum, v + kk * n, n);
    }
  }
}

// BATCH_MATMUL P (batches x m x k) . V (batches x k x n) -> out. requant(acc)
// is the output stage (multiplier, shift, offset, clamp). Returns false, and
// the caller runs the general code, if the shapes are not supported or a row
// of P has other values than its maximum and -in_off.
template <typename Requantize>
bool MaskedMatMulInt8(const int8_t* p_data, const int8_t* v_data, int batches, int m,
                      int k, int n, int32_t in_off, int32_t f_off,
                      const Requantize& requant, int8_t* out) {
  if (n < 1 || n > kMaskedMaxN || n % 4 != 0 || k < 1 || k > kMaskedMaxK || m < 1)
    return false;
  if (((uintptr_t)v_data & 3) != 0) return false;
  uint32_t total[kMaskedLaneWords], sum[kMaskedLaneWords];
  for (int b = 0; b < batches; ++b) {
    const int8_t* v = v_data + b * k * n;
    bool have_total = false;
    const int8_t* const_out = nullptr;             // output row of a constant row
    int8_t const_p = 0;                            // ... whose value was const_p
    for (int r = 0; r < m; ++r) {
      const int8_t* p_row = p_data + (b * m + r) * k;
      int8_t* o = out + (b * m + r) * n;
      int8_t p = p_row[0];
      int count = k;
      const bool constant = RowIsConstant(p_row, k);
      if (constant && const_out != nullptr && p == const_p) {
        memcpy(o, const_out, n);
        continue;
      }
      if (!constant) {
        count = CountMax(p_row, k, &p);
        int zeros = 0;
        for (int kk = 0; kk < k; ++kk) zeros += (p_row[kk] == -in_off);
        if (p == -in_off || zeros + count != k) return false;
      }
      if (!have_total) {
        LanesClear(total, n);
        for (int kk = 0; kk < k; ++kk) LanesAddRow(total, v + kk * n, n);
        have_total = true;
      }
      const uint32_t* s = total;
      if (!constant) {
        SumSelectedRows(v, k, n, p_row, p, count, total, sum);
        s = sum;
      }
      const int32_t a = (int32_t)p + in_off;
      // 4 columns per pair of lane words; the 128 added to each of the
      // `count` bytes of a column is undone together with count * f_off.
      const int32_t bias = count * (f_off - 128);
      for (int j = 0; j < n; j += 4, s += 2) {
        o[j] = requant(a * ((int32_t)(s[0] & 0xFFFFu) + bias));
        o[j + 1] = requant(a * ((int32_t)(s[1] & 0xFFFFu) + bias));
        o[j + 2] = requant(a * ((int32_t)(s[0] >> 16) + bias));
        o[j + 3] = requant(a * ((int32_t)(s[1] >> 16) + bias));
      }
      if (constant) {
        const_out = o;
        const_p = p;
      }
    }
  }
  return true;
}

}  // namespace fast_ops

#endif  // PLATFORM_SW_PROJECT_MASKED_MATMUL_H_
