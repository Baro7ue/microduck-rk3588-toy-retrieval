// ETHAN: window / letterbox preprocessing. The contract and the exact resize formula are in
// include/md/preprocess.h; tests/unit_tests.cpp checks both functions byte for byte.
#include "md/preprocess.h"
#include "md/types.h"

#include <stdexcept>
#include <cstdio>
#include <cmath>
#include <cstring>
#include <algorithm>

namespace md {

static void coeffs(int n_src, int n_dst, 
                     std::vector<int>& s_out, std::vector<int>& a0_out, std::vector<int>& a1_out)
{
    float scale = (float) n_src / n_dst;
    for (int dx = 0; dx < n_dst; ++dx)
    {   
        float f = (dx + 0.5) * scale - 0.5;
        int s = static_cast<int> (std::floor(f));
        f -= s;
        if (s < 0)
        {
            s = 0;
            f = 0;
        }
        if (s >= n_src - 1)
        {
            s = n_src - 1;
            f = 0;
        }
        int a0 = static_cast<int> (std::round((1 - f) * 2048));
        int a1 = 2048 - a0;

        s_out[dx] = s;
        a0_out[dx] = a0;
        a1_out[dx] = a1;
        // std::printf("d=%d s=%d a0=%d a1=%d\n", dx, s, a0, a1);
    }
}

void resize_linear(const uint8_t* src, int sw, int sh, uint8_t* dst, int dw, int dh) //输入宽/高；输出宽/高
{
    // c里的malloc(dw * sizeof(int))
    std::vector<int> sx(dw);
    std::vector<int> ax0(dw);
    std::vector<int> ax1(dw);
    std::vector<int> sy(dh), ay0(dh), ay1(dh);
    coeffs(sw, dw, sx, ax0, ax1);   // x 方向：列
    coeffs(sh, dh, sy, ay0, ay1);   // y 方向：行

    for (int dy = 0; dy < dh; ++dy)
    {   
        int r0 = sy[dy];
        int r1 = std::min(r0 + 1, sh - 1);
        for (int dx = 0; dx < dw; ++dx)
        {   
            int x0 = sx[dx];
            int x1 = std::min(x0 + 1, sw - 1);
            for (int c = 0; c < 3; ++c)
            {
                int H0 = src[(3 * (r0 * sw + x0) + c)] * ax0[dx] + src[(3 * (r0 * sw + x1) + c)] * ax1[dx];
                // 上一行的 H0 = 左像素 * ax0[dx] + 右像素 * ax1[dx]   （int）
                int H1 = src[(3 * (r1 * sw + x0) + c)] * ax0[dx] + src[(3 * (r1 * sw + x1) + c)] * ax1[dx];
                // 下一行的 H1 = 同上，换成下一行                      （int）
                int out = (((ay0[dy] * (H0 >> 4) >> 16)) + ((ay1[dy] * (H1 >> 4) >> 16)) + 2) >> 2;
                // out = 契约第 3 步的公式，用 ay0[dy]、ay1[dy]、H0、H1
                out = std::min(out, 255);
                out = std::max(0, out);
                // out 限制到 0..255
                dst[(dy * dw + dx) * 3 + c] = static_cast<uint8_t> (out);
                // 写进 dst[(dy * dw + dx) * 3 + c]
            }
        }

    }
}

void make_input(const std::vector<uint8_t>& rows_rgb, int row0, int rows, const Mapping& m,
                uint8_t* out)
{   
    (void)row0; (void)rows;
    if (m.window)
    {   
        // window：rows_rgb 是 360 宽 × 360 高
        // 调一次 resize_linear：来源 rows_rgb.data()，360×360 → 目的地 out，320×320
        resize_linear(rows_rgb.data(), 360, 360 ,out, 320, 320);
        return;                          // 做完直接返回，下面的 letterbox 不走
    }
    // letterbox：rows_rgb 是 360 宽 × 640 高
    // 1. 开临时 vector tmp，大小 = 180 × 320 × 3
    // 2. resize_linear：rows_rgb.data()，360×640 → tmp.data()，180×320
    // 3. out 整块 320 × 320 × 3 个字节填成 kPad（memset 或 std::fill 或 for 循环）
    // 4. for (int y = 0; y < 320; ++y)
    //        把 tmp 第 y 行开头起的 180 × 3 个字节
    //        拷到 out 第 y 行、第 70 列的位置
    //        （两个起点都是「指针 + 字节下标」，下标公式你熟：(行 × 宽 + 列) × 3）
    std::vector<uint8_t> tmp(180 * 320 * 3);
    resize_linear(rows_rgb.data(), 360, 640 , tmp.data(), 180, 320);
    memset(out, kPad, 320 * 320 * 3);
    for (int y = 0; y < 320; ++y)
    {
        memcpy(out + (320 * y + 70) * 3, tmp.data() + (180 * y + 0) * 3, 3 * 180);
    }
}

}  // namespace md
