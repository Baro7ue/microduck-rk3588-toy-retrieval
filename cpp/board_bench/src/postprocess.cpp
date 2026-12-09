// ETHAN: DFL, IoU, class-aware NMS and the split-output decode. The contract is in
// include/md/postprocess.h; tests/unit_tests.cpp checks each function, the last test against
// Python's detect.decode_split on generated outputs.
#include "md/postprocess.h"

#include <stdexcept>
#include <cstdio>
#include <cmath>
#include <numeric>
#include <algorithm>

namespace md {

float dfl(const float logits[kRegMax]) 
{   
    float mx = logits[0];
    for (int i = 0; i < 16; ++i)
    {
        mx = std::max(mx, logits[i]);
    }

    double sum = 0;
    double weighted = 0;

    for (int j = 0; j < 16; ++j)
    {
        double e = std::exp(static_cast<double> (logits[j]) - mx);
        sum += e;
        weighted += j * e;
    }
    return static_cast<float> (weighted / sum);
}

float iou(const Box& a, const Box& b) 
{
    float iw = std::min(a.x1, b.x1) - std::max(a.x0, b.x0);
    float ih = std::min(a.y1, b.y1) - std::max(a.y0, b.y0);
    iw = std::max(0.0f, iw);
    ih = std::max(0.0f, ih);
    float inter = iw * ih;
    float area_a = (a.x1 * a.y1) - (a.x0 * a.y1) - (a.x1 * a.y0) + (a.x0 * a.y0);
    float area_b = (b.x1 * b.y1) - (b.x0 * b.y1) - (b.x1 * b.y0) + (b.x0 * b.y0); 
    float uni = area_a + area_b - inter;
    if (uni <= 0)
    return 0;
    else{return inter / uni;}   
}

std::vector<int> class_aware_nms(const std::vector<Box>& boxes, float iou_thr) 
{
    int n = static_cast<int>(boxes.size());
    std::vector<int> order(n);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), 
    [&](int i, int j) { return boxes[i].score > boxes[j].score;});
    std::vector<bool> dropped(n, false);
    std::vector<int> keep;

    for (int k = 0; k < n; ++k)
    {
        int a = order[k];
        if (dropped[a])
        continue;
        keep.push_back(a);

        for (int m = k + 1; m < n; ++m)
        {
            int b = order[m];
            if (!dropped[b] && boxes[a].cls == boxes[b].cls && iou(boxes[a], boxes[b]) > iou_thr)
            dropped[b] = true;
        }
    }
    return keep;
}

std::vector<Box> decode_split(const std::vector<RawOutput>& outs, float conf, float iou_thr) 
{
    std::vector<Box> cands;

    for (int k = 0; k < 3; ++k)
    {
        int stride = kStrides[k];
        const RawOutput& box = outs[3 * k];
        const RawOutput& cls = outs[3 * k + 1];
        const RawOutput& sum = outs[3 * k + 2];
        int h = cls.h;
        int w = cls.w;

        for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x)
        {
            float s = md::dequant(sum.at(0, y, x), static_cast<int32_t> (sum.zp), sum.scale);
            if(s < conf - kSumMargin) 
            continue;

            int best = 0;
            float best_score = dequant(cls.at(0, y, x), cls.zp, cls.scale);
            for (int c = 1; c < kNumClasses; ++c)
            {
                float sc = dequant(cls.at(c, y, x), cls.zp, cls.scale);
                if(sc > best_score)
                {
                    best_score = sc;
                    best = c;
                }
            }
            if (best_score <= conf) continue;

            float d[4];

            for (int side = 0; side < 4; ++side)
            {
                float logits[kRegMax];
                for (int bin = 0; bin < kRegMax; ++bin)
                {
                    logits[bin] = dequant(box.at(side * 16 +bin, y, x), box.zp, box.scale);

                }
                d[side] = dfl(logits);

            }
            float ax = x + 0.5f;
            float ay = y + 0.5f;
            float x0 = (ax - d[0]) * stride;
            float y0 = (ay - d[1]) * stride;
            float x1 = (ax + d[2]) * stride;
            float y1 = (ay + d[3]) * stride;
            cands.push_back(Box{x0, y0, x1, y1, best_score, best});
            
        }
    }

    if (cands.size() > kMaxCandidates)
    {
        std::stable_sort(cands.begin(), cands.end(), 
        [](const Box& p, const Box& q) { return p.score > q.score; });
        cands.resize(kMaxCandidates);
    }

    std::vector<int> keep = class_aware_nms(cands, iou_thr);

    std::vector<Box> result;
    for (int i = 0; i < static_cast<int>(keep.size()) && i < kMaxDet; ++i)
    {
        result.push_back(cands[keep[i]]);
    }
    for (Box& b : result)
    {
        b.x0 = std::max(static_cast<float>(b.x0),0.0f);
        b.x0 = std::min(static_cast<float>(b.x0),320.0f);
        b.y0 = std::max(static_cast<float>(b.y0),0.0f);
        b.y0 = std::min(static_cast<float>(b.y0),320.0f);
        b.x1 = std::max(static_cast<float>(b.x1),0.0f);
        b.x1 = std::min(static_cast<float>(b.x1),320.0f);
        b.y1 = std::max(static_cast<float>(b.y1),0.0f);
        b.y1 = std::min(static_cast<float>(b.y1),320.0f);
    }
    return result;
}

}  // namespace md
