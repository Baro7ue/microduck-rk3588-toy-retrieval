// The RAII wrapper around rknn_context. The contract (calls, checks, ownership) is in
// include/md/rknn_model.h; md_bench uses it on the board.
// Written by Claude on 2026-12-09 at Ethan's request (he handed over the board step); see
// PROVENANCE.md and the "谁写什么" table in ../README.md.
#include "md/rknn_model.h"

#include <cstring>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <utility>

namespace md {

namespace {

void check(int ret, const char* call) {
    if (ret != RKNN_SUCC)
        throw std::runtime_error(std::string(call) + " failed: " + std::to_string(ret));
}

std::vector<char> read_model(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open model " + path);
    std::vector<char> bytes((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    if (bytes.empty()) throw std::runtime_error("empty model " + path);
    return bytes;
}

// Expected outputs, in order: per stride 8, 16, 32 the box, cls and sum maps.
constexpr int kNumOutputs = 9;

void expected_shape(int i, uint32_t& c, uint32_t& h, uint32_t& w) {
    const uint32_t g = static_cast<uint32_t>(kInput / kStrides[i / 3]);
    const uint32_t channels[3] = {4 * kRegMax, kNumClasses, 1};
    c = channels[i % 3];
    h = g;
    w = g;
}

}  // namespace

RknnModel::RknnModel(const std::string& path) {
    std::vector<char> bytes = read_model(path);
    check(rknn_init(&ctx_, bytes.data(), static_cast<uint32_t>(bytes.size()), 0, nullptr), "rknn_init");
    // From here on ctx_ is live. A throw inside a constructor does not run the destructor, so
    // every check below goes through the try block, which releases the context before rethrowing.
    try {
        rknn_input_output_num io{};
        check(rknn_query(ctx_, RKNN_QUERY_IN_OUT_NUM, &io, sizeof io), "rknn_query(IN_OUT_NUM)");
        if (io.n_input != 1 || io.n_output != kNumOutputs)
            throw std::runtime_error("model has " + std::to_string(io.n_input) + " inputs and " +
                                     std::to_string(io.n_output) + " outputs, want 1 and 9");
        out_attrs_.resize(kNumOutputs);
        for (int i = 0; i < kNumOutputs; ++i) {
            rknn_tensor_attr& a = out_attrs_[i];
            std::memset(&a, 0, sizeof a);
            a.index = static_cast<uint32_t>(i);
            check(rknn_query(ctx_, RKNN_QUERY_OUTPUT_ATTR, &a, sizeof a), "rknn_query(OUTPUT_ATTR)");
            uint32_t c, h, w;
            expected_shape(i, c, h, w);
            const bool shape_ok = a.n_dims == 4 && a.dims[0] == 1 && a.dims[1] == c &&
                                  a.dims[2] == h && a.dims[3] == w;
            if (a.type != RKNN_TENSOR_INT8 || a.fmt != RKNN_TENSOR_NCHW || !shape_ok)
                throw std::runtime_error(
                    "output " + std::to_string(i) + " (" + a.name + "): type " +
                    get_type_string(a.type) + ", fmt " + get_format_string(a.fmt) + ", dims [" +
                    std::to_string(a.dims[0]) + "," + std::to_string(a.dims[1]) + "," +
                    std::to_string(a.dims[2]) + "," + std::to_string(a.dims[3]) +
                    "]; want INT8 NCHW [1," + std::to_string(c) + "," + std::to_string(h) + "," +
                    std::to_string(w) + "]");
        }
    } catch (...) {
        rknn_destroy(ctx_);
        ctx_ = 0;
        throw;
    }
}

RknnModel::~RknnModel() {
    if (ctx_ != 0) rknn_destroy(ctx_);
}

RknnModel::RknnModel(RknnModel&& other) noexcept
    : ctx_(other.ctx_), out_attrs_(std::move(other.out_attrs_)) {
    other.ctx_ = 0;
}

RknnModel& RknnModel::operator=(RknnModel&& other) noexcept {
    if (this != &other) {
        if (ctx_ != 0) rknn_destroy(ctx_);
        ctx_ = other.ctx_;
        out_attrs_ = std::move(other.out_attrs_);
        other.ctx_ = 0;
    }
    return *this;
}

void RknnModel::run(const uint8_t* rgb, std::vector<RawOutput>& outs) {
    if (ctx_ == 0) throw std::logic_error("RknnModel::run on a moved-from model");
    rknn_input in{};
    in.index = 0;
    in.buf = const_cast<uint8_t*>(rgb);   // the runtime only reads it
    in.size = kInput * kInput * 3;
    in.pass_through = 0;
    in.type = RKNN_TENSOR_UINT8;
    in.fmt = RKNN_TENSOR_NHWC;
    check(rknn_inputs_set(ctx_, 1, &in), "rknn_inputs_set");
    check(rknn_run(ctx_, nullptr), "rknn_run");

    rknn_output raw[kNumOutputs];
    std::memset(raw, 0, sizeof raw);
    for (int i = 0; i < kNumOutputs; ++i) {
        raw[i].index = static_cast<uint32_t>(i);
        raw[i].want_float = 0;
    }
    check(rknn_outputs_get(ctx_, kNumOutputs, raw, nullptr), "rknn_outputs_get");
    // Copy out, then always release, also when a size check throws.
    try {
        outs.resize(kNumOutputs);
        for (int i = 0; i < kNumOutputs; ++i) {
            const rknn_tensor_attr& a = out_attrs_[i];
            RawOutput& o = outs[i];
            o.c = static_cast<int>(a.dims[1]);
            o.h = static_cast<int>(a.dims[2]);
            o.w = static_cast<int>(a.dims[3]);
            o.zp = a.zp;
            o.scale = a.scale;
            const size_t n = static_cast<size_t>(o.c) * o.h * o.w;
            if (raw[i].size != n)
                throw std::runtime_error("output " + std::to_string(i) + " has " +
                                         std::to_string(raw[i].size) + " bytes, want " +
                                         std::to_string(n));
            o.q.resize(n);
            std::memcpy(o.q.data(), raw[i].buf, n);
        }
    } catch (...) {
        rknn_outputs_release(ctx_, kNumOutputs, raw);
        throw;
    }
    check(rknn_outputs_release(ctx_, kNumOutputs, raw), "rknn_outputs_release");
}

std::string RknnModel::sdk_version() const {
    rknn_sdk_version v{};
    check(rknn_query(ctx_, RKNN_QUERY_SDK_VERSION, &v, sizeof v), "rknn_query(SDK_VERSION)");
    return std::string("API: ") + v.api_version + " / driver: " + v.drv_version;
}

}  // namespace md
