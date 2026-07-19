#include "nanollm/model.hpp"

#include "nanollm/model_io.hpp"
#include "nanollm/ops.hpp"
#include "nanollm/quant.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <exception>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace nanollm {
namespace {

void require_vec_dim(const Tensor& x, index_t dim, const char* name) {
    if (!((x.ndim() == 1 && x.size(0) == dim) ||
          (x.ndim() == 2 && x.size(0) == 1 && x.size(1) == dim))) {
        throw ShapeError(std::string(name) + " must have shape [" + std::to_string(dim) + "] or [1, " +
                         std::to_string(dim) + "], got " + x.shape().to_string());
    }
}

Tensor contiguous_vec(const Tensor& x, index_t dim) {
    require_vec_dim(x, dim, "activation");
    if (x.ndim() == 2) {
        Tensor flat = x.view({dim});
        return flat.is_contiguous() ? flat : flat.contiguous();
    }
    return x.is_contiguous() ? x : x.contiguous();
}

void linear(const Tensor& x_vec, const Tensor& weight, Tensor& out_vec) {
    if (out_vec.ndim() != 1 || out_vec.size(0) != weight.size(1)) {
        throw ShapeError("linear output must have shape [" + std::to_string(weight.size(1)) + "]");
    }
    if (!out_vec.is_contiguous()) {
        throw ValueError("linear output must be contiguous");
    }
    const Tensor x_row = contiguous_vec(x_vec, weight.size(0)).view({1, weight.size(0)});
    Tensor out_row = out_vec.view({1, out_vec.size(0)});
    matmul(x_row, weight, out_row);
}

void linear(const Tensor& x_vec, const QuantMatrix& weight, Tensor& out_vec) {
    linear_i8(contiguous_vec(x_vec, weight.rows), weight, out_vec);
}

void linear(const Tensor& x_vec, const QuantMatrix4& weight, Tensor& out_vec) {
    linear_i4(contiguous_vec(x_vec, weight.rows), weight, out_vec);
}


void add_bias_inplace(Tensor& vec, const Tensor& bias) {
    if (bias.empty()) return;
    if (vec.ndim() != 1 || bias.ndim() != 1 || vec.size(0) != bias.size(0)) {
        throw ShapeError("add_bias_inplace shape mismatch");
    }
    add_inplace(vec, bias);
}


f32 dot_stride(const f32* a, const f32* b, index_t n) {
    f32 sum = 0.0f;
    index_t i = 0;
    for (; i + 3 < n; i += 4) {
        sum += a[i] * b[i] + a[i + 1] * b[i + 1] + a[i + 2] * b[i + 2] + a[i + 3] * b[i + 3];
    }
    for (; i < n; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

}  // namespace

ForwardScratch ForwardScratch::make(const ModelConfig& config) {
    validate_model_config(config);
    const index_t head_dim = config.head_dim();
    const index_t q_dim = config.n_heads * head_dim;
    const index_t kv_dim = config.n_kv_heads * head_dim;
    ForwardScratch s;
    s.x = Tensor::empty({config.dim});
    s.x_norm = Tensor::empty({config.dim});
    s.q = Tensor::empty({q_dim});
    s.k = Tensor::empty({kv_dim});
    s.v = Tensor::empty({kv_dim});
    s.scores = Tensor::empty({config.context_len});
    s.attn_heads = Tensor::empty({q_dim});
    s.attn_vec = Tensor::empty({config.dim});
    s.attn_out = Tensor::empty({config.dim});
    s.gate = Tensor::empty({config.ffn_dim});
    s.up = Tensor::empty({config.ffn_dim});
    s.hidden = Tensor::empty({config.ffn_dim});
    s.ffn_out = Tensor::empty({config.dim});
    s.logits = Tensor::empty({config.vocab_size});
    return s;
}

void attention_decode(const Tensor& x,
                      const TransformerLayerWeights& weights,
                      const ModelConfig& config,
                      index_t layer,
                      index_t pos,
                      KVCache& cache,
                      ForwardScratch& scratch,
                      Tensor& out) {
    // Config/weights validated at LlamaModel construction / load (C-5).
    const index_t dim = config.dim;
    const index_t head_dim = config.head_dim();
    const index_t n_heads = config.n_heads;
    const index_t n_kv_heads = config.n_kv_heads;
    const index_t groups = config.kv_head_groups();
    const f32 scale = config.attention_scale();
    const bool use_sliding = config.layer_uses_sliding(layer);
    const index_t window = config.sliding_window;

    if (pos < 0 || pos >= config.context_len) {
        throw IndexError("attention position out of range");
    }
    if (cache.seq_len() != pos) {
        throw ValueError("attention_decode requires pos == cache.seq_len()");
    }
    if (out.shape() != Shape{dim} || !out.is_contiguous()) {
        out = Tensor::empty({dim});
    }

    const Tensor x_in = contiguous_vec(x, dim);
    rmsnorm(x_in, weights.attn_norm, scratch.x_norm, config.norm_eps, config.rms_norm_style);
    linear(scratch.x_norm, weights.wq, scratch.q);
    linear(scratch.x_norm, weights.wk, scratch.k);
    linear(scratch.x_norm, weights.wv, scratch.v);
    if (config.has_qkv_bias) {
        add_bias_inplace(scratch.q, weights.bq);
        add_bias_inplace(scratch.k, weights.bk);
        add_bias_inplace(scratch.v, weights.bv);
    }

    Tensor q_heads = scratch.q.view({n_heads, head_dim});
    Tensor k_heads = scratch.k.view({n_kv_heads, head_dim});
    Tensor v_heads = scratch.v.view({n_kv_heads, head_dim});
    rope_inplace(q_heads, pos, config, /*seq_len=*/pos + 1);
    rope_inplace(k_heads, pos, config, /*seq_len=*/pos + 1);
    cache.write(layer, pos, k_heads, v_heads);

    const Tensor k_all = cache.k_upto(layer, pos);
    const Tensor v_all = cache.v_upto(layer, pos);
    const index_t tlen = pos + 1;
    const f32* k_base = k_all.data();
    const f32* v_base = v_all.data();
    const index_t kv_stride = n_kv_heads * head_dim;
    // Sliding window: only attend to keys in [max(0, pos-window+1), pos].
    const index_t t_start =
        (use_sliding && window > 0) ? std::max<index_t>(0, pos - window + 1) : 0;

    Tensor score_view = scratch.scores.slice(0, 0, tlen);
    f32* scores = score_view.data();
    for (index_t h = 0; h < n_heads; ++h) {
        const index_t kv_h = h / groups;
        const f32* q_h = scratch.q.data() + h * head_dim;
        for (index_t t = 0; t < tlen; ++t) {
            if (t < t_start) {
                scores[t] = -1e9f;
                continue;
            }
            const f32* k_t = k_base + t * kv_stride + kv_h * head_dim;
            scores[t] = dot_stride(q_h, k_t, head_dim) * scale;
        }
        // Softcap applies only to active positions; apply to full vector then re-mask.
        softcap_inplace(score_view, config.attn_logit_softcap);
        for (index_t t = 0; t < t_start; ++t) {
            scores[t] = -1e9f;
        }
        softmax_inplace(score_view);

        f32* out_h = scratch.attn_heads.data() + h * head_dim;
        std::memset(out_h, 0, static_cast<std::size_t>(head_dim) * sizeof(f32));
        for (index_t t = t_start; t < tlen; ++t) {
            const f32 p = scores[t];
            const f32* v_t = v_base + t * kv_stride + kv_h * head_dim;
            index_t d = 0;
            for (; d + 3 < head_dim; d += 4) {
                out_h[d] += p * v_t[d];
                out_h[d + 1] += p * v_t[d + 1];
                out_h[d + 2] += p * v_t[d + 2];
                out_h[d + 3] += p * v_t[d + 3];
            }
            for (; d < head_dim; ++d) {
                out_h[d] += p * v_t[d];
            }
        }
    }

    linear(scratch.attn_heads, weights.wo, scratch.attn_vec);
    if (config.has_post_norms) {
        // Gemma2: residual += post_attn_norm(attn_out)
        rmsnorm(scratch.attn_vec, weights.post_attn_norm, scratch.attn_out, config.norm_eps,
                config.rms_norm_style);
        add(x_in, scratch.attn_out, out);
    } else {
        add(x_in, scratch.attn_vec, out);
    }
}

void swiglu_ffn(const Tensor& x,
                const TransformerLayerWeights& weights,
                const ModelConfig& config,
                ForwardScratch& scratch,
                Tensor& out) {
    // Config/weights validated at LlamaModel construction / load (C-5).
    const index_t dim = config.dim;
    if (out.shape() != Shape{dim} || !out.is_contiguous()) {
        out = Tensor::empty({dim});
    }

    const Tensor x_in = contiguous_vec(x, dim);
    rmsnorm(x_in, weights.ffn_norm, scratch.x_norm, config.norm_eps, config.rms_norm_style);

    if (config.num_experts > 0) {
        // Mixtral sparse MoE: top-k router over silu-gated experts.
        const index_t E = config.num_experts;
        const index_t top_k = config.num_experts_per_tok;
        if (E > 256) {
            throw ValueError("num_experts > 256 not supported in decode path");
        }
        f32 router_logits[256];
        f32 router_probs[256];
        // x_norm @ moe_router: moe_router is [dim, E]
        const f32* xn = scratch.x_norm.data();
        const f32* rw = weights.moe_router.data();
        for (index_t e = 0; e < E; ++e) {
            f32 s = 0.0f;
            for (index_t d = 0; d < dim; ++d) {
                s += xn[d] * rw[d * E + e];
            }
            router_logits[e] = s;
        }
        // softmax
        f32 maxv = router_logits[0];
        for (index_t e = 1; e < E; ++e) maxv = std::max(maxv, router_logits[e]);
        f32 sum = 0.0f;
        for (index_t e = 0; e < E; ++e) {
            router_probs[e] = std::exp(router_logits[e] - maxv);
            sum += router_probs[e];
        }
        const f32 inv = sum > 0.0f ? 1.0f / sum : 0.0f;
        for (index_t e = 0; e < E; ++e) router_probs[e] *= inv;
        // top-k
        index_t idx[256];
        f32 wts[256];
        for (index_t e = 0; e < E; ++e) idx[e] = e;
        // partial selection
        for (index_t k = 0; k < top_k; ++k) {
            index_t best = k;
            for (index_t e = k + 1; e < E; ++e) {
                if (router_probs[idx[e]] > router_probs[idx[best]]) best = e;
            }
            std::swap(idx[k], idx[best]);
        }
        f32 wsum = 0.0f;
        for (index_t k = 0; k < top_k; ++k) {
            wts[k] = router_probs[idx[k]];
            wsum += wts[k];
        }
        const f32 winv = wsum > 0.0f ? 1.0f / wsum : 0.0f;
        for (index_t k = 0; k < top_k; ++k) wts[k] *= winv;

        std::memset(scratch.ffn_out.data(), 0, static_cast<std::size_t>(dim) * sizeof(f32));
        for (index_t k = 0; k < top_k; ++k) {
            const auto ei = static_cast<std::size_t>(idx[k]);
            linear(scratch.x_norm, weights.expert_w_gate[ei], scratch.gate);
            linear(scratch.x_norm, weights.expert_w_up[ei], scratch.up);
            silu(scratch.gate, scratch.hidden);
            mul(scratch.hidden, scratch.up, scratch.hidden);
            linear(scratch.hidden, weights.expert_w_down[ei], scratch.attn_vec);
            const f32 wk = wts[k];
            f32* acc = scratch.ffn_out.data();
            const f32* src = scratch.attn_vec.data();
            for (index_t d = 0; d < dim; ++d) acc[d] += wk * src[d];
        }
    } else {
        linear(scratch.x_norm, weights.w_gate, scratch.gate);
        linear(scratch.x_norm, weights.w_up, scratch.up);
        if (config.hidden_act == HiddenAct::GeluTanh) {
            gelu_tanh(scratch.gate, scratch.hidden);
        } else {
            silu(scratch.gate, scratch.hidden);
        }
        mul(scratch.hidden, scratch.up, scratch.hidden);
        linear(scratch.hidden, weights.w_down, scratch.ffn_out);
    }

    if (config.has_post_norms) {
        rmsnorm(scratch.ffn_out, weights.post_ffn_norm, scratch.attn_vec, config.norm_eps,
                config.rms_norm_style);
        add(x_in, scratch.attn_vec, out);
    } else {
        add(x_in, scratch.ffn_out, out);
    }
}

void transformer_block_forward(const Tensor& x,
                               const TransformerLayerWeights& weights,
                               const ModelConfig& config,
                               index_t layer,
                               index_t pos,
                               KVCache& cache,
                               ForwardScratch& scratch,
                               Tensor& out) {
    const index_t dim = config.dim;
    if (out.shape() != Shape{dim} || !out.is_contiguous()) {
        out = Tensor::empty({dim});
    }
    scratch.x.copy_from(contiguous_vec(x, dim));
    attention_decode(scratch.x, weights, config, layer, pos, cache, scratch, scratch.attn_out);
    swiglu_ffn(scratch.attn_out, weights, config, scratch, out);
}


void attention_decode(const Tensor& x,
                      const QuantLayerWeights& weights,
                      const ModelConfig& config,
                      index_t layer,
                      index_t pos,
                      KVCache& cache,
                      ForwardScratch& scratch,
                      Tensor& out) {
    const index_t dim = config.dim;
    const index_t head_dim = config.head_dim();
    const index_t n_heads = config.n_heads;
    const index_t n_kv_heads = config.n_kv_heads;
    const index_t groups = config.kv_head_groups();
    const f32 scale = config.attention_scale();
    const bool use_sliding = config.layer_uses_sliding(layer);
    const index_t window = config.sliding_window;

    if (pos < 0 || pos >= config.context_len) {
        throw IndexError("attention position out of range");
    }
    if (cache.seq_len() != pos) {
        throw ValueError("attention_decode requires pos == cache.seq_len()");
    }
    if (out.shape() != Shape{dim} || !out.is_contiguous()) {
        out = Tensor::empty({dim});
    }

    const Tensor x_in = contiguous_vec(x, dim);
    rmsnorm(x_in, weights.attn_norm, scratch.x_norm, config.norm_eps, config.rms_norm_style);
    linear(scratch.x_norm, weights.wq, scratch.q);
    linear(scratch.x_norm, weights.wk, scratch.k);
    linear(scratch.x_norm, weights.wv, scratch.v);
    if (config.has_qkv_bias) {
        add_bias_inplace(scratch.q, weights.bq);
        add_bias_inplace(scratch.k, weights.bk);
        add_bias_inplace(scratch.v, weights.bv);
    }

    Tensor q_heads = scratch.q.view({n_heads, head_dim});
    Tensor k_heads = scratch.k.view({n_kv_heads, head_dim});
    Tensor v_heads = scratch.v.view({n_kv_heads, head_dim});
    rope_inplace(q_heads, pos, config, /*seq_len=*/pos + 1);
    rope_inplace(k_heads, pos, config, /*seq_len=*/pos + 1);
    cache.write(layer, pos, k_heads, v_heads);

    const Tensor k_all = cache.k_upto(layer, pos);
    const Tensor v_all = cache.v_upto(layer, pos);
    const index_t tlen = pos + 1;
    const f32* k_base = k_all.data();
    const f32* v_base = v_all.data();
    const index_t kv_stride = n_kv_heads * head_dim;
    const index_t t_start =
        (use_sliding && window > 0) ? std::max<index_t>(0, pos - window + 1) : 0;

    Tensor score_view = scratch.scores.slice(0, 0, tlen);
    f32* scores = score_view.data();
    for (index_t h = 0; h < n_heads; ++h) {
        const index_t kv_h = h / groups;
        const f32* q_h = scratch.q.data() + h * head_dim;
        for (index_t t = 0; t < tlen; ++t) {
            if (t < t_start) {
                scores[t] = -1e9f;
                continue;
            }
            const f32* k_t = k_base + t * kv_stride + kv_h * head_dim;
            scores[t] = dot_stride(q_h, k_t, head_dim) * scale;
        }
        softcap_inplace(score_view, config.attn_logit_softcap);
        for (index_t t = 0; t < t_start; ++t) scores[t] = -1e9f;
        softmax_inplace(score_view);

        f32* out_h = scratch.attn_heads.data() + h * head_dim;
        std::memset(out_h, 0, static_cast<std::size_t>(head_dim) * sizeof(f32));
        for (index_t t = t_start; t < tlen; ++t) {
            const f32 p = scores[t];
            const f32* v_t = v_base + t * kv_stride + kv_h * head_dim;
            index_t d = 0;
            for (; d + 3 < head_dim; d += 4) {
                out_h[d] += p * v_t[d];
                out_h[d + 1] += p * v_t[d + 1];
                out_h[d + 2] += p * v_t[d + 2];
                out_h[d + 3] += p * v_t[d + 3];
            }
            for (; d < head_dim; ++d) {
                out_h[d] += p * v_t[d];
            }
        }
    }

    linear(scratch.attn_heads, weights.wo, scratch.attn_vec);
    if (config.has_post_norms) {
        rmsnorm(scratch.attn_vec, weights.post_attn_norm, scratch.attn_out, config.norm_eps,
                config.rms_norm_style);
        add(x_in, scratch.attn_out, out);
    } else {
        add(x_in, scratch.attn_vec, out);
    }
}

void swiglu_ffn(const Tensor& x,
                const QuantLayerWeights& weights,
                const ModelConfig& config,
                ForwardScratch& scratch,
                Tensor& out) {
    const index_t dim = config.dim;
    if (out.shape() != Shape{dim} || !out.is_contiguous()) {
        out = Tensor::empty({dim});
    }

    const Tensor x_in = contiguous_vec(x, dim);
    rmsnorm(x_in, weights.ffn_norm, scratch.x_norm, config.norm_eps, config.rms_norm_style);

    if (config.num_experts > 0) {
        const index_t E = config.num_experts;
        const index_t top_k = config.num_experts_per_tok;
        if (E > 256) throw ValueError("num_experts > 256 not supported in decode path");
        f32 router_logits[256];
        f32 router_probs[256];
        const f32* xn = scratch.x_norm.data();
        const f32* rw = weights.moe_router.data();
        for (index_t e = 0; e < E; ++e) {
            f32 s = 0.0f;
            for (index_t d = 0; d < dim; ++d) s += xn[d] * rw[d * E + e];
            router_logits[e] = s;
        }
        f32 maxv = router_logits[0];
        for (index_t e = 1; e < E; ++e) maxv = std::max(maxv, router_logits[e]);
        f32 sum = 0.0f;
        for (index_t e = 0; e < E; ++e) {
            router_probs[e] = std::exp(router_logits[e] - maxv);
            sum += router_probs[e];
        }
        const f32 inv = sum > 0.0f ? 1.0f / sum : 0.0f;
        for (index_t e = 0; e < E; ++e) router_probs[e] *= inv;
        index_t idx[256];
        f32 wts[256];
        for (index_t e = 0; e < E; ++e) idx[e] = e;
        for (index_t k = 0; k < top_k; ++k) {
            index_t best = k;
            for (index_t e = k + 1; e < E; ++e) {
                if (router_probs[idx[e]] > router_probs[idx[best]]) best = e;
            }
            std::swap(idx[k], idx[best]);
        }
        f32 wsum = 0.0f;
        for (index_t k = 0; k < top_k; ++k) {
            wts[k] = router_probs[idx[k]];
            wsum += wts[k];
        }
        const f32 winv = wsum > 0.0f ? 1.0f / wsum : 0.0f;
        for (index_t k = 0; k < top_k; ++k) wts[k] *= winv;

        std::memset(scratch.ffn_out.data(), 0, static_cast<std::size_t>(dim) * sizeof(f32));
        for (index_t k = 0; k < top_k; ++k) {
            const auto ei = static_cast<std::size_t>(idx[k]);
            linear(scratch.x_norm, weights.expert_w_gate[ei], scratch.gate);
            linear(scratch.x_norm, weights.expert_w_up[ei], scratch.up);
            silu(scratch.gate, scratch.hidden);
            mul(scratch.hidden, scratch.up, scratch.hidden);
            linear(scratch.hidden, weights.expert_w_down[ei], scratch.attn_vec);
            const f32 wk = wts[k];
            f32* acc = scratch.ffn_out.data();
            const f32* src = scratch.attn_vec.data();
            for (index_t d = 0; d < dim; ++d) acc[d] += wk * src[d];
        }
    } else {
        linear(scratch.x_norm, weights.w_gate, scratch.gate);
        linear(scratch.x_norm, weights.w_up, scratch.up);
        if (config.hidden_act == HiddenAct::GeluTanh) {
            gelu_tanh(scratch.gate, scratch.hidden);
        } else {
            silu(scratch.gate, scratch.hidden);
        }
        mul(scratch.hidden, scratch.up, scratch.hidden);
        linear(scratch.hidden, weights.w_down, scratch.ffn_out);
    }

    if (config.has_post_norms) {
        rmsnorm(scratch.ffn_out, weights.post_ffn_norm, scratch.attn_vec, config.norm_eps,
                config.rms_norm_style);
        add(x_in, scratch.attn_vec, out);
    } else {
        add(x_in, scratch.ffn_out, out);
    }
}

void transformer_block_forward(const Tensor& x,
                               const QuantLayerWeights& weights,
                               const ModelConfig& config,
                               index_t layer,
                               index_t pos,
                               KVCache& cache,
                               ForwardScratch& scratch,
                               Tensor& out) {
    const index_t dim = config.dim;
    if (out.shape() != Shape{dim} || !out.is_contiguous()) {
        out = Tensor::empty({dim});
    }
    scratch.x.copy_from(contiguous_vec(x, dim));
    attention_decode(scratch.x, weights, config, layer, pos, cache, scratch, scratch.attn_out);
    swiglu_ffn(scratch.attn_out, weights, config, scratch, out);
}


void attention_decode(const Tensor& x,
                      const Quant4LayerWeights& weights,
                      const ModelConfig& config,
                      index_t layer,
                      index_t pos,
                      KVCache& cache,
                      ForwardScratch& scratch,
                      Tensor& out) {
    const index_t dim = config.dim;
    const index_t head_dim = config.head_dim();
    const index_t n_heads = config.n_heads;
    const index_t n_kv_heads = config.n_kv_heads;
    const index_t groups = config.kv_head_groups();
    const f32 scale = config.attention_scale();
    const bool use_sliding = config.layer_uses_sliding(layer);
    const index_t window = config.sliding_window;

    if (pos < 0 || pos >= config.context_len) {
        throw IndexError("attention position out of range");
    }
    if (cache.seq_len() != pos) {
        throw ValueError("attention_decode requires pos == cache.seq_len()");
    }
    if (out.shape() != Shape{dim} || !out.is_contiguous()) {
        out = Tensor::empty({dim});
    }

    const Tensor x_in = contiguous_vec(x, dim);
    rmsnorm(x_in, weights.attn_norm, scratch.x_norm, config.norm_eps, config.rms_norm_style);
    linear(scratch.x_norm, weights.wq, scratch.q);
    linear(scratch.x_norm, weights.wk, scratch.k);
    linear(scratch.x_norm, weights.wv, scratch.v);
    if (config.has_qkv_bias) {
        add_bias_inplace(scratch.q, weights.bq);
        add_bias_inplace(scratch.k, weights.bk);
        add_bias_inplace(scratch.v, weights.bv);
    }

    Tensor q_heads = scratch.q.view({n_heads, head_dim});
    Tensor k_heads = scratch.k.view({n_kv_heads, head_dim});
    Tensor v_heads = scratch.v.view({n_kv_heads, head_dim});
    rope_inplace(q_heads, pos, config, /*seq_len=*/pos + 1);
    rope_inplace(k_heads, pos, config, /*seq_len=*/pos + 1);
    cache.write(layer, pos, k_heads, v_heads);

    const Tensor k_all = cache.k_upto(layer, pos);
    const Tensor v_all = cache.v_upto(layer, pos);
    const index_t tlen = pos + 1;
    const f32* k_base = k_all.data();
    const f32* v_base = v_all.data();
    const index_t kv_stride = n_kv_heads * head_dim;
    const index_t t_start =
        (use_sliding && window > 0) ? std::max<index_t>(0, pos - window + 1) : 0;

    Tensor score_view = scratch.scores.slice(0, 0, tlen);
    f32* scores = score_view.data();
    for (index_t h = 0; h < n_heads; ++h) {
        const index_t kv_h = h / groups;
        const f32* q_h = scratch.q.data() + h * head_dim;
        for (index_t t = 0; t < tlen; ++t) {
            if (t < t_start) {
                scores[t] = -1e9f;
                continue;
            }
            const f32* k_t = k_base + t * kv_stride + kv_h * head_dim;
            scores[t] = dot_stride(q_h, k_t, head_dim) * scale;
        }
        softcap_inplace(score_view, config.attn_logit_softcap);
        for (index_t t = 0; t < t_start; ++t) scores[t] = -1e9f;
        softmax_inplace(score_view);

        f32* out_h = scratch.attn_heads.data() + h * head_dim;
        std::memset(out_h, 0, static_cast<std::size_t>(head_dim) * sizeof(f32));
        for (index_t t = t_start; t < tlen; ++t) {
            const f32 p = scores[t];
            const f32* v_t = v_base + t * kv_stride + kv_h * head_dim;
            index_t d = 0;
            for (; d + 3 < head_dim; d += 4) {
                out_h[d] += p * v_t[d];
                out_h[d + 1] += p * v_t[d + 1];
                out_h[d + 2] += p * v_t[d + 2];
                out_h[d + 3] += p * v_t[d + 3];
            }
            for (; d < head_dim; ++d) {
                out_h[d] += p * v_t[d];
            }
        }
    }

    linear(scratch.attn_heads, weights.wo, scratch.attn_vec);
    if (config.has_post_norms) {
        rmsnorm(scratch.attn_vec, weights.post_attn_norm, scratch.attn_out, config.norm_eps,
                config.rms_norm_style);
        add(x_in, scratch.attn_out, out);
    } else {
        add(x_in, scratch.attn_vec, out);
    }
}

void swiglu_ffn(const Tensor& x,
                const Quant4LayerWeights& weights,
                const ModelConfig& config,
                ForwardScratch& scratch,
                Tensor& out) {
    const index_t dim = config.dim;
    if (out.shape() != Shape{dim} || !out.is_contiguous()) {
        out = Tensor::empty({dim});
    }

    const Tensor x_in = contiguous_vec(x, dim);
    rmsnorm(x_in, weights.ffn_norm, scratch.x_norm, config.norm_eps, config.rms_norm_style);

    if (config.num_experts > 0) {
        const index_t E = config.num_experts;
        const index_t top_k = config.num_experts_per_tok;
        if (E > 256) throw ValueError("num_experts > 256 not supported in decode path");
        f32 router_logits[256];
        f32 router_probs[256];
        const f32* xn = scratch.x_norm.data();
        const f32* rw = weights.moe_router.data();
        for (index_t e = 0; e < E; ++e) {
            f32 s = 0.0f;
            for (index_t d = 0; d < dim; ++d) s += xn[d] * rw[d * E + e];
            router_logits[e] = s;
        }
        f32 maxv = router_logits[0];
        for (index_t e = 1; e < E; ++e) maxv = std::max(maxv, router_logits[e]);
        f32 sum = 0.0f;
        for (index_t e = 0; e < E; ++e) {
            router_probs[e] = std::exp(router_logits[e] - maxv);
            sum += router_probs[e];
        }
        const f32 inv = sum > 0.0f ? 1.0f / sum : 0.0f;
        for (index_t e = 0; e < E; ++e) router_probs[e] *= inv;
        index_t idx[256];
        f32 wts[256];
        for (index_t e = 0; e < E; ++e) idx[e] = e;
        for (index_t k = 0; k < top_k; ++k) {
            index_t best = k;
            for (index_t e = k + 1; e < E; ++e) {
                if (router_probs[idx[e]] > router_probs[idx[best]]) best = e;
            }
            std::swap(idx[k], idx[best]);
        }
        f32 wsum = 0.0f;
        for (index_t k = 0; k < top_k; ++k) {
            wts[k] = router_probs[idx[k]];
            wsum += wts[k];
        }
        const f32 winv = wsum > 0.0f ? 1.0f / wsum : 0.0f;
        for (index_t k = 0; k < top_k; ++k) wts[k] *= winv;

        std::memset(scratch.ffn_out.data(), 0, static_cast<std::size_t>(dim) * sizeof(f32));
        for (index_t k = 0; k < top_k; ++k) {
            const auto ei = static_cast<std::size_t>(idx[k]);
            linear(scratch.x_norm, weights.expert_w_gate[ei], scratch.gate);
            linear(scratch.x_norm, weights.expert_w_up[ei], scratch.up);
            silu(scratch.gate, scratch.hidden);
            mul(scratch.hidden, scratch.up, scratch.hidden);
            linear(scratch.hidden, weights.expert_w_down[ei], scratch.attn_vec);
            const f32 wk = wts[k];
            f32* acc = scratch.ffn_out.data();
            const f32* src = scratch.attn_vec.data();
            for (index_t d = 0; d < dim; ++d) acc[d] += wk * src[d];
        }
    } else {
        linear(scratch.x_norm, weights.w_gate, scratch.gate);
        linear(scratch.x_norm, weights.w_up, scratch.up);
        if (config.hidden_act == HiddenAct::GeluTanh) {
            gelu_tanh(scratch.gate, scratch.hidden);
        } else {
            silu(scratch.gate, scratch.hidden);
        }
        mul(scratch.hidden, scratch.up, scratch.hidden);
        linear(scratch.hidden, weights.w_down, scratch.ffn_out);
    }

    if (config.has_post_norms) {
        rmsnorm(scratch.ffn_out, weights.post_ffn_norm, scratch.attn_vec, config.norm_eps,
                config.rms_norm_style);
        add(x_in, scratch.attn_vec, out);
    } else {
        add(x_in, scratch.ffn_out, out);
    }
}

void transformer_block_forward(const Tensor& x,
                               const Quant4LayerWeights& weights,
                               const ModelConfig& config,
                               index_t layer,
                               index_t pos,
                               KVCache& cache,
                               ForwardScratch& scratch,
                               Tensor& out) {
    const index_t dim = config.dim;
    if (out.shape() != Shape{dim} || !out.is_contiguous()) {
        out = Tensor::empty({dim});
    }
    scratch.x.copy_from(contiguous_vec(x, dim));
    attention_decode(scratch.x, weights, config, layer, pos, cache, scratch, scratch.attn_out);
    swiglu_ffn(scratch.attn_out, weights, config, scratch, out);
}

LlamaModel::LlamaModel(ModelConfig config, ModelWeights weights)
    : config_(config),
      kind_(ModelWeightKind::F32),
      weights_(std::move(weights)),
      cache_(config_, config_.context_len),
      scratch_(ForwardScratch::make(config_)) {
    weights_.validate(config_);
}

LlamaModel::LlamaModel(ModelConfig config, QuantModelWeights qweights)
    : config_(config),
      kind_(ModelWeightKind::Int8),
      qweights_(std::move(qweights)),
      cache_(config_, config_.context_len),
      scratch_(ForwardScratch::make(config_)) {
    qweights_.validate(config_);
}

LlamaModel::LlamaModel(ModelConfig config, Quant4ModelWeights q4weights)
    : config_(config),
      kind_(ModelWeightKind::Int4),
      q4weights_(std::move(q4weights)),
      cache_(config_, config_.context_len),
      scratch_(ForwardScratch::make(config_)) {
    q4weights_.validate(config_);
}

LlamaModel LlamaModel::with_synthetic_weights(ModelConfig config, std::uint32_t seed) {
    auto weights = make_synthetic_weights(config, seed);
    return LlamaModel(std::move(config), std::move(weights));
}

LlamaModel LlamaModel::with_synthetic_int8_weights(ModelConfig config, std::uint32_t seed) {
    auto weights = make_synthetic_weights(config, seed);
    auto qweights = quantize_model_weights(weights);
    return LlamaModel(std::move(config), std::move(qweights));
}

LlamaModel LlamaModel::with_synthetic_int4_weights(ModelConfig config, std::uint32_t seed,
                                                   index_t group_size) {
    auto weights = make_synthetic_weights(config, seed);
    auto q4 = quantize_model_weights_int4(weights, group_size);
    return LlamaModel(std::move(config), std::move(q4));
}

LlamaModel LlamaModel::load(const std::string& path) {
    auto file = load_model(path);
    if (file.weight_format == WeightFormat::Int8PerColumn) {
        return LlamaModel(std::move(file.config), std::move(file.qweights));
    }
    if (file.weight_format == WeightFormat::Int4Grouped) {
        return LlamaModel(std::move(file.config), std::move(file.q4weights));
    }
    return LlamaModel(std::move(file.config), std::move(file.weights));
}

const ModelWeights& LlamaModel::weights() const {
    if (kind_ != ModelWeightKind::F32) {
        throw ValueError("model does not use f32 weights; call quant_weights()/quant4_weights()");
    }
    return weights_;
}

const QuantModelWeights& LlamaModel::quant_weights() const {
    if (kind_ != ModelWeightKind::Int8) {
        throw ValueError("model does not use int8 weights");
    }
    return qweights_;
}

const Quant4ModelWeights& LlamaModel::quant4_weights() const {
    if (kind_ != ModelWeightKind::Int4) {
        throw ValueError("model does not use int4 weights");
    }
    return q4weights_;
}

void LlamaModel::reset_cache() { cache_.reset(); }

void LlamaModel::ensure_cache_ready(index_t pos) {
    if (pos != cache_.seq_len()) {
        throw ValueError("forward requires pos == cache.seq_len() (got pos=" + std::to_string(pos) +
                         ", seq_len=" + std::to_string(cache_.seq_len()) + ")");
    }
    if (pos >= config_.context_len) {
        throw ValueError("position exceeds context_len");
    }
}

Tensor LlamaModel::forward_layer(index_t layer, const Tensor& x, index_t pos) {
    if (layer < 0 || layer >= config_.n_layers) {
        throw IndexError("forward_layer index out of range");
    }
    ensure_cache_ready(pos);
    Tensor out = Tensor::empty({config_.dim});
    if (kind_ == ModelWeightKind::Int8) {
        transformer_block_forward(x, qweights_.layers[static_cast<std::size_t>(layer)], config_, layer,
                                  pos, cache_, scratch_, out);
    } else if (kind_ == ModelWeightKind::Int4) {
        transformer_block_forward(x, q4weights_.layers[static_cast<std::size_t>(layer)], config_, layer,
                                  pos, cache_, scratch_, out);
    } else {
        transformer_block_forward(x, weights_.layers[static_cast<std::size_t>(layer)], config_, layer,
                                  pos, cache_, scratch_, out);
    }
    return out;
}

Tensor LlamaModel::forward_token(index_t token_id, index_t pos) {
    return forward_token(cache_, token_id, pos);
}

void BatchScratch::ensure(const ModelConfig& config, index_t rows) {
    if (rows < 0) {
        throw ValueError("BatchScratch rows must be non-negative");
    }
    if (rows == 0) {
        return;
    }
    if (capacity >= rows && !x.empty()) {
        return;
    }
    const index_t head_dim = config.head_dim();
    const index_t q_dim = config.n_heads * head_dim;
    const index_t kv_dim = config.n_kv_heads * head_dim;
    // Grow with a little headroom to avoid thrashing.
    const index_t cap = std::max(rows, std::max<index_t>(capacity * 2, 8));
    capacity = cap;
    x = Tensor::empty({cap, config.dim});
    x_norm = Tensor::empty({cap, config.dim});
    q = Tensor::empty({cap, q_dim});
    k = Tensor::empty({cap, kv_dim});
    v = Tensor::empty({cap, kv_dim});
    attn_heads = Tensor::empty({cap, q_dim});
    attn_vec = Tensor::empty({cap, config.dim});
    attn_out = Tensor::empty({cap, config.dim});
    gate = Tensor::empty({cap, config.ffn_dim});
    up = Tensor::empty({cap, config.ffn_dim});
    hidden = Tensor::empty({cap, config.ffn_dim});
    ffn_out = Tensor::empty({cap, config.dim});
}

void BatchScratch::ensure_logits(const ModelConfig& config, index_t rows) {
    if (rows < 0) {
        throw ValueError("BatchScratch rows must be non-negative");
    }
    if (rows == 0 || (logits_capacity >= rows && !logits.empty())) {
        return;
    }
    const index_t cap = std::max(rows, std::max<index_t>(logits_capacity * 2, 8));
    logits_capacity = cap;
    logits = Tensor::empty({cap, config.vocab_size});
}

namespace {

void add_bias_rows(Tensor& mat, const Tensor& bias) {
    if (bias.empty()) return;
    if (mat.ndim() != 2 || bias.ndim() != 1 || mat.size(1) != bias.size(0)) {
        throw ShapeError("add_bias_rows shape mismatch");
    }
    const index_t T = mat.size(0);
    const index_t N = mat.size(1);
    f32* m = mat.data();
    const f32* b = bias.data();
    for (index_t t = 0; t < T; ++t) {
        f32* row = m + t * N;
        for (index_t n = 0; n < N; ++n) {
            row[n] += b[n];
        }
    }
}

void linear_rows(const Tensor& x, const Tensor& weight, Tensor& out) {
    // x [T,K], weight [K,N], out [T,N]
    matmul(x, weight, out);
}

void linear_rows(const Tensor& x, const QuantMatrix& weight, Tensor& out) {
    matmul_f32_i8(x, weight, out);
}

void linear_rows(const Tensor& x, const QuantMatrix4& weight, Tensor& out) {
    matmul_f32_i4(x, weight, out);
}

template <typename LayerW>
void attention_prefill(const Tensor& x_rows,  // [T, dim]
                       const LayerW& weights,
                       const ModelConfig& config,
                       index_t layer,
                       index_t start_pos,
                       KVCache& cache,
                       BatchScratch& scratch,
                       Tensor& out_rows) {  // [T, dim]
    const index_t T = x_rows.size(0);
    const index_t dim = config.dim;
    const index_t head_dim = config.head_dim();
    const index_t n_heads = config.n_heads;
    const index_t n_kv = config.n_kv_heads;
    const f32 scale = config.attention_scale();
    const index_t window =
        config.layer_uses_sliding(layer) ? config.sliding_window : 0;
    const index_t q_dim = n_heads * head_dim;
    const index_t kv_dim = n_kv * head_dim;

    Tensor x = x_rows.slice(0, 0, T);
    Tensor x_norm = scratch.x_norm.slice(0, 0, T);
    Tensor q = scratch.q.slice(0, 0, T);
    Tensor k = scratch.k.slice(0, 0, T);
    Tensor v = scratch.v.slice(0, 0, T);
    Tensor attn_heads = scratch.attn_heads.slice(0, 0, T);
    Tensor attn_vec = scratch.attn_vec.slice(0, 0, T);
    Tensor attn_out = scratch.attn_out.slice(0, 0, T);

    rmsnorm(x, weights.attn_norm, x_norm, config.norm_eps, config.rms_norm_style);
    linear_rows(x_norm, weights.wq, q);
    linear_rows(x_norm, weights.wk, k);
    linear_rows(x_norm, weights.wv, v);
    if (config.has_qkv_bias) {
        add_bias_rows(q, weights.bq);
        add_bias_rows(k, weights.bk);
        add_bias_rows(v, weights.bv);
    }

    Tensor q_view = q.view({T, n_heads, head_dim});
    Tensor k_view = k.view({T, n_kv, head_dim});
    Tensor v_view = v.view({T, n_kv, head_dim});
    if (rope_inv_freq_depends_on_seq_len(config.rope_scaling)) {
        // Match the per-token decode path exactly: each position selects its
        // inv_freq table with seq_len = pos + 1 (LongRoPE switches short/long
        // factors per position; a single table for the whole batch would rotate
        // early positions with the wrong factors on long prompts).
        for (index_t t = 0; t < T; ++t) {
            const index_t pos = start_pos + t;
            Tensor q_row = q.slice(0, t, t + 1).view({n_heads, head_dim});
            Tensor k_row = k.slice(0, t, t + 1).view({n_kv, head_dim});
            rope_inplace(q_row, pos, config, /*seq_len=*/pos + 1);
            rope_inplace(k_row, pos, config, /*seq_len=*/pos + 1);
        }
    } else {
        const index_t rope_seq = start_pos + T;
        rope_inplace(q_view, start_pos, config, rope_seq);
        rope_inplace(k_view, start_pos, config, rope_seq);
    }

    cache.write_range(layer, start_pos, k_view, v_view);

    const index_t total_kv = start_pos + T;
    const Tensor k_all = cache.k_upto(layer, total_kv - 1);
    const Tensor v_all = cache.v_upto(layer, total_kv - 1);
    Tensor attn_view = attn_heads.view({T, n_heads, head_dim});
    fused_attention_causal(q_view, k_all, v_all, attn_view, scale, start_pos, /*kv_pos0=*/0, window,
                           config.attn_logit_softcap);

    // wo: [q_dim, dim]; attn_heads is [T, q_dim]
    linear_rows(attn_heads, weights.wo, attn_vec);
    if (config.has_post_norms) {
        rmsnorm(attn_vec, weights.post_attn_norm, attn_out, config.norm_eps, config.rms_norm_style);
        add(x, attn_out, out_rows);
    } else {
        add(x, attn_vec, out_rows);
    }
    (void)dim;
    (void)q_dim;
    (void)kv_dim;
}

template <typename LayerW>
void ffn_prefill(const Tensor& x_rows, const LayerW& weights, const ModelConfig& config,
                 BatchScratch& scratch, Tensor& out_rows) {
    const index_t T = x_rows.size(0);
    const index_t dim = config.dim;
    Tensor x = x_rows.slice(0, 0, T);
    Tensor x_norm = scratch.x_norm.slice(0, 0, T);
    Tensor gate = scratch.gate.slice(0, 0, T);
    Tensor up = scratch.up.slice(0, 0, T);
    Tensor hidden = scratch.hidden.slice(0, 0, T);
    Tensor ffn_out = scratch.ffn_out.slice(0, 0, T);
    Tensor tmp = scratch.attn_vec.slice(0, 0, T);

    rmsnorm(x, weights.ffn_norm, x_norm, config.norm_eps, config.rms_norm_style);

    if (config.num_experts > 0) {
        // MoE: per-token routing (batch expert GEMMs would need grouping; correct first).
        ffn_out.fill(0.0f);
        for (index_t t = 0; t < T; ++t) {
            Tensor xn = x_norm.slice(0, t, t + 1).view({dim});
            Tensor fo = ffn_out.slice(0, t, t + 1).view({dim});
            // Reuse single-row path via temporary ForwardScratch-like buffers in batch scratch.
            Tensor g = gate.slice(0, t, t + 1).view({config.ffn_dim});
            Tensor u = up.slice(0, t, t + 1).view({config.ffn_dim});
            Tensor h = hidden.slice(0, t, t + 1).view({config.ffn_dim});
            Tensor av = tmp.slice(0, t, t + 1).view({dim});

            const index_t E = config.num_experts;
            const index_t top_k = config.num_experts_per_tok;
            if (E > 256) throw ValueError("num_experts > 256 not supported");
            f32 router_logits[256];
            f32 router_probs[256];
            const f32* xnd = xn.data();
            const f32* rw = weights.moe_router.data();
            for (index_t e = 0; e < E; ++e) {
                f32 s = 0.0f;
                for (index_t d = 0; d < dim; ++d) s += xnd[d] * rw[d * E + e];
                router_logits[e] = s;
            }
            f32 maxv = router_logits[0];
            for (index_t e = 1; e < E; ++e) maxv = std::max(maxv, router_logits[e]);
            f32 sum = 0.0f;
            for (index_t e = 0; e < E; ++e) {
                router_probs[e] = std::exp(router_logits[e] - maxv);
                sum += router_probs[e];
            }
            const f32 inv = sum > 0.0f ? 1.0f / sum : 0.0f;
            for (index_t e = 0; e < E; ++e) router_probs[e] *= inv;
            index_t idx[256];
            f32 wts[256];
            for (index_t e = 0; e < E; ++e) idx[e] = e;
            for (index_t k = 0; k < top_k; ++k) {
                index_t best = k;
                for (index_t e = k + 1; e < E; ++e) {
                    if (router_probs[idx[e]] > router_probs[idx[best]]) best = e;
                }
                std::swap(idx[k], idx[best]);
            }
            f32 wsum = 0.0f;
            for (index_t k = 0; k < top_k; ++k) {
                wts[k] = router_probs[idx[k]];
                wsum += wts[k];
            }
            const f32 winv = wsum > 0.0f ? 1.0f / wsum : 0.0f;
            for (index_t k = 0; k < top_k; ++k) wts[k] *= winv;

            fo.fill(0.0f);
            for (index_t k = 0; k < top_k; ++k) {
                const auto ei = static_cast<std::size_t>(idx[k]);
                linear(xn, weights.expert_w_gate[ei], g);
                linear(xn, weights.expert_w_up[ei], u);
                silu(g, h);
                mul(h, u, h);
                linear(h, weights.expert_w_down[ei], av);
                const f32 wk = wts[k];
                f32* acc = fo.data();
                const f32* src = av.data();
                for (index_t d = 0; d < dim; ++d) acc[d] += wk * src[d];
            }
        }
    } else {
        linear_rows(x_norm, weights.w_gate, gate);
        linear_rows(x_norm, weights.w_up, up);
        if (config.hidden_act == HiddenAct::GeluTanh) {
            gelu_tanh(gate, hidden);
        } else {
            silu(gate, hidden);
        }
        mul(hidden, up, hidden);
        linear_rows(hidden, weights.w_down, ffn_out);
    }

    if (config.has_post_norms) {
        rmsnorm(ffn_out, weights.post_ffn_norm, tmp, config.norm_eps, config.rms_norm_style);
        add(x, tmp, out_rows);
    } else {
        add(x, ffn_out, out_rows);
    }
}

template <typename LayerW>
void transformer_block_prefill(const Tensor& x_rows, const LayerW& weights, const ModelConfig& config,
                               index_t layer, index_t start_pos, KVCache& cache, BatchScratch& scratch,
                               Tensor& out_rows) {
    const index_t T = x_rows.size(0);
    Tensor mid = scratch.attn_out.slice(0, 0, T);
    attention_prefill(x_rows, weights, config, layer, start_pos, cache, scratch, mid);
    ffn_prefill(mid, weights, config, scratch, out_rows);
}

}  // namespace

void LlamaModel::ensure_cache_ready(const KVCache& cache, index_t pos) {
    if (pos != cache.seq_len()) {
        throw ValueError("forward requires pos == cache.seq_len() (got pos=" + std::to_string(pos) +
                         ", seq_len=" + std::to_string(cache.seq_len()) + ")");
    }
    if (pos >= config_.context_len) {
        throw ValueError("position exceeds context_len");
    }
}

Tensor LlamaModel::forward_token(KVCache& cache, index_t token_id, index_t pos) {
    return forward_token(cache, token_id, pos, scratch_);
}

Tensor LlamaModel::forward_token(KVCache& cache, index_t token_id, index_t pos,
                                 ForwardScratch& scratch) {
    ensure_cache_ready(cache, pos);
    if (token_id < 0 || token_id >= config_.vocab_size) {
        throw IndexError("token id out of range");
    }

    if (kind_ == ModelWeightKind::Int8 && qweights_.emb_quantized) {
        embedding_lookup_i8(qweights_.tok_embeddings_q, token_id, scratch.x);
    } else {
        const Tensor& emb = (kind_ == ModelWeightKind::Int8) ? qweights_.tok_embeddings
                          : (kind_ == ModelWeightKind::Int4) ? q4weights_.tok_embeddings
                                                             : weights_.tok_embeddings;
        const Tensor embedded = embedding_lookup(emb, {token_id});
        scratch.x.copy_from(embedded.view({config_.dim}));
    }
    if (config_.embed_scale != 1.0f && config_.embed_scale > 0.0f) {
        mul_scalar(scratch.x, config_.embed_scale, scratch.x);
    }

    for (index_t layer = 0; layer < config_.n_layers; ++layer) {
        if (kind_ == ModelWeightKind::Int8) {
            transformer_block_forward(scratch.x, qweights_.layers[static_cast<std::size_t>(layer)],
                                      config_, layer, pos, cache, scratch, scratch.ffn_out);
        } else if (kind_ == ModelWeightKind::Int4) {
            transformer_block_forward(scratch.x, q4weights_.layers[static_cast<std::size_t>(layer)],
                                      config_, layer, pos, cache, scratch, scratch.ffn_out);
        } else {
            transformer_block_forward(scratch.x, weights_.layers[static_cast<std::size_t>(layer)],
                                      config_, layer, pos, cache, scratch, scratch.ffn_out);
        }
        scratch.x.copy_from(scratch.ffn_out);
    }

    const Tensor& final_norm = (kind_ == ModelWeightKind::Int8) ? qweights_.final_norm
                             : (kind_ == ModelWeightKind::Int4) ? q4weights_.final_norm
                                                                : weights_.final_norm;
    rmsnorm(scratch.x, final_norm, scratch.x_norm, config_.norm_eps, config_.rms_norm_style);
    if (kind_ == ModelWeightKind::Int8) {
        linear(scratch.x_norm, qweights_.lm_head, scratch.logits);
    } else if (kind_ == ModelWeightKind::Int4) {
        linear(scratch.x_norm, q4weights_.lm_head, scratch.logits);
    } else {
        linear(scratch.x_norm, weights_.lm_head, scratch.logits);
    }
    softcap_inplace(scratch.logits, config_.final_logit_softcap);
    cache.commit(pos);
    return scratch.logits.clone();
}

Tensor LlamaModel::forward_tokens(const std::vector<index_t>& tokens, index_t start_pos) {
    return forward_tokens(cache_, tokens, start_pos);
}

Tensor LlamaModel::forward_tokens(KVCache& cache, const std::vector<index_t>& tokens,
                                  index_t start_pos) {
    if (tokens.empty()) {
        throw ValueError("forward_tokens requires non-empty tokens");
    }
    const index_t T = static_cast<index_t>(tokens.size());
    ensure_cache_ready(cache, start_pos);
    if (start_pos + T > config_.context_len) {
        throw ValueError("forward_tokens exceeds context_len");
    }
    for (index_t tok : tokens) {
        if (tok < 0 || tok >= config_.vocab_size) {
            throw IndexError("token id out of range");
        }
    }

    // T==1: reuse decode path (same math, smaller code path).
    if (T == 1) {
        return forward_token(cache, tokens[0], start_pos);
    }

    batch_scratch_.ensure(config_, T);
    Tensor x = batch_scratch_.x.slice(0, 0, T);
    Tensor ffn = batch_scratch_.ffn_out.slice(0, 0, T);

    // Embeddings
    if (kind_ == ModelWeightKind::Int8 && qweights_.emb_quantized) {
        for (index_t t = 0; t < T; ++t) {
            Tensor row = x.slice(0, t, t + 1).view({config_.dim});
            embedding_lookup_i8(qweights_.tok_embeddings_q, tokens[static_cast<std::size_t>(t)], row);
        }
    } else {
        const Tensor& emb = (kind_ == ModelWeightKind::Int8) ? qweights_.tok_embeddings
                          : (kind_ == ModelWeightKind::Int4) ? q4weights_.tok_embeddings
                                                             : weights_.tok_embeddings;
        Tensor embedded = embedding_lookup(emb, tokens);
        x.copy_from(embedded);
    }
    if (config_.embed_scale != 1.0f && config_.embed_scale > 0.0f) {
        mul_scalar(x, config_.embed_scale, x);
    }

    for (index_t layer = 0; layer < config_.n_layers; ++layer) {
        if (kind_ == ModelWeightKind::Int8) {
            transformer_block_prefill(x, qweights_.layers[static_cast<std::size_t>(layer)], config_,
                                      layer, start_pos, cache, batch_scratch_, ffn);
        } else if (kind_ == ModelWeightKind::Int4) {
            transformer_block_prefill(x, q4weights_.layers[static_cast<std::size_t>(layer)], config_,
                                      layer, start_pos, cache, batch_scratch_, ffn);
        } else {
            transformer_block_prefill(x, weights_.layers[static_cast<std::size_t>(layer)], config_,
                                      layer, start_pos, cache, batch_scratch_, ffn);
        }
        x.copy_from(ffn);
    }

    // Final norm + lm_head only on last token (generate needs next-token logits).
    Tensor last_x = x.slice(0, T - 1, T).view({config_.dim});
    const Tensor& final_norm = (kind_ == ModelWeightKind::Int8) ? qweights_.final_norm
                             : (kind_ == ModelWeightKind::Int4) ? q4weights_.final_norm
                                                                : weights_.final_norm;
    rmsnorm(last_x, final_norm, scratch_.x_norm, config_.norm_eps, config_.rms_norm_style);
    if (kind_ == ModelWeightKind::Int8) {
        linear(scratch_.x_norm, qweights_.lm_head, scratch_.logits);
    } else if (kind_ == ModelWeightKind::Int4) {
        linear(scratch_.x_norm, q4weights_.lm_head, scratch_.logits);
    } else {
        linear(scratch_.x_norm, weights_.lm_head, scratch_.logits);
    }
    softcap_inplace(scratch_.logits, config_.final_logit_softcap);
    cache.commit_range(start_pos, T);
    return scratch_.logits.clone();
}

Tensor LlamaModel::forward_decode_batch(std::vector<KVCache*>& caches,
                                        const std::vector<index_t>& seq_ids,
                                        const std::vector<index_t>& tokens) {
    if (seq_ids.size() != tokens.size()) {
        throw ValueError("forward_decode_batch seq_ids/tokens size mismatch");
    }
    const index_t B = static_cast<index_t>(tokens.size());
    if (B == 0) {
        throw ValueError("forward_decode_batch requires non-empty batch");
    }
    if (static_cast<index_t>(caches.size()) == 0) {
        throw ValueError("forward_decode_batch requires caches");
    }

    // Validate and collect positions. Reject duplicate seq_ids up front: the
    // snapshotted position of a repeated sequence would go stale after the first
    // decode commits, throwing mid-batch with the session partially advanced.
    std::vector<index_t> positions(static_cast<std::size_t>(B));
    std::vector<bool> seen(caches.size(), false);
    for (index_t i = 0; i < B; ++i) {
        const index_t sid = seq_ids[static_cast<std::size_t>(i)];
        if (sid < 0 || sid >= static_cast<index_t>(caches.size()) || caches[static_cast<std::size_t>(sid)] == nullptr) {
            throw IndexError("forward_decode_batch invalid seq_id");
        }
        if (seen[static_cast<std::size_t>(sid)]) {
            throw ValueError("forward_decode_batch duplicate seq_id");
        }
        seen[static_cast<std::size_t>(sid)] = true;
        KVCache& c = *caches[static_cast<std::size_t>(sid)];
        positions[static_cast<std::size_t>(i)] = c.seq_len();
        ensure_cache_ready(c, c.seq_len());
        const index_t tok = tokens[static_cast<std::size_t>(i)];
        if (tok < 0 || tok >= config_.vocab_size) {
            throw IndexError("token id out of range");
        }
    }

    // Independent decode steps (correct multi-seq). Each sequence has its own KV cache;
    // when B > 1 and NANOLLM_NUM_THREADS > 1, process sequences in parallel with
    // per-worker ForwardScratch. Matmul stays serial inside workers (MatmulSerialScope)
    // so sequence-level parallelism is the outer concurrency, not nested matmul MT.
    batch_scratch_.ensure_logits(config_, B);
    Tensor all_logits = batch_scratch_.logits.slice(0, 0, B);

    const unsigned nthreads = num_compute_threads();
    const unsigned nworkers =
        (B <= 1 || nthreads <= 1)
            ? 1u
            : std::min(nthreads, static_cast<unsigned>(B));

    if (nworkers == 1) {
        for (index_t i = 0; i < B; ++i) {
            const index_t sid = seq_ids[static_cast<std::size_t>(i)];
            KVCache& c = *caches[static_cast<std::size_t>(sid)];
            Tensor logits = forward_token(c, tokens[static_cast<std::size_t>(i)],
                                          positions[static_cast<std::size_t>(i)]);
            Tensor row = all_logits.slice(0, i, i + 1).view({config_.vocab_size});
            row.copy_from(logits);
        }
        return all_logits.clone();
    }

    std::vector<ForwardScratch> scratches;
    scratches.reserve(nworkers);
    for (unsigned t = 0; t < nworkers; ++t) {
        scratches.push_back(ForwardScratch::make(config_));
    }

    std::atomic<index_t> next{0};
    std::vector<std::exception_ptr> errors(nworkers, nullptr);

    auto worker_fn = [&](unsigned tid) {
        try {
            MatmulSerialScope serial_matmul;
            ForwardScratch& scratch = scratches[tid];
            for (;;) {
                const index_t i = next.fetch_add(1, std::memory_order_relaxed);
                if (i >= B) {
                    break;
                }
                const index_t sid = seq_ids[static_cast<std::size_t>(i)];
                KVCache& c = *caches[static_cast<std::size_t>(sid)];
                Tensor logits = forward_token(c, tokens[static_cast<std::size_t>(i)],
                                              positions[static_cast<std::size_t>(i)], scratch);
                // Disjoint rows of all_logits — safe concurrent writes.
                Tensor row = all_logits.slice(0, i, i + 1).view({config_.vocab_size});
                row.copy_from(logits);
            }
        } catch (...) {
            errors[tid] = std::current_exception();
        }
    };

    std::vector<std::thread> threads;
    threads.reserve(nworkers - 1);
    for (unsigned t = 1; t < nworkers; ++t) {
        threads.emplace_back(worker_fn, t);
    }
    worker_fn(0);
    for (auto& th : threads) {
        th.join();
    }
    for (const auto& err : errors) {
        if (err) {
            std::rethrow_exception(err);
        }
    }
    return all_logits.clone();
}

MultiSeqSession::MultiSeqSession(LlamaModel& model, index_t n_seqs) : model_(&model) {
    if (n_seqs <= 0) {
        throw ValueError("MultiSeqSession n_seqs must be positive");
    }
    caches_.reserve(static_cast<std::size_t>(n_seqs));
    for (index_t i = 0; i < n_seqs; ++i) {
        caches_.emplace_back(model.config(), model.config().context_len);
    }
}

void MultiSeqSession::validate_seq(index_t seq_id) const {
    if (seq_id < 0 || seq_id >= static_cast<index_t>(caches_.size())) {
        throw IndexError("MultiSeqSession seq_id out of range");
    }
}

KVCache& MultiSeqSession::cache(index_t seq_id) {
    validate_seq(seq_id);
    return caches_[static_cast<std::size_t>(seq_id)];
}

const KVCache& MultiSeqSession::cache(index_t seq_id) const {
    validate_seq(seq_id);
    return caches_[static_cast<std::size_t>(seq_id)];
}

void MultiSeqSession::reset(index_t seq_id) {
    validate_seq(seq_id);
    caches_[static_cast<std::size_t>(seq_id)].reset();
}

void MultiSeqSession::reset_all() {
    for (auto& c : caches_) {
        c.reset();
    }
}

Tensor MultiSeqSession::prefill(index_t seq_id, const std::vector<index_t>& tokens, bool reset) {
    validate_seq(seq_id);
    KVCache& c = caches_[static_cast<std::size_t>(seq_id)];
    if (reset) {
        c.reset();
    }
    return model_->forward_tokens(c, tokens, c.seq_len());
}

Tensor MultiSeqSession::decode_batch(const std::vector<index_t>& seq_ids,
                                     const std::vector<index_t>& tokens) {
    std::vector<KVCache*> ptrs(caches_.size());
    for (std::size_t i = 0; i < caches_.size(); ++i) {
        ptrs[i] = &caches_[i];
    }
    return model_->forward_decode_batch(ptrs, seq_ids, tokens);
}

}  // namespace nanollm
