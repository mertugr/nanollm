#include "nanollm/model.hpp"

#include "nanollm/model_io.hpp"
#include "nanollm/ops.hpp"
#include "nanollm/quant.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <string>
#include <utility>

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
    ensure_cache_ready(pos);
    if (token_id < 0 || token_id >= config_.vocab_size) {
        throw IndexError("token id out of range");
    }

    if (kind_ == ModelWeightKind::Int8 && qweights_.emb_quantized) {
        embedding_lookup_i8(qweights_.tok_embeddings_q, token_id, scratch_.x);
    } else {
        const Tensor& emb = (kind_ == ModelWeightKind::Int8) ? qweights_.tok_embeddings
                          : (kind_ == ModelWeightKind::Int4) ? q4weights_.tok_embeddings
                                                             : weights_.tok_embeddings;
        const Tensor embedded = embedding_lookup(emb, {token_id});
        scratch_.x.copy_from(embedded.view({config_.dim}));
    }
    if (config_.embed_scale != 1.0f && config_.embed_scale > 0.0f) {
        mul_scalar(scratch_.x, config_.embed_scale, scratch_.x);
    }

    for (index_t layer = 0; layer < config_.n_layers; ++layer) {
        if (kind_ == ModelWeightKind::Int8) {
            transformer_block_forward(scratch_.x, qweights_.layers[static_cast<std::size_t>(layer)],
                                      config_, layer, pos, cache_, scratch_, scratch_.ffn_out);
        } else if (kind_ == ModelWeightKind::Int4) {
            transformer_block_forward(scratch_.x, q4weights_.layers[static_cast<std::size_t>(layer)],
                                      config_, layer, pos, cache_, scratch_, scratch_.ffn_out);
        } else {
            transformer_block_forward(scratch_.x, weights_.layers[static_cast<std::size_t>(layer)],
                                      config_, layer, pos, cache_, scratch_, scratch_.ffn_out);
        }
        scratch_.x.copy_from(scratch_.ffn_out);
    }

    const Tensor& final_norm = (kind_ == ModelWeightKind::Int8) ? qweights_.final_norm
                             : (kind_ == ModelWeightKind::Int4) ? q4weights_.final_norm
                                                                : weights_.final_norm;
    rmsnorm(scratch_.x, final_norm, scratch_.x_norm, config_.norm_eps, config_.rms_norm_style);
    if (kind_ == ModelWeightKind::Int8) {
        linear(scratch_.x_norm, qweights_.lm_head, scratch_.logits);
    } else if (kind_ == ModelWeightKind::Int4) {
        linear(scratch_.x_norm, q4weights_.lm_head, scratch_.logits);
    } else {
        linear(scratch_.x_norm, weights_.lm_head, scratch_.logits);
    }
    softcap_inplace(scratch_.logits, config_.final_logit_softcap);
    cache_.commit(pos);
    return scratch_.logits.clone();
}

}  // namespace nanollm
