#include "tensor.h"
#include <string.h>

ZTensor z_tensor_from_gguf(const ZGguf *g, const ZGgufTensor *t) {
    ZTensor out;
    memset(&out, 0, sizeof(out));
    if (!g || !t) return out;
    out.data = gguf_tensor_data(g, t);
    out.type = t->type;
    out.n_dims = t->n_dims;
    for (uint32_t i = 0; i < 4; ++i) out.ne[i] = i < t->n_dims ? t->dims[i] : 1;
    /* GGUF tensors are contiguous in ggml layout: ne[0] is contiguous elements, rows are ne[0]. */
    size_t bsz = gguf_type_block_bytes(t->type);
    int blck = gguf_type_block_elements(t->type);
    if (blck <= 0) return out;
    out.nb[0] = bsz / (uint64_t)blck; /* not used for quant; keep for completeness */
    out.nb[1] = (out.ne[0] / (uint64_t)blck) * bsz;
    out.nb[2] = out.nb[1] * out.ne[1];
    out.nb[3] = out.nb[2] * out.ne[2];
    (void)out.nb[0];
    return out;
}

int64_t z_tensor_rows(const ZTensor *t) {
    return (int64_t)(t->ne[1] * t->ne[2] * t->ne[3]);
}
int64_t z_tensor_cols(const ZTensor *t) { return (int64_t)t->ne[0]; }
const void *z_tensor_row(const ZTensor *t, int64_t row) {
    return (const uint8_t *)t->data + (size_t)row * (size_t)t->nb[1];
}
