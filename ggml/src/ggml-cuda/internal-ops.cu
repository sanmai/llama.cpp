#include "internal-ops.cuh"
#include "fattn.cuh"
#include "lightning-indexer.cuh"

#define CUDA_SAXPY_BLOCK_SIZE 256

// dst = a*x + y
static __global__ void saxpy_f32(const float * x, const float * y, float * dst, const float a, const int64_t n) {
    const int64_t i = (int64_t) blockDim.x*blockIdx.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    dst[i] = a*x[i] + y[i];
}

static bool ggml_cuda_internal_saxpy_supported(int device, const ggml_tensor * op) {
    GGML_UNUSED(device);

    const ggml_tensor * x = op->src[0];
    const ggml_tensor * y = op->src[1];

    return x != nullptr && y != nullptr &&
        x->type == GGML_TYPE_F32 && y->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
        ggml_are_same_shape(x, op) && ggml_are_same_shape(y, op) &&
        ggml_is_contiguous(x) && ggml_is_contiguous(y) && ggml_is_contiguous(op);
}

static void ggml_cuda_internal_saxpy(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * x = dst->src[0];
    const ggml_tensor * y = dst->src[1];

    float a;
    memcpy(&a, &dst->op_params[GGML_INTERNAL_OP_PARAMS], sizeof(a));

    const int64_t n          = ggml_nelements(dst);
    const int64_t num_blocks = (n + CUDA_SAXPY_BLOCK_SIZE - 1) / CUDA_SAXPY_BLOCK_SIZE;

    saxpy_f32<<<num_blocks, CUDA_SAXPY_BLOCK_SIZE, 0, ctx.stream()>>>(
        (const float *) x->data, (const float *) y->data, (float *) dst->data, a, n);
}

static bool ggml_cuda_internal_lightning_indexer_top_k_supported(int device, const ggml_tensor * op) {
    return op->type == GGML_TYPE_I32 && ggml_cuda_lightning_indexer_supported(device, op);
}

static bool ggml_cuda_internal_flash_attn_ext_kv_idxs_supported(int device, const ggml_tensor * op) {
    const ggml_tensor fa = ggml_flash_attn_ext_kv_idxs_node(op);
    return fa.src[0]->type == GGML_TYPE_F32 && ggml_cuda_flash_attn_ext_supported(device, &fa);
}

static void ggml_cuda_internal_flash_attn_ext_kv_idxs(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_tensor fa = ggml_flash_attn_ext_kv_idxs_node(dst);
    ggml_cuda_flash_attn_ext(ctx, &fa);
}

// the f16 copies of K and V follow the result
static size_t ggml_cuda_internal_flash_attn_ext_kv_idxs_alloc_size(int device, const ggml_tensor * op) {
    const ggml_tensor fa = ggml_flash_attn_ext_kv_idxs_node(op);
    return ggml_cuda_flash_attn_ext_get_alloc_size(device, &fa);
}

struct ggml_cuda_internal_op {
    const char * id;
    bool   (*supported)(int device, const ggml_tensor * op);
    void   (*forward)(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
    size_t (*alloc_size)(int device, const ggml_tensor * op); // nullptr: ggml_nbytes
};

static const ggml_cuda_internal_op ggml_cuda_internal_ops[] = {
    { "ggml_internal_saxpy",                   ggml_cuda_internal_saxpy_supported,                   ggml_cuda_internal_saxpy,                  nullptr },
    { "ggml_internal_lightning_indexer_top_k", ggml_cuda_internal_lightning_indexer_top_k_supported, ggml_cuda_lightning_indexer_top_k,         nullptr },
    { GGML_INTERNAL_FLASH_ATTN_EXT_KV_IDXS,    ggml_cuda_internal_flash_attn_ext_kv_idxs_supported,  ggml_cuda_internal_flash_attn_ext_kv_idxs, ggml_cuda_internal_flash_attn_ext_kv_idxs_alloc_size },
};

static const ggml_cuda_internal_op * ggml_cuda_internal_op_find(const ggml_tensor * op) {
    const char * id = ggml_internal_op_id(op);
    if (id == nullptr) {
        return nullptr;
    }
    for (const ggml_cuda_internal_op & iop : ggml_cuda_internal_ops) {
        if (strcmp(iop.id, id) == 0) {
            return &iop;
        }
    }
    return nullptr;
}

bool ggml_cuda_internal_op_supported(int device, const ggml_tensor * op) {
    const ggml_cuda_internal_op * iop = ggml_cuda_internal_op_find(op);
    return iop != nullptr && iop->supported(device, op);
}

size_t ggml_cuda_internal_op_get_alloc_size(int device, const ggml_tensor * op) {
    const ggml_cuda_internal_op * iop = ggml_cuda_internal_op_find(op);
    return iop != nullptr && iop->alloc_size != nullptr ? iop->alloc_size(device, op) : ggml_nbytes(op);
}

bool ggml_cuda_op_internal(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_cuda_internal_op * iop = ggml_cuda_internal_op_find(dst);
    if (iop == nullptr) {
        return false;
    }
    iop->forward(ctx, dst);
    return true;
}
