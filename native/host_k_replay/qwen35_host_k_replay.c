// SPDX-License-Identifier: Apache-2.0
// Exact native implementation of Qwen3.5's production host K-cache recipe.
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ != __ORDER_LITTLE_ENDIAN__
#error "qwen35_host_k_replay requires a little-endian host"
#endif

#if defined(__GNUC__)
#define QWEN_EXPORT __attribute__((visibility("default")))
#else
#define QWEN_EXPORT
#endif

enum {
    QWEN_K_OK = 0,
    QWEN_K_NULL = 1,
    QWEN_K_GEOMETRY = 2,
    QWEN_K_LENGTH = 3,
    QWEN_K_NONFINITE = 4,
    QWEN_K_HALF_OVERFLOW = 5,
    QWEN_K_ALLOC = 6,
};

static int round_nonnegative_to_even(double value, uint32_t *rounded) {
    double base_double = floor(value);
    if (base_double < 0.0 || base_double > 4294967295.0) {
        return QWEN_K_HALF_OVERFLOW;
    }
    uint32_t base = (uint32_t)base_double;
    double fraction = value - base_double;
    if (fraction > 0.5 || (fraction == 0.5 && (base & 1u))) {
        ++base;
    }
    *rounded = base;
    return QWEN_K_OK;
}

// Convert directly from binary64 to IEEE-754 binary16.  Going through float
// would introduce double-rounding at half-ULP boundaries and would not match
// Python struct.pack("<e", value).
static int pack_half(double value, uint16_t *result) {
    uint16_t sign = signbit(value) ? 0x8000u : 0u;
    double magnitude = fabs(value);
    if (!isfinite(magnitude)) {
        return QWEN_K_NONFINITE;
    }
    if (magnitude == 0.0) {
        *result = sign;
        return QWEN_K_OK;
    }

    int exponent_from_frexp = 0;
    (void)frexp(magnitude, &exponent_from_frexp);
    int exponent = exponent_from_frexp - 1;
    uint32_t rounded = 0;
    int status = QWEN_K_OK;

    if (exponent >= -14) {
        if (exponent > 15) {
            return QWEN_K_HALF_OVERFLOW;
        }
        status = round_nonnegative_to_even(
            ldexp(magnitude, 10 - exponent), &rounded);
        if (status != QWEN_K_OK) {
            return status;
        }
        if (rounded == 2048u) {
            rounded = 1024u;
            ++exponent;
            if (exponent > 15) {
                return QWEN_K_HALF_OVERFLOW;
            }
        }
        *result = (uint16_t)(sign
            | ((uint16_t)(exponent + 15) << 10)
            | (uint16_t)(rounded - 1024u));
        return QWEN_K_OK;
    }

    status = round_nonnegative_to_even(ldexp(magnitude, 24), &rounded);
    if (status != QWEN_K_OK) {
        return status;
    }
    if (rounded >= 1024u) {
        // Rounding promoted the largest subnormal to the smallest normal.
        *result = (uint16_t)(sign | 0x0400u);
    } else {
        *result = (uint16_t)(sign | (uint16_t)rounded);
    }
    return QWEN_K_OK;
}

static void store_u16le(uint8_t *destination, uint16_t value) {
    destination[0] = (uint8_t)(value & 0xffu);
    destination[1] = (uint8_t)(value >> 8);
}

QWEN_EXPORT int qwen35_host_k_replay_abi_version(void) {
    return 1;
}

QWEN_EXPORT const char *qwen35_host_k_replay_error_string(int status) {
    switch (status) {
        case QWEN_K_OK: return "ok";
        case QWEN_K_NULL: return "null pointer";
        case QWEN_K_GEOMETRY: return "invalid geometry";
        case QWEN_K_LENGTH: return "buffer length mismatch";
        case QWEN_K_NONFINITE: return "non-finite value";
        case QWEN_K_HALF_OVERFLOW: return "fp16 overflow";
        case QWEN_K_ALLOC: return "temporary allocation failed";
        default: return "unknown status";
    }
}

QWEN_EXPORT int qwen35_pack_f16_from_f64(
        const double *values, size_t count,
        uint8_t *output, size_t output_bytes) {
    if (values == NULL || output == NULL) {
        return QWEN_K_NULL;
    }
    if (count > SIZE_MAX / 2 || output_bytes != count * 2) {
        return QWEN_K_LENGTH;
    }
    for (size_t index = 0; index < count; ++index) {
        uint16_t bits = 0;
        int status = pack_half(values[index], &bits);
        if (status != QWEN_K_OK) {
            return status;
        }
        store_u16le(output + index * 2, bits);
    }
    return QWEN_K_OK;
}

QWEN_EXPORT int qwen35_host_k_replay_f16(
        const uint8_t *k_prerope_f32le, size_t k_prerope_bytes,
        const double *gamma, size_t gamma_count,
        const double *rope_cos, size_t rope_cos_count,
        const double *rope_sin, size_t rope_sin_count,
        uint32_t heads, uint32_t head_dim, uint32_t rotary_dim,
        double epsilon, uint8_t *output_f16le, size_t output_bytes) {
    if (k_prerope_f32le == NULL || gamma == NULL || rope_cos == NULL
            || rope_sin == NULL || output_f16le == NULL) {
        return QWEN_K_NULL;
    }
    if (heads == 0 || head_dim == 0 || rotary_dim == 0
            || (rotary_dim & 1u) || rotary_dim > head_dim
            || !isfinite(epsilon) || epsilon < 0.0) {
        return QWEN_K_GEOMETRY;
    }
    if ((size_t)heads > SIZE_MAX / (size_t)head_dim) {
        return QWEN_K_GEOMETRY;
    }
    size_t count = (size_t)heads * (size_t)head_dim;
    if (count > SIZE_MAX / sizeof(float) || count > SIZE_MAX / 2
            || k_prerope_bytes != count * sizeof(float)
            || gamma_count != head_dim
            || rope_cos_count != rotary_dim
            || rope_sin_count != rotary_dim
            || output_bytes != count * 2) {
        return QWEN_K_LENGTH;
    }

    double *row = (double *)malloc((size_t)head_dim * sizeof(double));
    if (row == NULL) {
        return QWEN_K_ALLOC;
    }
    int status = QWEN_K_OK;
    uint32_t half = rotary_dim / 2;
    for (uint32_t index = 0; index < head_dim; ++index) {
        if (!isfinite(gamma[index])) {
            status = QWEN_K_NONFINITE;
            goto done;
        }
    }
    for (uint32_t index = 0; index < rotary_dim; ++index) {
        if (!isfinite(rope_cos[index]) || !isfinite(rope_sin[index])) {
            status = QWEN_K_NONFINITE;
            goto done;
        }
    }

    for (uint32_t head = 0; head < heads; ++head) {
        double square_sum = 0.0;
        size_t base = (size_t)head * head_dim;
        for (uint32_t index = 0; index < head_dim; ++index) {
            float source = 0.0f;
            memcpy(&source,
                   k_prerope_f32le + (base + index) * sizeof(float),
                   sizeof(source));
            if (!isfinite(source)) {
                status = QWEN_K_NONFINITE;
                goto done;
            }
            row[index] = (double)source;
            double square = row[index] * row[index];
            square_sum = square_sum + square;
        }
        double mean = square_sum / (double)head_dim;
        double inv_rms = 1.0 / sqrt(mean + epsilon);
        if (!isfinite(inv_rms)) {
            status = QWEN_K_NONFINITE;
            goto done;
        }
        for (uint32_t index = 0; index < head_dim; ++index) {
            row[index] = (row[index] * inv_rms) * gamma[index];
        }
        for (uint32_t index = 0; index < half; ++index) {
            double left = row[index];
            double right = row[index + half];
            double left_cos = left * rope_cos[index];
            double right_sin = right * rope_sin[index];
            double right_cos = right * rope_cos[index + half];
            double left_sin = left * rope_sin[index + half];
            row[index] = left_cos - right_sin;
            row[index + half] = right_cos + left_sin;
        }
        for (uint32_t index = 0; index < head_dim; ++index) {
            uint16_t bits = 0;
            status = pack_half(row[index], &bits);
            if (status != QWEN_K_OK) {
                goto done;
            }
            store_u16le(output_f16le + (base + index) * 2, bits);
        }
    }

done:
    free(row);
    return status;
}
