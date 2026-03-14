#include "gf2x.h"
#include "parameters.h"
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda.h>
#include <mma.h>

#include <sys/time.h>
#include <time.h>



/**
 * @brief Caryless multiplication of two words of 64 bits
 *
 * Implemntation of the algorithm mul1 in https://hal.inria.fr/inria-00188261v4/document.
 * With w = 64 and s = 4
 *
 * @param[out] c The result c = a * b
 * @param[in] a The first value a
 * @param[in] b The second value b
 */
__device__ void base_mul(uint64_t *c, uint64_t a, uint64_t b) {
    uint64_t h = 0;
    uint64_t l = 0;
    uint64_t g;
    uint64_t u[16] = {0};
    uint64_t mask_tab[4] = {0};
    uint64_t tmp1, tmp2;

    // Step 1
    u[0] = 0;
    u[1] = b & (((uint64_t)1 << (64 - 4)) - 1);
    u[2] = u[1] << 1;
    u[3] = u[2] ^ u[1];
    u[4] = u[2] << 1;
    u[5] = u[4] ^ u[1];
    u[6] = u[3] << 1;
    u[7] = u[6] ^ u[1];
    u[8] = u[4] << 1;
    u[9] = u[8] ^ u[1];
    u[10] = u[5] << 1;
    u[11] = u[10] ^ u[1];
    u[12] = u[6] << 1;
    u[13] = u[12] ^ u[1];
    u[14] = u[7] << 1;
    u[15] = u[14] ^ u[1];

    g = 0;
    tmp1 = a & 0x0f;

    for (size_t i = 0; i < 16; ++i) {
        tmp2 = tmp1 - i;
        g ^= (u[i] & (uint64_t)(0 - (1 - ((uint64_t)(tmp2 | (0 - tmp2)) >> 63))));
    }

    l = g;
    h = 0;

    // Step 2
    for (size_t i = 4; i < 64; i += 4) {
        g = 0;
        tmp1 = (a >> i) & 0x0f;
        for (size_t j = 0; j < 16; ++j) {
            tmp2 = tmp1 - j;
            g ^= (u[j] & (uint64_t)(0 - (1 - ((uint64_t)(tmp2 | (0 - tmp2)) >> 63))));
        }

        l ^= g << i;
        h ^= g >> (64 - i);
    }

    // Step 3
    mask_tab [0] = 0 - ((b >> 60) & 1);
    mask_tab [1] = 0 - ((b >> 61) & 1);
    mask_tab [2] = 0 - ((b >> 62) & 1);
    mask_tab [3] = 0 - ((b >> 63) & 1);

    l ^= ((a << 60) & mask_tab[0]);
    h ^= ((a >> 4) & mask_tab[0]);

    l ^= ((a << 61) & mask_tab[1]);
    h ^= ((a >> 3) & mask_tab[1]);

    l ^= ((a << 62) & mask_tab[2]);
    h ^= ((a >> 2) & mask_tab[2]);

    l ^= ((a << 63) & mask_tab[3]);
    h ^= ((a >> 1) & mask_tab[3]);

    c[0] = l;
    c[1] = h;
}


__host__ __device__ void base_mul_naive_gpu(uint64_t *c, uint64_t a, uint64_t b)
{
    uint64_t result_lo = 0; // Lower 64 bits
    uint64_t result_hi = 0; // Higher 64 bits
    uint64_t tmp = 0 ;        // To hold the shifted a

    for (int i = 0; i < 64; i++) {
        result_lo ^= a * (b & 1);  // XOR into lower part
        result_hi ^= tmp * (b & 1) ; // XOR overflow into high part

    // Track if highest bit of `a` is set before shifting 
        tmp <<= 1;
        tmp ^= (a >> 63) & 1;
        // Shift `a` left
        a <<= 1;
        // Move to next bit in `b`
        b >>= 1;
    }
    // for (int i = 0; i < 64; i++) {
    //     if (a & 1) result_lo ^= b;
    //     uint64_t a_msb = a >> 63;
    //     a = (a << 1) | a_msb;
    //     b >>= 1;
    // }    

    c[0] = result_lo;
    c[1] = result_hi;
}

//wklee version, 1-bit by 1-bit
__host__ __device__ void base_mul_naive_gpu1(uint64_t *c, uint64_t a, uint64_t b)
{
    uint64_t result_lo = 0; // Lower 64 bits
    uint64_t result_hi = 0; // Higher 64 bits
    uint64_t z1 = 0, z0 = 0, x = 0, y = 0;
// #pragma unroll
    // // 8 inst per loop, total 512
    for (int i = 0; i < 64; i++) {
        z0 = a * (b & 1);
        
        if(i>0)     
            z1 = z0 >> (64-i);    
        z0 = z0 <<i;
        result_lo ^= z0;  // XOR into lo part
        result_hi ^= z1;  // XOR overflow into hi part
        // Move to next 2-bit in `b`
        b >>= 1;        
    }


    c[0] = result_lo;
    c[1] = result_hi;
}

// 2-bit window
__device__ void base_mul_naive_gpu2(uint64_t *c, uint64_t a, uint64_t b)
{
    // Precompute powers of 2: a<<0, a<<1 as 128-bit
    uint64_t pow_lo[2], pow_hi[2];
    
    pow_lo[0] = a; pow_hi[0] = 0;
    pow_lo[1] = a << 1; pow_hi[1] = a >> 63;

    uint64_t lo = 0, hi = 0;

#pragma unroll
    for (int chunk = 0; chunk < 32; chunk++) {
        uint8_t idx = (uint8_t)(b & 3);
        
        // Branchless table lookup using bitmasks (2 XORs)
        uint64_t x_lo = 0, x_hi = 0;
        x_lo ^= pow_lo[0] & -(idx & 1);
        x_lo ^= pow_lo[1] & -((idx >> 1) & 1);
        
        x_hi ^= pow_hi[0] & -(idx & 1);
        x_hi ^= pow_hi[1] & -((idx >> 1) & 1);

        int s = chunk << 1;  // 0,2,4,...,62
        
        lo ^= x_lo << s;
        if (s) lo ^= x_hi >> (64 - s);
        hi ^= x_hi << s;
        if (s) hi ^= x_lo >> (64 - s);
        
        b >>= 2;
    }
    
    c[0] = lo; c[1] = hi;
}


// 4-bit window, shared memory
__device__ void base_mul_naive_gpu4(uint64_t *c, uint64_t a, uint64_t b)
{
    // Precompute powers of 2: a<<0, a<<1, a<<2, a<<3 as 128-bit
    uint64_t pow_lo[VEC_N_SIZE_64*4], pow_hi[VEC_N_SIZE_64*4];
    
    uint32_t tid = threadIdx.x;

    pow_lo[tid + 0] = a; pow_hi[tid + 0] = 0;
    pow_lo[tid + 1] = a << 1; pow_hi[tid + 1] = a >> 63;
    pow_lo[tid + 2] = pow_lo[tid + 1] << 1; pow_hi[tid + 2] = (pow_hi[tid + 1] << 1) | (pow_lo[tid + 1] >> 63);
    pow_lo[tid + 3] = pow_lo[tid + 2] << 1; pow_hi[tid + 3] = (pow_hi[tid + 2] << 1) | (pow_lo[tid + 2] >> 63);

    uint64_t lo = 0, hi = 0;

    
// #pragma unroll
    for (int chunk = 0; chunk < 16; chunk++) {
        uint8_t idx = (uint8_t)(b & 0xFULL);
        
        // Branchless table lookup using bitmasks (4 XORs)
        uint64_t x_lo = 0, x_hi = 0;
        x_lo ^= pow_lo[tid + 0] & -(idx & 1);
        x_lo ^= pow_lo[tid + 1] & -((idx >> 1) & 1);
        x_lo ^= pow_lo[tid + 2] & -((idx >> 2) & 1);
        x_lo ^= pow_lo[tid + 3] & -((idx >> 3) & 1);
        
        x_hi ^= pow_hi[tid + 0] & -(idx & 1);
        x_hi ^= pow_hi[tid + 1] & -((idx >> 1) & 1);
        x_hi ^= pow_hi[tid + 2] & -((idx >> 2) & 1);
        x_hi ^= pow_hi[tid + 3] & -((idx >> 3) & 1);

        int s = chunk << 2;  // 0,4,8,...,60
        
        lo ^= x_lo << s;
        if (s) lo ^= x_hi >> (64 - s);
        hi ^= x_hi << s;
        if (s) hi ^= x_lo >> (64 - s);
        
        b >>= 4;
    }
    
    c[0] = lo; c[1] = hi;
}

__device__  void base_mul_naive_gpu8(uint64_t *c, uint64_t a, uint64_t b)
{
    // Precompute ONLY the powers of 2: a<<0, a<<1, a<<2, ..., a<<7 as 128-bit
    uint64_t pow_lo[8], pow_hi[8];
    
    pow_lo[0] = a; pow_hi[0] = 0;
    pow_lo[1] = a << 1; pow_hi[1] = a >> 63;
    pow_lo[2] = pow_lo[1] << 1; pow_hi[2] = (pow_hi[1] << 1) | (pow_lo[1] >> 63);
    pow_lo[3] = pow_lo[2] << 1; pow_hi[3] = (pow_hi[2] << 1) | (pow_lo[2] >> 63);
    pow_lo[4] = pow_lo[3] << 1; pow_hi[4] = (pow_hi[3] << 1) | (pow_lo[3] >> 63);
    pow_lo[5] = pow_lo[4] << 1; pow_hi[5] = (pow_hi[4] << 1) | (pow_lo[4] >> 63);
    pow_lo[6] = pow_lo[5] << 1; pow_hi[6] = (pow_hi[5] << 1) | (pow_lo[5] >> 63);
    pow_lo[7] = pow_lo[6] << 1; pow_hi[7] = (pow_hi[6] << 1) | (pow_lo[6] >> 63);

    uint64_t lo = 0, hi = 0;

#pragma unroll
    for (int chunk = 0; chunk < 8; chunk++) {
        uint8_t idx = (uint8_t)(b & 0xFF);
        
        // Branchless table lookup using bitmasks (8 XORs)
        uint64_t x_lo = 0, x_hi = 0;
        x_lo ^= pow_lo[0] & -(idx & 1);
        x_lo ^= pow_lo[1] & -((idx >> 1) & 1);
        x_lo ^= pow_lo[2] & -((idx >> 2) & 1);
        x_lo ^= pow_lo[3] & -((idx >> 3) & 1);
        x_lo ^= pow_lo[4] & -((idx >> 4) & 1);
        x_lo ^= pow_lo[5] & -((idx >> 5) & 1);
        x_lo ^= pow_lo[6] & -((idx >> 6) & 1);
        x_lo ^= pow_lo[7] & -((idx >> 7) & 1);
        
        x_hi ^= pow_hi[0] & -(idx & 1);
        x_hi ^= pow_hi[1] & -((idx >> 1) & 1);
        x_hi ^= pow_hi[2] & -((idx >> 2) & 1);
        x_hi ^= pow_hi[3] & -((idx >> 3) & 1);
        x_hi ^= pow_hi[4] & -((idx >> 4) & 1);
        x_hi ^= pow_hi[5] & -((idx >> 5) & 1);
        x_hi ^= pow_hi[6] & -((idx >> 6) & 1);
        x_hi ^= pow_hi[7] & -((idx >> 7) & 1);

        int s = chunk << 3;  // 0,8,16,...,56
        
        lo ^= x_lo << s;
        if (s) lo ^= x_hi >> (64 - s);
        hi ^= x_hi << s;
        if (s) hi ^= x_lo >> (64 - s);
        
        b >>= 8;
    }
    
    c[0] = lo; c[1] = hi;
}
