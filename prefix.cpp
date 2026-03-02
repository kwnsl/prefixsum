#include <iostream>
#include <hip/hip_runtime.h>

#define dataType float
#define MIN(x,y) ((x) < (y) ? (x) : (y))
#define MAX(x,y) ((x) > (y) ? (x) : (y))
#define HIPCHECK(err)  __checkHipErrors (err, #err, __FILE__, __LINE__)

inline void __checkHipErrors (hipError_t err, const char *func, const char *file, const int line)
{
  if (hipSuccess != err)
  {
    fprintf (stderr, "HIP error = %04d [%s] \n"
             "at <%s> from file <%s>, line %i.\n",
             err, hipGetErrorString (err), func, file, line);
    exit (-1);
  }
}

template <typename T, int BATCH>
__device__ void fw_rv_prefix_sum_v1_kernel (const T * __restrict__ in, T * __restrict__ out, int n1, int n2)
{
  in  += blockIdx.y * n1 * n2 + blockIdx.x * blockDim.x + threadIdx.x;
  out += blockIdx.y * n1 * n2 + blockIdx.x * blockDim.x + threadIdx.x;
  T v1[BATCH], vmn1{};

  // forward prefix sum //
  for (int i = 0; i < n2; i += BATCH)
  {
    #pragma unroll
    for (int j = 0; j < BATCH; j++)
      v1[j] = in[j * n1];

    v1[0] += vmn1;
    #pragma unroll
    for (int j = 1; j < BATCH; j++)
      v1[j] += v1[j - 1];

    #pragma unroll
    for (int j = 0; j < BATCH; j++)
      out[j * n1] = v1[j];

    vmn1 = v1[BATCH - 1];
    in  += BATCH * n1;
    out += BATCH * n1;
  }

  // reverse prefix sum //
  vmn1 = T();
  out -= BATCH * n1;
  for (int i = 0; i < n2; i += BATCH)
  {
    #pragma unroll
    for (int j = 0; j < BATCH; j++)
      v1[j] = out[j * n1];

    v1[BATCH - 1] += vmn1;
    #pragma unroll
    for (int j = BATCH - 2; j >= 0; j--)
      v1[j] += v1[j + 1];

    #pragma unroll
    for (int j = 0; j < BATCH; j++)
      out[j * n1] = v1[j];

    vmn1 = v1[0];
    out -= BATCH * n1;
  }
}

extern "C"
{
  __global__ void fw_rv_prefix_sum_n3_v1 (dataType *in, dataType *out, int n1, int n2)
  {
    fw_rv_prefix_sum_v1_kernel<dataType, 8> (in, out, n1, n2);
  }

  __global__ void fw_rv_prefix_sum_n2_v1 (dataType *in, dataType *out, int n1, int n2)
  {
    fw_rv_prefix_sum_v1_kernel<dataType, 8> (in, out, n1, n2);
  }
}

// Parallel Cyclic Reduction forward pass
template <typename T, int blkXsize, int blkYsize>
__device__ void pcr_fwd (int lvl, int tx, int ty, T *smem)
{
  T vm0;
  int off = 1 << lvl;
  if (ty >= off)
  {
    int loc = (ty - off) * blkXsize + tx;
    vm0 = smem[loc];
  }
  __syncthreads ();

  if (ty >= off) 
  {
    int loc = ty * blkXsize + tx;
    smem[loc] += vm0;
  }
  __syncthreads ();
}
// Parallel Cyclic Reduction reverse pass
template <typename T, int blkXsize, int blkYsize>
__device__ void pcr_rev (int lvl, int tx, int ty, T *smem)
{
  T vm0;
  int off = 1 << lvl;
  int idx = blkYsize - ty - 1;
  if (idx >= off)
  {
    int loc = (ty + off) * blkXsize + tx;
    vm0 = smem[loc];
  }
  __syncthreads ();

  if (idx >= off) 
  {
    int loc = ty * blkXsize + tx;
    smem[loc] += vm0;
  }
  __syncthreads ();
}

#define COMPUTE 1
template <typename T, int regSize, int blkXsize, int blkYsize>
__device__ void fw_rv_prefix_sum_kernel (const T * __restrict__ in, T * __restrict__ out, int n1, int n2)
{
  int tx = threadIdx.x, ty = threadIdx.y, bx = blkXsize, by = blkYsize;
  int loc = ty * bx + tx;
  T vtmp[regSize];
  __shared__ T smem[1 * blkYsize * blkXsize];
  in  += blockIdx.y * n1 * n2 + blockIdx.x * bx + tx + (n1 * n2 / blockDim.y) * ty;
  out += blockIdx.y * n1 * n2 + blockIdx.x * bx + tx + (n1 * n2 / blockDim.y) * ty;

  // ------------------------- //
  // ----- input reading ----- //
  // ------------------------- //
  #pragma unroll
  for (int i = 0; i < regSize; i++)
    vtmp[i] = in[i * n1];

#if COMPUTE
  // ------------------------------------ //
  // ----- local forward prefix sum ----- //
  // ------------------------------------ //
  #pragma unroll
  for (int i = 1; i < regSize; i++)
    vtmp[i] += vtmp[i - 1];

  smem[loc] = vtmp[regSize - 1];
  __syncthreads ();

  // parallel cyclic reduction for forward pass
  {
    if (blkYsize >=  2)
      pcr_fwd<T, blkXsize, blkYsize> (0, tx, ty, smem);
    if (blkYsize >=  4)
      pcr_fwd<T, blkXsize, blkYsize> (1, tx, ty, smem);
    if (blkYsize >=  8)
      pcr_fwd<T, blkXsize, blkYsize> (2, tx, ty, smem);
    if (blkYsize >= 16)
      pcr_fwd<T, blkXsize, blkYsize> (3, tx, ty, smem);
    if (blkYsize >= 32)
      pcr_fwd<T, blkXsize, blkYsize> (4, tx, ty, smem);
  }

  // update local forward prefix sum
  T vmn0 = smem[loc - bx];
  #pragma unroll
  for (int i = 0; i < regSize; i++)
    vtmp[i] += vmn0;

  // ------------------------------------ //
  // ----- local reverse prefix sum ----- //
  // ------------------------------------ //
  #pragma unroll
  for (int i = regSize - 2; i >= 0; i--)
    vtmp[i] += vtmp[i + 1];

  smem[loc] = vtmp[0];
  __syncthreads ();

  // parallel cyclic reduction for reverse pass
  {
    if (blkYsize >=  2)
      pcr_rev<T, blkXsize, blkYsize> (0, tx, ty, smem);
    if (blkYsize >=  4)
      pcr_rev<T, blkXsize, blkYsize> (1, tx, ty, smem);
    if (blkYsize >=  8)
      pcr_rev<T, blkXsize, blkYsize> (2, tx, ty, smem);
    if (blkYsize >= 16)
      pcr_rev<T, blkXsize, blkYsize> (3, tx, ty, smem);
    if (blkYsize >= 32)
      pcr_rev<T, blkXsize, blkYsize> (4, tx, ty, smem);
  }

  // update local reverse prefix sum
  vmn0 = smem[loc + bx];
  #pragma unroll
  for (int i = regSize - 1; i >= 0; i--)
    vtmp[i] += vmn0;
#endif // #if COMPUTE

  // -------------------------- //
  // ----- output writing ----- //
  // -------------------------- //
  #pragma unroll
  for (int i = 0; i < regSize; i++)
    out[i * n1] = vtmp[i];
}

#define GEN_fw_rv_n3(BOUND, ARRSIZE, BX, BY)                              \
extern "C" __global__ __launch_bounds__(BOUND)                            \
void fw_rv_prefix_sum_n3_v2 (dataType *in, dataType *out, int n1, int n2) \
{                                                                         \
  fw_rv_prefix_sum_kernel<dataType, ARRSIZE, BX, BY> (in, out, n1, n2);   \
}

#define GEN_fw_rv_n2(BOUND, ARRSIZE, BX, BY)                              \
extern "C" __global__ __launch_bounds__(BOUND)                            \
void fw_rv_prefix_sum_n2_v2 (dataType *in, dataType *out, int n1, int n2) \
{                                                                         \
  fw_rv_prefix_sum_kernel<dataType, ARRSIZE, BX, BY> (in, out, n1, n2);   \
}

GEN_fw_rv_n2 (1024, 32, 64, 16) 
GEN_fw_rv_n3 (1024, 32, 64, 16) 

int main (int argc, char *argv[])
{
  float elapsed;
  size_t n1 = 512, n2 = 512, n3 = 512;
  int niter = 20;
  size_t dataMB = 2L * sizeof (dataType) * n2 * n3 * n1 >> 20;

  dataType *input   = (dataType *) calloc (n1 * n2 * n3, sizeof (dataType));
  dataType *output1 = (dataType *) calloc (n1 * n2 * n3, sizeof (dataType));
  dataType *output2 = (dataType *) calloc (n1 * n2 * n3, sizeof (dataType));

  dataType *d_input, *d_output;
  HIPCHECK (hipMalloc (&d_input,  sizeof (dataType) * n1 * n2 * n3));
  HIPCHECK (hipMalloc (&d_output, sizeof (dataType) * n1 * n2 * n3));

  hipEvent_t start, stop;
  HIPCHECK (hipSetDevice (0));
  HIPCHECK (hipEventCreate (&start));
  HIPCHECK (hipEventCreate (&stop));

  // prepare input //
  for (size_t i = 0; i < n1 * n2 * n3; i++)
    input[i] = (dataType) (MAX (MIN (3, rand () - 3), -3));
  HIPCHECK (hipMemcpyHtoD (d_input, input, sizeof (dataType) * n1 * n2 * n3));

  if (1)
  {
    // ------------------------ //
    // ----- GPU mem copy ----- //
    // ------------------------ //
    HIPCHECK (hipEventRecord (start, 0));
    for (int i = 0; i < niter; i++)
      HIPCHECK (hipMemcpyDtoDAsync (d_output, d_input, sizeof (dataType) * n1 * n2 * n3, (hipStream_t) 0));
    HIPCHECK (hipEventRecord (stop, 0));
    HIPCHECK (hipEventSynchronize (stop));
    HIPCHECK (hipEventElapsedTime (&elapsed, start, stop));
    elapsed /= niter;
    printf ("\nGPU memory copy elapsed time %.2f ms\n", elapsed);
    printf ("GPU memory copy performance  %.2f GB/s\n", dataMB / elapsed);
  }


  if (1)
  {
    // ----------------------------------------- //
    // ----- fw_rv_prefix_sum_n3_v1 kernel ----- //
    // ----------------------------------------- //
    dim3 block (64, 1, 1), grid (n1 * n2 / block.x, 1, 1);
    HIPCHECK (hipEventRecord (start, 0));
    for (int i = 0; i < niter; i++)
    {
      hipLaunchKernelGGL (fw_rv_prefix_sum_n3_v1, grid, block,
                          0, (hipStream_t) 0, d_input, d_output, n1 * n2, n3);
    }
    HIPCHECK (hipEventRecord (stop, 0));
    HIPCHECK (hipEventSynchronize (stop));
    HIPCHECK (hipEventElapsedTime (&elapsed, start, stop));
    elapsed /= niter;

    printf ("\nGPU fw_rv_prefix_sum_n3_v1 kernel elapsed time %.2f ms\n", elapsed);
    printf ("GPU fw_rv_prefix_sum_n3_v1 kernel performance  %.2f GB/s\n", dataMB / elapsed);
    HIPCHECK (hipMemcpyDtoH (output1, d_output, sizeof (dataType) * n1 * n2 * n3));

    // ----------------------------------------- //
    // ----- fw_rv_prefix_sum_n3_v2 kernel ----- //
    // ----------------------------------------- //

    block = dim3 (64, 16, 1); grid = dim3 (n1 * n2 / block.x, 1, 1); // for n3 512
    HIPCHECK (hipEventRecord (start, 0));
    for (int i = 0; i < niter; i++)
    {
      hipLaunchKernelGGL (fw_rv_prefix_sum_n3_v2, grid, block,
                          0, (hipStream_t) 0, d_input, d_output, n1 * n2, n3);
    }
    HIPCHECK (hipEventRecord (stop, 0));
    HIPCHECK (hipEventSynchronize (stop));
    HIPCHECK (hipEventElapsedTime (&elapsed, start, stop));
    elapsed /= niter;

    printf ("\nGPU fw_rv_prefix_sum_n3_v2 kernel elapsed time %.2f ms\n", elapsed);
    printf ("GPU fw_rv_prefix_sum_n3_v2 kernel performance  %.2f GB/s\n", dataMB / elapsed);
    HIPCHECK (hipMemcpyDtoH (output2, d_output, sizeof (dataType) * n1 * n2 * n3));

    // ----- check result ----- //
    dataType sum1{}, sum2{}, diff{};
    for (size_t i = 0; i < n1 * n2 * n3; i++)
    {
      diff += abs (output1[i] - output2[i]);
      sum1 += abs (output1[i]);
      sum2 += abs (output2[i]);
    }
    std::cout << "N3 diff = " << diff << " sum1 = " << sum1 << " sum2 = " << sum2 << std::endl;
  }


  if (1)
  {
    // ----------------------------------------- //
    // ----- fw_rv_prefix_sum_n2_v1 kernel ----- //
    // ----------------------------------------- //
    dim3 block (64, 1, 1), grid (n1 / block.x, n3, 1);
    HIPCHECK (hipEventRecord (start, 0));
    for (int i = 0; i < niter; i++)
    {
      hipLaunchKernelGGL (fw_rv_prefix_sum_n2_v1, grid, block,
                          0, (hipStream_t) 0, d_input, d_output, n1, n2);
    }
    HIPCHECK (hipEventRecord (stop, 0));
    HIPCHECK (hipEventSynchronize (stop));
    HIPCHECK (hipEventElapsedTime (&elapsed, start, stop));
    elapsed /= niter;

    printf ("\nGPU fw_rv_prefix_sum_n2_v1 kernel elapsed time %.2f ms\n", elapsed);
    printf ("GPU fw_rv_prefix_sum_n2_v1 kernel performance  %.2f GB/s\n", dataMB / elapsed);
    HIPCHECK (hipMemcpyDtoH (output1, d_output, sizeof (dataType) * n1 * n2 * n3));

    // ----------------------------------------- //
    // ----- fw_rv_prefix_sum_n2_v2 kernel ----- //
    // ----------------------------------------- //

    block = dim3 (64, 16, 1); grid = dim3 (n1 / block.x, n3, 1); // for n2 512
    HIPCHECK (hipEventRecord (start, 0));
    for (int i = 0; i < niter; i++)
    {
      hipLaunchKernelGGL (fw_rv_prefix_sum_n2_v2, grid, block,
                          0, (hipStream_t) 0, d_input, d_output, n1, n2);
    }
    HIPCHECK (hipEventRecord (stop, 0));
    HIPCHECK (hipEventSynchronize (stop));
    HIPCHECK (hipEventElapsedTime (&elapsed, start, stop));
    elapsed /= niter;

    printf ("\nGPU fw_rv_prefix_sum_n2_v2 kernel elapsed time %.2f ms\n", elapsed);
    printf ("GPU fw_rv_prefix_sum_n2_v2 kernel performance  %.2f GB/s\n", dataMB / elapsed);
    HIPCHECK (hipMemcpyDtoH (output2, d_output, sizeof (dataType) * n1 * n2 * n3));

    // ----- check result ----- //
    dataType sum1{}, sum2{}, diff{};
    for (size_t i = 0; i < n1 * n2 * n3; i++)
    {
      diff += abs (output1[i] - output2[i]);
      sum1 += abs (output1[i]);
      sum2 += abs (output2[i]);
    }
    std::cout << "N2 diff = " << diff << " sum1 = " << sum1 << " sum2 = " << sum2 << std::endl;
  }

  // Release resources //
  HIPCHECK (hipFree (d_input)); HIPCHECK (hipFree (d_output));
  free (input); free (output1); free (output2);

  return 0;
}


