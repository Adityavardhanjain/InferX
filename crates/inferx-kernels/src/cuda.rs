//! Optional CUDA GPU backend (`--features cuda`) and RAII device buffer wrapper.
//!
//! Compiles cleanly on CPU-only development laptops without `nvcc`; enabling `--features cuda`
//! links `libinferx_cuda_kernels.a` + `libcudart` for execution on NVIDIA GPUs (T4/L4/A10G+).

/// Returns `true` if `inferx-kernels` was compiled with `--features cuda`.
#[inline]
pub const fn cuda_feature_enabled() -> bool {
    cfg!(feature = "cuda")
}

#[cfg(feature = "cuda")]
mod enabled {
    use std::ffi::c_void;
    use std::ptr;

    use inferx_core::{InferxError, Result};

    #[repr(C)]
    #[derive(Debug, Clone, Copy)]
    pub struct CudaDeviceInfo {
        pub device_count: i32,
        pub sm_major: i32,
        pub sm_minor: i32,
        pub multi_processor_count: i32,
        pub total_global_mem_bytes: u64,
    }

    extern "C" {
        fn inferx_cuda_get_device_info(out: *mut CudaDeviceInfo) -> i32;
        fn inferx_cuda_malloc(dev_ptr: *mut *mut c_void, bytes: usize) -> i32;
        fn inferx_cuda_free(dev_ptr: *mut c_void) -> i32;
        fn inferx_cuda_memcpy_h2d(dst: *mut c_void, src: *const c_void, bytes: usize) -> i32;
        fn inferx_cuda_memcpy_d2h(dst: *mut c_void, src: *const c_void, bytes: usize) -> i32;
        fn inferx_cuda_synchronize() -> i32;
    }

    /// Query active NVIDIA GPU hardware properties.
    pub fn query_device_info() -> Result<CudaDeviceInfo> {
        let mut info = CudaDeviceInfo {
            device_count: 0,
            sm_major: 0,
            sm_minor: 0,
            multi_processor_count: 0,
            total_global_mem_bytes: 0,
        };
        // SAFETY: `info` is a valid mutable `CudaDeviceInfo` struct on the stack.
        let rc = unsafe { inferx_cuda_get_device_info(&mut info) };
        if rc != 0 {
            return Err(InferxError::InvalidParameter {
                op: "cuda::query_device_info",
                reason: "cudaGetDeviceProperties failed",
            });
        }
        Ok(info)
    }

    /// RAII device VRAM allocation guaranteeing deterministic `cudaFree` on drop.
    #[derive(Debug)]
    pub struct CudaBuffer {
        ptr: *mut c_void,
        len_bytes: usize,
    }

    // SAFETY: Device pointer ownership is unique and synchronized via explicit `synchronize()`.
    unsafe impl Send for CudaBuffer {}

    impl CudaBuffer {
        pub fn alloc(len_bytes: usize) -> Result<Self> {
            let mut ptr = ptr::null_mut();
            // SAFETY: `ptr` is a valid out-parameter for `cudaMalloc`.
            let rc = unsafe { inferx_cuda_malloc(&mut ptr, len_bytes) };
            if rc != 0 {
                return Err(InferxError::AllocationFailed {
                    size_bytes: len_bytes,
                    align: 256,
                });
            }
            Ok(Self { ptr, len_bytes })
        }

        pub fn copy_from_host(&mut self, src: &[u8]) -> Result<()> {
            if src.len() > self.len_bytes {
                return Err(InferxError::BufferTooSmall {
                    expected_bytes: src.len(),
                    actual_bytes: self.len_bytes,
                });
            }
            // SAFETY: `self.ptr` owns `self.len_bytes >= src.len()` device bytes.
            let rc = unsafe { inferx_cuda_memcpy_h2d(self.ptr, src.as_ptr().cast(), src.len()) };
            if rc != 0 {
                return Err(InferxError::InvalidParameter {
                    op: "CudaBuffer::copy_from_host",
                    reason: "cudaMemcpy H2D failed",
                });
            }
            Ok(())
        }

        pub fn copy_to_host(&self, dst: &mut [u8]) -> Result<()> {
            if dst.len() > self.len_bytes {
                return Err(InferxError::BufferTooSmall {
                    expected_bytes: dst.len(),
                    actual_bytes: self.len_bytes,
                });
            }
            // SAFETY: `self.ptr` owns `self.len_bytes >= dst.len()` device bytes.
            let rc =
                unsafe { inferx_cuda_memcpy_d2h(dst.as_mut_ptr().cast(), self.ptr, dst.len()) };
            if rc != 0 {
                return Err(InferxError::InvalidParameter {
                    op: "CudaBuffer::copy_to_host",
                    reason: "cudaMemcpy D2H failed",
                });
            }
            Ok(())
        }

        pub fn synchronize() -> Result<()> {
            // SAFETY: Calls `cudaDeviceSynchronize()`.
            let rc = unsafe { inferx_cuda_synchronize() };
            if rc != 0 {
                return Err(InferxError::InvalidParameter {
                    op: "CudaBuffer::synchronize",
                    reason: "cudaDeviceSynchronize failed",
                });
            }
            Ok(())
        }

        #[inline]
        pub const fn as_ptr(&self) -> *const c_void {
            self.ptr
        }

        #[inline]
        pub fn as_mut_ptr(&mut self) -> *mut c_void {
            self.ptr
        }

        #[inline]
        pub const fn len_bytes(&self) -> usize {
            self.len_bytes
        }
    }

    impl Drop for CudaBuffer {
        fn drop(&mut self) {
            if !self.ptr.is_null() {
                // SAFETY: `self.ptr` was allocated by `inferx_cuda_malloc`.
                let _ = unsafe { inferx_cuda_free(self.ptr) };
            }
        }
    }
}

#[cfg(feature = "cuda")]
pub use enabled::{query_device_info, CudaBuffer, CudaDeviceInfo};
