//! Denormal protection.
//!
//! When audio fades to silence, recursive filters and recurrent networks keep computing
//! with ever smaller numbers. Once those drop below about 1e-38 the CPU switches to
//! "denormal" arithmetic, which is up to a hundred times slower and causes drop-outs in a
//! real-time audio thread. The guard below tells the CPU to treat such numbers as zero
//! while it is alive, and restores the previous mode when dropped.

/// RAII guard enabling flush-to-zero and denormals-are-zero on the current thread.
pub struct NoDenormals {
    #[cfg(target_arch = "x86_64")]
    saved: u32,
}

impl NoDenormals {
    #[inline]
    pub fn new() -> Self {
        #[cfg(target_arch = "x86_64")]
        {
            const FLUSH_TO_ZERO: u32 = 1 << 15;
            const DENORMALS_ARE_ZERO: u32 = 1 << 6;
            let mut saved: u32 = 0;
            // SAFETY: reading and writing MXCSR is always valid on x86_64 (SSE is part of
            // the baseline); only the two rounding-of-tiny-values bits are changed.
            unsafe {
                std::arch::asm!("stmxcsr [{}]", in(reg) &mut saved, options(nostack, preserves_flags));
                let new = saved | FLUSH_TO_ZERO | DENORMALS_ARE_ZERO;
                std::arch::asm!("ldmxcsr [{}]", in(reg) &new, options(nostack, preserves_flags, readonly));
            }
            Self { saved }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            Self {}
        }
    }
}

impl Default for NoDenormals {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for NoDenormals {
    #[inline]
    fn drop(&mut self) {
        #[cfg(target_arch = "x86_64")]
        // SAFETY: restores the value read in `new`.
        unsafe {
            std::arch::asm!("ldmxcsr [{}]", in(reg) &self.saved, options(nostack, preserves_flags, readonly));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[cfg(target_arch = "x86_64")]
    fn tiny_values_flush_to_zero_only_while_guarded() {
        let tiny = std::hint::black_box(1e-30f32);
        let scale = std::hint::black_box(1e-10f32);
        assert!(tiny * scale != 0.0, "expected a denormal result without the guard");
        {
            let _guard = NoDenormals::new();
            assert_eq!(std::hint::black_box(tiny) * std::hint::black_box(scale), 0.0);
        }
        assert!(std::hint::black_box(tiny) * std::hint::black_box(scale) != 0.0, "mode was not restored");
    }
}
