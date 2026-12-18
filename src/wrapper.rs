use std::num::{NonZeroU64, NonZeroUsize};

use ndarray::{Array2, ArrayView2};
use paralight::threads::{CpuPinningPolicy, RangeStrategy, ThreadCount, ThreadPool, ThreadPoolBuilder};

use crate::{
    algebra::sum_to_one, coefficients::Output, lanearray2::{LaneArray2, convert_to_lanes}, lanevector::{LaneVector, LaneVectorBuilder}, simd::{Lane, simd::Simd}, util::ResourceTracker, vcf::{AlleleFrequencies, GenotypeLikelihoods, Genotypes},
};

pub fn calculate_relatedness_coefficients_gt(
    genotypes: Genotypes,
    allele_frequencies: Option<AlleleFrequencies>,
    threads: Option<NonZeroUsize>,
    iterations: NonZeroU64,
    minimum_allele_frequency: Option<f64>,
    num_samples: Option<usize>,
) -> Vec<Vec<Output>> {
    let tracker = ResourceTracker::new();

    // This is the smallest allele frequency possible given our sample size
    // Anything lower than this is just noise
    let maf = minimum_allele_frequency.unwrap_or(1.0 / (2.0 * genotypes.samples as f64));

    assert!(
        0.0 <= maf && maf <= 1.0,
        "Minimum allele frequency must be within 0 to 1"
    );

    let allele_frequencies = match allele_frequencies {
        Some(af) => af,
        None => {
            let af2 = calculate_allele_frequencies::<2>(genotypes.gt2.view(), maf);
            let af3 = calculate_allele_frequencies::<3>(genotypes.gt3.view(), maf);
            let af4 = calculate_allele_frequencies::<4>(genotypes.gt4.view(), maf);
            AlleleFrequencies { af2, af3, af4 }
        }
    };

    // TODO re-order the genotypes if some have frequency zero, like we do with the others

    let simd = Simd::detect();

    let mut thread_pool = build_thread_pool(threads);

    let outputs = match simd {
        #[cfg(target_arch = "x86_64")]
        Simd::Avx2 => {
            use crate::simd::lane::f64x4;
            use std::arch::x86_64::__m256d;
            crate::coefficients::calculate_coefficients_gt::<__m256d, f64x4>(
                genotypes,
                allele_frequencies,
                &mut thread_pool,
                iterations,
                num_samples,
            )
        }
        #[cfg(target_arch = "x86_64")]
        Simd::Avx512 => {
            use crate::simd::lane::f64x8;
            use std::arch::x86_64::__m512d;
            crate::coefficients::calculate_coefficients_gt::<__m512d, f64x8>(
                genotypes,
                allele_frequencies,
                &mut thread_pool,
                iterations,
                num_samples,
            )
        }
        #[cfg(target_arch = "aarch64")]
        Simd::Neon => {
            use crate::simd::lane::f64x2;
            use std::arch::aarch64::float64x2_t;
            crate::coefficients::calculate_coefficients_gt::<float64x2_t, f64x2>(
                genotypes,
                allele_frequencies,
                &mut thread_pool,
                iterations,
                num_samples,
            )
        }
        Simd::Scalar => crate::coefficients::calculate_coefficients_gt::<f64, f64>(
            genotypes,
            allele_frequencies,
            &mut thread_pool,
            iterations,
            num_samples,
        ),
    };

    tracker.checkpoint();

    outputs
}

pub fn calculate_relatedness_coefficients_gl(
    genotype_likelihoods: GenotypeLikelihoods,
    allele_frequencies: Option<AlleleFrequencies>,
    threads: Option<NonZeroUsize>,
    iterations: NonZeroU64,
    minimum_allele_frequency: Option<f64>,
    num_samples: Option<usize>,
) -> Vec<Vec<Output>> {
    let tracker = ResourceTracker::new();

    // This is the smallest allele frequency possible given our sample size
    // Anything lower than this is just noise
    let maf = minimum_allele_frequency.unwrap_or(1.0 / (2.0 * genotype_likelihoods.samples as f64));

    assert!(
        0.0 <= maf && maf <= 1.0,
        "Minimum allele frequency must be within 0 to 1"
    );

    let simd = Simd::detect();

    let mut thread_pool = build_thread_pool(threads);

    let calculated_af;
    let allele_frequencies = match allele_frequencies {
        Some(af) => {
            // let (anum_v, num_a) = af.dim();
            // assert!(anum_v == num_v, "Must have same dimension");
            // assert!(num_a == 4, "Must have all four alleles");

            unimplemented!()
            // af.af4
            // af.map_axis(Axis(1), |lane| std::array::from_fn(|i| lane[i]))
        }
        None => {
            calculated_af = match simd {
                #[cfg(target_arch = "x86_64")]
                Simd::Avx512 => {
                    use crate::simd::lane::{f32x8, f64x8};
                    use std::arch::x86_64::__m512d;
                    crate::allele::calculate_allele_frequencies::<__m512d, f32x8, f64x8>(
                        &genotype_likelihoods,
                        &mut thread_pool,
                        iterations,
                        maf,
                    )
                }
                #[cfg(target_arch = "x86_64")]
                Simd::Avx2 => {
                    use crate::simd::lane::{f32x4, f64x4};
                    use std::arch::x86_64::__m256d;
                    crate::allele::calculate_allele_frequencies::<__m256d, f32x4, f64x4>(
                        &genotype_likelihoods,
                        &mut thread_pool,
                        iterations,
                        maf,
                    )
                }
                #[cfg(target_arch = "aarch64")]
                Simd::Neon => {
                    use crate::simd::lane::{f32x2, f64x2};
                    use std::arch::aarch64::float64x2_t;
                    crate::allele::calculate_allele_frequencies::<float64x2_t, f32x2, f64x2>(
                        &genotype_likelihoods,
                        &mut thread_pool,
                        iterations,
                        maf,
                    )
                }
                Simd::Scalar => crate::allele::calculate_allele_frequencies::<f64, f32, f64>(
                    &genotype_likelihoods,
                    &mut thread_pool,
                    iterations,
                    maf,
                ),
            };

            calculated_af
        }
    };

    tracker.checkpoint();

    // TODO in theory we could do some checks here that the af are non-negative, sum to one

    let outputs = match simd {
        #[cfg(target_arch = "x86_64")]
        Simd::Avx512 => {
            use crate::simd::lane::{f32x8, f64x8};
            use std::arch::x86_64::__m512d;

            let glaf = split_gl_af::<f32x8>(genotype_likelihoods, allele_frequencies);
            crate::coefficients::calculate_relatedness_coefficients_gl::<__m512d, f32x8, f64x8>(
                &glaf,
                &mut thread_pool,
                iterations,
                num_samples,
            )
        }
        #[cfg(target_arch = "x86_64")]
        Simd::Avx2 => {
            use crate::simd::lane::{f32x4, f64x4};
            use std::arch::x86_64::__m256d;

            let glaf = split_gl_af::<f32x4>(genotype_likelihoods, allele_frequencies);
            crate::coefficients::calculate_relatedness_coefficients_gl::<__m256d, f32x4, f64x4>(
                &glaf,
                &mut thread_pool,
                iterations,
                num_samples,
            )
        }
        #[cfg(target_arch = "aarch64")]
        Simd::Neon => {
            use crate::simd::lane::{f32x2, f64x2};
            use std::arch::aarch64::float64x2_t;

            let glaf = split_gl_af::<f32x2>(genotype_likelihoods, allele_frequencies);
            crate::coefficients::calculate_relatedness_coefficients_gl::<float64x2_t, f32x2, f64x2>(
                &glaf,
                &mut thread_pool,
                iterations,
                num_samples,
            )
        }
        Simd::Scalar => {
            let glaf = split_gl_af::<f32>(genotype_likelihoods, allele_frequencies);
            crate::coefficients::calculate_relatedness_coefficients_gl::<f64, f32, f64>(
                &glaf,
                &mut thread_pool,
                iterations,
                num_samples,
            )
        }
    };

    tracker.checkpoint();

    outputs
}

fn build_thread_pool(threads: Option<NonZeroUsize>) -> ThreadPool {
    let threads = threads.unwrap_or_else(|| std::thread::available_parallelism().unwrap());

    log::info!("Using thread pool with {threads} threads");

    let pool = ThreadPoolBuilder {
        num_threads: ThreadCount::Count(threads),
        range_strategy: RangeStrategy::WorkStealing,
        cpu_pinning: CpuPinningPolicy::No,
    }
    .build();

    pool
}

pub struct GlAf<L: Lane<f32>> {
    pub af2: LaneVector<f32, L, 2>,
    pub af3: LaneVector<f32, L, 3>,
    pub af4: LaneVector<f32, L, 4>,
    pub gl2: LaneArray2<L, 3>,
    pub gl3: LaneArray2<L, 6>,
    pub gl4: LaneArray2<L, 10>,
    pub num_samples: usize,
}

// Multi-allelic sites ... never again
// This function takes ownership of the input arrays so that they are dropped as soon as we don't need them anymore
// (They take up a lot of memory)
fn split_gl_af<L: Lane<f32>>(
    genotype_likelihoods: GenotypeLikelihoods,
    allele_frequencies: AlleleFrequencies,
) -> GlAf<L> {
    let num_variants = genotype_likelihoods.variants;
    let num_samples = genotype_likelihoods.samples;

    let mut af2 = LaneVector::<f32, L, 2>::empty();
    let mut af3 = LaneVector::<f32, L, 3>::empty();
    let mut af4 = LaneVector::<f32, L, 4>::empty();

    let mut af2b = LaneVectorBuilder::<f32, L, 2>::new(&mut af2);
    let mut af3b = LaneVectorBuilder::<f32, L, 3>::new(&mut af3);
    let mut af4b = LaneVectorBuilder::<f32, L, 4>::new(&mut af4);

    // TODO convert this to lanes here? Will avoid using more memory
    // (Similar to af using a builder)
    let mut gl2 = Vec::<[f32; 3]>::new();
    let mut gl3 = Vec::<[f32; 6]>::new();
    let mut gl4 = Vec::<[f32; 10]>::new();

    let mut nonzero_af_indices = Vec::with_capacity(4);
    let mut af_buf = Vec::with_capacity(4);
    let mut nonzero_gl_indices = Vec::with_capacity(10);
    let mut gl_buf = Vec::with_capacity(10);

    remove_zero_frequencies_gl(
        genotype_likelihoods.gl2.view(),
        &allele_frequencies.af2,
        &mut af2b,
        &mut af3b,
        &mut af4b,
        &mut gl2,
        &mut gl3,
        &mut gl4,
        &mut nonzero_af_indices,
        &mut af_buf,
        &mut nonzero_gl_indices,
        &mut gl_buf,
    );
    drop(genotype_likelihoods.gl2);
    drop(allele_frequencies.af2);

    remove_zero_frequencies_gl(
        genotype_likelihoods.gl3.view(),
        &allele_frequencies.af3,
        &mut af2b,
        &mut af3b,
        &mut af4b,
        &mut gl2,
        &mut gl3,
        &mut gl4,
        &mut nonzero_af_indices,
        &mut af_buf,
        &mut nonzero_gl_indices,
        &mut gl_buf,
    );
    drop(genotype_likelihoods.gl3);
    drop(allele_frequencies.af3);

    remove_zero_frequencies_gl(
        genotype_likelihoods.gl4.view(),
        &allele_frequencies.af4,
        &mut af2b,
        &mut af3b,
        &mut af4b,
        &mut gl2,
        &mut gl3,
        &mut gl4,
        &mut nonzero_af_indices,
        &mut af_buf,
        &mut nonzero_gl_indices,
        &mut gl_buf,
    );

    drop(genotype_likelihoods.gl4);
    drop(allele_frequencies.af4);

    af2b.finish(false);
    af3b.finish(false);
    af4b.finish(false);

    let di = af2.len();
    let tri = af3.len();
    let tetra = af4.len();
    let mono = num_variants - di - tri - tetra;

    log::info!("Identified {di} di-allelic sites");
    log::info!("Identified {tri} tri-allelic sites");
    log::info!("Identified {tetra} tetra-allelic sites");
    log::info!("Discarded {mono} non-segregating sites");

    let gl2a = Array2::from_shape_vec((di, num_samples), gl2).unwrap();
    let gl3a = Array2::from_shape_vec((tri, num_samples), gl3).unwrap();
    let gl4a = Array2::from_shape_vec((tetra, num_samples), gl4).unwrap();

    // This transposes the arrays and converts them to lanes

    let gl2 = convert_to_lanes::<L, 3>(gl2a.view());
    drop(gl2a);
    let gl3 = convert_to_lanes::<L, 6>(gl3a.view());
    drop(gl3a);
    let gl4 = convert_to_lanes::<L, 10>(gl4a.view());
    drop(gl4a);

    GlAf {
        af2,
        af3,
        af4,
        gl2,
        gl3,
        gl4,
        num_samples,
    }
}

// Some bases may be observed at a site due to read errors (even though they don't exist there)
// So if the allele frequencies are zero then remove them
fn remove_zero_frequencies_gl<L: Lane<f32>, const A: usize, const G: usize>(
    gl: ArrayView2<[f32; G]>,
    af: &[[f32; A]],
    af2b: &mut LaneVectorBuilder<'_, f32, L, 2>,
    af3b: &mut LaneVectorBuilder<'_, f32, L, 3>,
    af4b: &mut LaneVectorBuilder<'_, f32, L, 4>,
    gl2: &mut Vec<[f32; 3]>,
    gl3: &mut Vec<[f32; 6]>,
    gl4: &mut Vec<[f32; 10]>,
    nonzero_af_indices: &mut Vec<usize>,
    af_buf: &mut Vec<f32>,
    nonzero_gl_indices: &mut Vec<usize>,
    gl_buf: &mut Vec<f32>,
) {
    gl.outer_iter().zip(af).for_each(|(gl, af)| {
        nonzero_af_indices.clear();
        af_buf.clear();

        for (i, a) in af.iter().enumerate() {
            if *a > 0.0 {
                nonzero_af_indices.push(i);
                af_buf.push(*a);
            }
        }

        if let Some(af_arr) = af_buf.as_array::<2>() {
            af2b.push(af_arr);
        } else if let Some(af_arr) = af_buf.as_array::<3>() {
            af3b.push(af_arr);
        } else if let Some(af_arr) = af_buf.as_array::<4>() {
            af4b.push(af_arr);
        }

        nonzero_gl_indices.clear();
        // New array must match VCF order
        for (j, b) in nonzero_af_indices.iter().enumerate() {
            for a in &nonzero_af_indices[..=j] {
                // Index of (a, b) from VCF spec
                let gl_index = b * (b + 1) / 2 + a;
                nonzero_gl_indices.push(gl_index);
            }
        }

        for sample_gls in gl.iter() {
            gl_buf.clear();
            for i in nonzero_gl_indices.iter() {
                gl_buf.push(sample_gls[*i]);
            }

            if let Some(gl_arr) = gl_buf.as_array::<3>() {
                gl2.push(*gl_arr);
            } else if let Some(gl_arr) = gl_buf.as_array::<6>() {
                gl3.push(*gl_arr);
            } else if let Some(gl_arr) = gl_buf.as_array::<10>() {
                gl4.push(*gl_arr);
            }
        }
    });
}

fn calculate_allele_frequencies<const A: usize>(genotypes: ArrayView2<[u8; 2]>, maf: f64) -> Vec<[f32; A]> {
    genotypes
        .outer_iter()
        .map(|samples| {
            let mut counts = [0u64; A];

            for gt in samples.iter() {
                counts[usize::from(gt[0])] += 1;
                counts[usize::from(gt[1])] += 1;
            }

            let total_alleles = 2 * samples.len();

            let mut freq = counts.map(|c| (c as f64) / (total_alleles as f64));
            for a in freq.iter_mut() {
                if *a > 0.0 && *a < maf {
                    *a = 0.0;
                }
            }

            let freq = sum_to_one(&freq);

            freq.map(|a| a as f32)
        })
        .collect()
}
