use ndarray::{Array1, Array2, Array3};

use crate::{algebra::dot, coefficients::Output};

mod algebra;
mod allele;
mod cholesky;
pub mod cli;
mod cls;
mod coefficients;
mod conditional;
// mod eigenval;
mod iis;
mod jacquard;
mod lanearray2;
mod lanevector;
mod log;
mod mixture;
mod quadratic;
mod simd;
mod sqp;
mod util;
mod vcf;
mod wrapper;

#[pyo3::pymodule]
mod kestrel {

    use std::num::{NonZeroU64, NonZeroUsize};

    use ndarray::Array2;
    use numpy::{IntoPyArray, PyArray1, PyArray2, PyArray3, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArray3};
    use pyo3::{
        exceptions::{PyNotImplementedError, PyRuntimeError, PyValueError},
        prelude::*,
    };

    use crate::{
        build_arrays, cli,
        vcf::{AlleleFrequencies, Genotypes},
    };

    #[pyclass]
    struct Coefficients {
        #[pyo3(get)]
        pub jacquard: Py<PyArray3<f64>>,
        #[pyo3(get)]
        pub kinship: Py<PyArray2<f64>>,
        #[pyo3(get)]
        pub inbreeding: Py<PyArray1<f64>>,
    }

    /// Estimate Jacquard coefficients, kinship and inbreeding from biallelic genotypes.
    ///
    /// `genotypes` is a uint8 array of shape (variants, samples) holding the number of
    /// ALT alleles in each call: 0, 1 or 2 (for example from scikit-allel's
    /// `GenotypeArray.to_n_alt()`). Only biallelic sites are supported, and missing calls
    /// must be filtered out beforehand.
    ///
    /// `allele_frequencies` is an optional float array of shape (variants,) holding the
    /// ALT allele frequency at each site, in the same order as the rows of `genotypes`,
    /// for example population frequencies from a reference panel that excludes relatives.
    /// They are used as given. A frequency of exactly 0 or 1 at a site where the samples
    /// are polymorphic gives the observed genotypes zero probability, so those sites
    /// contribute almost nothing. When omitted, frequencies are estimated from the samples,
    /// and `minimum_allele_frequency` can be used to zero out rare alleles.
    ///
    /// Returns an object with `jacquard` (samples x samples x 9), `kinship`
    /// (samples x samples) and `inbreeding` (samples).
    #[pyfunction]
    #[pyo3(signature = (genotypes, allele_frequencies = None, threads = None, iterations = NonZeroU64::new(100).unwrap(), minimum_allele_frequency = None))]
    fn relatedness_coefficients_gt<'py>(
        py: Python<'py>,
        genotypes: PyReadonlyArray2<'py, u8>,
        allele_frequencies: Option<PyReadonlyArray1<'py, f64>>,
        threads: Option<NonZeroUsize>,
        iterations: NonZeroU64,
        minimum_allele_frequency: Option<f64>,
    ) -> PyResult<Coefficients> {
        if allele_frequencies.is_some() && minimum_allele_frequency.is_some() {
            return Err(PyValueError::new_err(
                "minimum_allele_frequency only applies when frequencies are estimated from the samples; \
                 don't pass it together with allele_frequencies",
            ));
        }

        if let Some(maf) = minimum_allele_frequency {
            if !(0.0..=1.0).contains(&maf) {
                return Err(PyValueError::new_err(format!(
                    "minimum_allele_frequency must be between 0 and 1, got {maf}"
                )));
            }
        }

        let n_alt = genotypes.as_array();
        let (variants, samples) = n_alt.dim();

        if variants == 0 || samples == 0 {
            return Err(PyValueError::new_err(format!(
                "genotypes must have at least one variant and one sample, got shape ({variants}, {samples})"
            )));
        }

        if let Some(bad) = n_alt.iter().find(|&&g| g > 2) {
            return Err(PyValueError::new_err(format!(
                "genotypes must be ALT allele counts (0, 1 or 2), found {bad}; filter out missing calls and non-biallelic sites first"
            )));
        }

        let allele_frequencies = match allele_frequencies {
            None => None,
            Some(af) => {
                let af = af.as_array();

                if af.len() != variants {
                    return Err(PyValueError::new_err(format!(
                        "allele_frequencies must have one value per variant: got {}, expected {variants}",
                        af.len()
                    )));
                }

                if let Some(bad) = af.iter().find(|p| !(0.0..=1.0).contains(*p)) {
                    return Err(PyValueError::new_err(format!(
                        "allele_frequencies must be between 0 and 1, found {bad}"
                    )));
                }

                // [REF, ALT] frequencies at each site, matching kestrel's own estimates
                let af2 = af.iter().map(|&p| [(1.0 - p) as f32, p as f32]).collect();

                Some(AlleleFrequencies {
                    af2,
                    af3: Vec::new(),
                    af4: Vec::new(),
                })
            }
        };

        // Kestrel's internal format stores each call as a pair of allele indices
        let gt2 = n_alt.mapv(|g| match g {
            0 => [0, 0],
            1 => [0, 1],
            _ => [1, 1],
        });

        let genotypes = Genotypes {
            gt2,
            gt3: Array2::from_elem((0, samples), [0, 0]),
            gt4: Array2::from_elem((0, samples), [0, 0]),
            samples,
            variants,
        };

        // Release the GIL while the (multithreaded) calculation runs
        let outputs = py.detach(|| {
            crate::wrapper::calculate_relatedness_coefficients_gt(
                genotypes,
                allele_frequencies,
                threads,
                iterations,
                minimum_allele_frequency,
                None,
            )
        });

        let (jacquard, kinship, inbreeding) = build_arrays(&outputs);

        Ok(Coefficients {
            jacquard: jacquard.into_pyarray(py).unbind(),
            kinship: kinship.into_pyarray(py).unbind(),
            inbreeding: inbreeding.into_pyarray(py).unbind(),
        })

        // TODO finish this - think this is done now?

        // let outputs = crate::wrapper::calculate_relatedness_coefficients_gt(gt_view, af_view, threads, iterations);

        // let (jacquard, kinship, inbreeding) = build_arrays(&outputs);

        // Coefficients {
        //     jacquard: jacquard.into_pyarray(py).unbind(),
        //     kinship: kinship.into_pyarray(py).unbind(),
        //     inbreeding: inbreeding.into_pyarray(py).unbind(),
        // }
    }

    #[pyfunction]
    #[pyo3(signature = (genotype_likelihoods, allele_frequencies = None, threads = None, iterations = NonZeroU64::new(100).unwrap(), minimum_allele_frequency = None))]
    fn relatedness_coefficients_gl<'py>(
        genotype_likelihoods: PyReadonlyArray3<'py, f64>,
        allele_frequencies: Option<PyReadonlyArray2<'py, f64>>,
        threads: Option<NonZeroUsize>,
        iterations: NonZeroU64,
        minimum_allele_frequency: Option<f64>,
    ) -> PyResult<Coefficients> {
        let _ = (genotype_likelihoods, allele_frequencies, threads, iterations, minimum_allele_frequency);

        // TODO: convert genotype likelihoods and call wrapper::calculate_relatedness_coefficients_gl
        Err(PyNotImplementedError::new_err(
            "relatedness_coefficients_gl is not implemented yet; use the kestrel command-line tool for genotype likelihoods",
        ))

        // TODO finish this

        // let gl = GenotypeLikelihoods { gl}

        // let outputs = crate::wrapper::calculate_relatedness_coefficients_gl(
        //     gl_view,
        //     af_view,
        //     threads,
        //     iterations,
        //     minimum_allele_frequency,
        // );

        // let (jacquard, kinship, inbreeding) = build_arrays(&outputs);

        // (
        //     jacquard.into_pyarray(py),
        //     kinship.into_pyarray(py),
        //     inbreeding.into_pyarray(py),
        // )
    }

    // https://www.maturin.rs/bindings.html#both-binary-and-library
    #[pyfunction]
    fn run_cli(py: Python) -> PyResult<()> {
        let args = py.import("sys")?.getattr("argv")?.extract::<Vec<String>>()?;

        cli::run_cli(&args).map_err(|e| PyRuntimeError::new_err(format!("{:#}", e)))
    }
}

fn build_arrays(outputs: &[Vec<Output>]) -> (Array3<f64>, Array2<f64>, Array1<f64>) {
    let num_samples = outputs.len();

    let mut jacquard = Array3::<f64>::zeros((num_samples, num_samples, 9));
    let mut kinship = Array2::<f64>::zeros((num_samples, num_samples));
    let mut inbreeding = Array1::<f64>::zeros(num_samples);

    let kinship_vec = [1.0, 0.0, 0.5, 0.0, 0.5, 0.0, 0.5, 0.25, 0.0];

    for out in outputs.iter().flatten() {
        let x = out.x;
        let y = out.y;

        for i in 0..9 {
            jacquard[[x, y, i]] = out.jacquard[i];
        }

        if x != y {
            // Need to swap D3 and D5, and D4 and D6
            // The rest are the same.
            jacquard[[y, x, 0]] = out.jacquard[0];
            jacquard[[y, x, 1]] = out.jacquard[1];
            jacquard[[y, x, 2]] = out.jacquard[4];
            jacquard[[y, x, 3]] = out.jacquard[5];
            jacquard[[y, x, 4]] = out.jacquard[2];
            jacquard[[y, x, 5]] = out.jacquard[3];
            jacquard[[y, x, 6]] = out.jacquard[6];
            jacquard[[y, x, 7]] = out.jacquard[7];
            jacquard[[y, x, 8]] = out.jacquard[8];
        }

        kinship[[x, y]] = dot(&out.jacquard, &kinship_vec);

        if x != y {
            kinship[[y, x]] = kinship[[x, y]];
        } else {
            inbreeding[x] = 2.0 * kinship[[x, x]] - 1.0;
        }
    }

    (jacquard, kinship, inbreeding)
}
