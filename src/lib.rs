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
    use numpy::{IntoPyArray, PyArray1, PyArray2, PyArray3, PyReadonlyArray2, PyReadonlyArray3};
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

    /// Estimate Jacquard coefficients, kinship and inbreeding from genotype calls.
    ///
    /// `genotypes` is a uint8 array of shape (variants, samples, 2) holding the allele
    /// index (0 = REF, 1-3 = ALT) of each call: the malariagen / scikit-allel layout, so
    /// `ds["call_genotype"].values.view(np.uint8)` can be passed straight in. Sites with up
    /// to four alleles are supported. Sites with a missing call (-1, which is 255 as uint8)
    /// are skipped, as when reading a VCF.
    ///
    /// `allele_frequencies` is an optional float array of shape (variants, alleles), with
    /// 2 to 4 columns, holding the frequency of each allele (REF first) at each site, in
    /// the same order as `genotypes`: for example population frequencies from a reference
    /// panel that excludes relatives. They are used as given. A frequency of 0 for an
    /// allele that the samples carry gives those genotypes zero probability, so such sites
    /// contribute almost nothing. When omitted, frequencies are estimated from the samples,
    /// and `minimum_allele_frequency` can be used to zero out rare alleles.
    ///
    /// Returns an object with `jacquard` (samples x samples x 9), `kinship`
    /// (samples x samples) and `inbreeding` (samples).
    #[pyfunction]
    #[pyo3(signature = (genotypes, allele_frequencies = None, threads = None, iterations = NonZeroU64::new(100).unwrap(), minimum_allele_frequency = None))]
    fn relatedness_coefficients_gt<'py>(
        py: Python<'py>,
        genotypes: PyReadonlyArray3<'py, u8>,
        allele_frequencies: Option<PyReadonlyArray2<'py, f64>>,
        threads: Option<NonZeroUsize>,
        iterations: NonZeroU64,
        minimum_allele_frequency: Option<f64>,
    ) -> PyResult<Coefficients> {
        const MISSING: u8 = u8::MAX;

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

        let gt_view = genotypes.as_array();
        let af_view = allele_frequencies.as_ref().map(|a| a.as_array());

        let (variants, samples, ploidy) = gt_view.dim();

        if variants == 0 || samples == 0 {
            return Err(PyValueError::new_err(format!(
                "genotypes must have at least one variant and one sample, got shape ({variants}, {samples}, {ploidy})"
            )));
        }

        if ploidy != 2 {
            return Err(PyValueError::new_err(format!(
                "genotypes must be diploid, with shape (variants, samples, 2), got ploidy {ploidy}"
            )));
        }

        if let Some(af) = &af_view {
            let (af_variants, af_alleles) = af.dim();

            if af_variants != variants {
                return Err(PyValueError::new_err(format!(
                    "allele_frequencies must have one row per variant: got {af_variants}, expected {variants}"
                )));
            }

            if !(2..=4).contains(&af_alleles) {
                return Err(PyValueError::new_err(format!(
                    "allele_frequencies must have 2 to 4 columns (REF first), got {af_alleles}"
                )));
            }

            if let Some(bad) = af.iter().find(|p| !(0.0..=1.0).contains(*p)) {
                return Err(PyValueError::new_err(format!(
                    "allele_frequencies must be between 0 and 1, found {bad}"
                )));
            }

            for (v, row) in af.outer_iter().enumerate() {
                let total: f64 = row.sum();
                if (total - 1.0).abs() > 1e-4 {
                    return Err(PyValueError::new_err(format!(
                        "allele_frequencies must sum to 1 at each site, got {total} at variant {v}"
                    )));
                }
            }
        }

        // Kestrel stores sites with 2, 3 and 4 alleles separately. Route each site by its
        // highest allele index (or highest allele with a non-zero supplied frequency).
        // Unused allele slots are harmless: they never appear in an observed genotype.
        let mut gt2 = Vec::<[u8; 2]>::new();
        let mut gt3 = Vec::<[u8; 2]>::new();
        let mut gt4 = Vec::<[u8; 2]>::new();

        let mut af2 = Vec::<[f32; 2]>::new();
        let mut af3 = Vec::<[f32; 3]>::new();
        let mut af4 = Vec::<[f32; 4]>::new();

        let mut skipped_missing = 0usize;

        for (v, site) in gt_view.outer_iter().enumerate() {
            let mut max_allele = 0u8;
            let mut missing = false;

            for &allele in site.iter() {
                if allele == MISSING {
                    missing = true;
                    break;
                }
                if allele > 3 {
                    return Err(PyValueError::new_err(format!(
                        "allele indices must be 0-3 (up to four alleles per site), found {allele} at variant {v}"
                    )));
                }
                max_allele = max_allele.max(allele);
            }

            if missing {
                skipped_missing += 1;
                continue;
            }

            let mut num_alleles = usize::from(max_allele) + 1;

            if let Some(af) = &af_view {
                let row = af.row(v);

                if num_alleles > row.len() {
                    return Err(PyValueError::new_err(format!(
                        "variant {v} has allele {max_allele}, but allele_frequencies only has {} columns",
                        row.len()
                    )));
                }

                if let Some(last) = row.iter().rposition(|&p| p > 0.0) {
                    num_alleles = num_alleles.max(last + 1);
                }
            }

            let num_alleles = num_alleles.max(2);
            let calls = site.outer_iter().map(|call| [call[0], call[1]]);

            match num_alleles {
                2 => gt2.extend(calls),
                3 => gt3.extend(calls),
                _ => gt4.extend(calls),
            }

            if let Some(af) = &af_view {
                let row = af.row(v);
                match num_alleles {
                    2 => af2.push(std::array::from_fn(|i| row[i] as f32)),
                    3 => af3.push(std::array::from_fn(|i| row[i] as f32)),
                    _ => af4.push(std::array::from_fn(|i| row.get(i).copied().unwrap_or(0.0) as f32)),
                }
            }
        }

        if skipped_missing > 0 {
            log::info!("Skipped {skipped_missing} sites with missing data");
        }

        let (n2, n3, n4) = (gt2.len() / samples, gt3.len() / samples, gt4.len() / samples);

        if n2 + n3 + n4 == 0 {
            return Err(PyValueError::new_err(format!(
                "no usable sites: all {variants} sites have a missing call"
            )));
        }

        let genotypes = Genotypes {
            gt2: Array2::from_shape_vec((n2, samples), gt2).unwrap(),
            gt3: Array2::from_shape_vec((n3, samples), gt3).unwrap(),
            gt4: Array2::from_shape_vec((n4, samples), gt4).unwrap(),
            samples,
            variants: n2 + n3 + n4,
        };

        let allele_frequencies = af_view.map(|_| AlleleFrequencies { af2, af3, af4 });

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
