use std::num::{NonZeroU64, NonZeroUsize};
use std::path::PathBuf;

use anyhow::Result;
use clap::{Parser, ValueEnum};
use csv::WriterBuilder;
use env_logger::{Builder, Env};

use crate::algebra::dot;
use crate::coefficients::Output;

#[derive(Parser)]
#[command(name = "kestrel", version, about)]
struct Args {
    /// VCF file with genotypes (GT) or genotype likelihoods (GL, PL)
    input: PathBuf,

    /// Tab-separated file to write the coefficients to
    output: PathBuf,

    /// Where the allele frequencies come from
    #[arg(short = 'a', long, value_enum, default_value_t = AlleleFreqs::Estimate)]
    allele_freqs: AlleleFreqs,

    /// Which FORMAT field to compute kinship from
    #[arg(short = 'f', long, value_enum, default_value_t = Field::GT)]
    field: Field,

    /// Number of threads used for parallelism, defaults to all available threads
    #[arg(short = 't', long)]
    threads: Option<NonZeroUsize>,

    /// Maximum number of iterations for minimization algorithm
    #[arg(short = 'i', long, default_value = "100")]
    iterations: NonZeroU64,

    /// Allele frequencies below this threshold are set to zero
    #[arg(short = 'm', long)]
    minimum_allele_frequency: Option<f64>,

    /// Only calculate the Jacquard coefficients for the first n samples in the VCF file.
    /// This is useful if you have extra samples to be included when calculating allele
    /// frequencies, but not their IBD relationships.
    #[arg(short = 's', long)]
    samples: Option<usize>,
}

#[derive(Clone, Copy, ValueEnum)]
#[value(rename_all = "UPPERCASE")]
enum Field {
    /// Hard-called genotypes
    GT,
    /// Log-scaled genotype likelihoods
    GL,
    /// Phred-scaled genotype likelihoods
    PL,
}

#[derive(Clone, Copy, ValueEnum, PartialEq, Eq)]
enum AlleleFreqs {
    /// Estimate the frequencies from the samples in the VCF
    Estimate,
    /// Read pre-computed frequencies from the AF INFO field
    Info,
}

pub fn run_cli(cmd_args: &[String]) -> Result<()> {
    let args = Args::parse_from(cmd_args);

    Builder::from_env(Env::default().default_filter_or("info"))
        .format_timestamp(None)
        .format_target(false)
        .init();

    log::info!("Kestrel {}", env!("CARGO_PKG_VERSION"));
    log::info!("Command {}", cmd_args.join(" "));

    let vcf_file = &args.input;
    let parse_af = args.allele_freqs == AlleleFreqs::Info;

    let iters = args.iterations;
    let maf = args.minimum_allele_frequency;
    let num_samples = args.samples;

    log::info!("Parsing VCF");

    let (samples, outputs) = match args.field {
        Field::GL => {
            let result = crate::vcf::parse_vcf_gl(vcf_file, parse_af, true)?;
            let outputs = crate::wrapper::calculate_relatedness_coefficients_gl(
                result.gl,
                result.af,
                args.threads,
                iters,
                maf,
                num_samples,
            );
            (result.samples, outputs)
        }
        Field::PL => {
            let result = crate::vcf::parse_vcf_gl(vcf_file, parse_af, false)?;
            let outputs = crate::wrapper::calculate_relatedness_coefficients_gl(
                result.gl,
                result.af,
                args.threads,
                iters,
                maf,
                num_samples,
            );
            (result.samples, outputs)
        }
        Field::GT => {
            let result = crate::vcf::parse_vcf_gt(vcf_file, parse_af)?;
            let outputs = crate::wrapper::calculate_relatedness_coefficients_gt(
                result.gt,
                result.af,
                args.threads,
                iters,
                maf,
                num_samples,
            );
            (result.samples, outputs)
        }
    };

    write_output(args.output, &samples, &outputs)?;

    Ok(())
}

fn write_output(ofile: PathBuf, samples: &[String], outputs: &[Vec<Output>]) -> Result<()> {
    let mut writer = WriterBuilder::new().delimiter(b'\t').from_path(ofile)?;

    writer.write_record([
        "sample1",
        "sample2",
        "kinship",
        "inbreeding1",
        "inbreeding2",
        "jacquard1",
        "jacquard2",
        "jacquard3",
        "jacquard4",
        "jacquard5",
        "jacquard6",
        "jacquard7",
        "jacquard8",
        "jacquard9",
        "iterations",
        "objective",
        "condition",
    ])?;

    let kinship_vec = [1.0, 0.0, 0.5, 0.0, 0.5, 0.0, 0.5, 0.25, 0.0];
    let inbreeding1_vec = [1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    let inbreeding2_vec = [1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0];

    for out in outputs.iter().flatten() {
        let sample1 = samples[out.x].to_string();
        let sample2 = samples[out.y].to_string();

        // The trailing digits are not statistically significant, and f32 saves file space
        let delta1 = (out.jacquard[0] as f32).to_string();
        let delta2 = (out.jacquard[1] as f32).to_string();
        let delta3 = (out.jacquard[2] as f32).to_string();
        let delta4 = (out.jacquard[3] as f32).to_string();
        let delta5 = (out.jacquard[4] as f32).to_string();
        let delta6 = (out.jacquard[5] as f32).to_string();
        let delta7 = (out.jacquard[6] as f32).to_string();
        let delta8 = (out.jacquard[7] as f32).to_string();
        let delta9 = (out.jacquard[8] as f32).to_string();

        let kinship = (dot(&out.jacquard, &kinship_vec) as f32).to_string();
        let inbreeding1 = (dot(&out.jacquard, &inbreeding1_vec) as f32).to_string();
        let inbreeding2 = (dot(&out.jacquard, &inbreeding2_vec) as f32).to_string();

        let iterations = out.iters.to_string();
        let objective = (out.obj as f32).to_string();
        let condition = (out.cond.log10() as f32).to_string();

        let record = [sample1, sample2, kinship, inbreeding1, inbreeding2, delta1, delta2, delta3, delta4, delta5, delta6, delta7, delta8, delta9, iterations, objective, condition];

        writer.write_record(record)?;
    }

    writer.flush()?;

    Ok(())
}
