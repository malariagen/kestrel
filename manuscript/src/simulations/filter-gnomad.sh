#!/usr/bin/bash
set -euo pipefail
# Keep bi-allelic SNPs that pass the variant filter and are also for high quality samples
pv "$1" | \
    bcftools view --threads 8 -S high_quality_samples.txt -f PASS -v snps -i 'INFO/n_alt_alleles=1' -c 1 -Ou - | \
    bcftools annotate --threads 8 -x ID,QUAL,INFO,^FORMAT/GT -Oz -o "$2"
