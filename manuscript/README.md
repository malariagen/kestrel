## Install Tools

On Debian and Ubuntu, install required dependencies with `sudo apt install pv bcftools build-essential autoconf libbz2-dev liblzma-dev libdeflate-dev` (other platforms are similar). Then run `tools.sh` to build all tools needed.

Afterwards, to setup the Python tools for simulations:

```
uv sync
source .venv/bin/active
cd src/simulations
```

## Simulated Data

### AnoGam

```
python simulate-gt.py 49364325 1.3e-8 3.5e-9 2L AnoGam --ne 10000 -r 50
python simulate-gt.py 61545105 1.3e-8 3.5e-9 2R AnoGam --ne 10000 -r 50
python simulate-gt.py 41963435 1.3e-8 3.5e-9 3L AnoGam --ne 10000 -r 50
python simulate-gt.py 53200684 1.6e-8 3.5e-9 3R AnoGam --ne 10000 -r 50

ls -d AnoGam/* | xargs -P 0 -I % bcftools concat -Oz -o %/AnoGam.vcf.bgz %/2L.vcf.bgz %/2R.vcf.bgz %/3L.vcf.bgz %/3R.vcf.bgz
ls -d AnoGam/* | xargs -P 0 -I % python subsample-vcf.py %/AnoGam.vcf.bgz %/GT.vcf.bgz 100000 -d 1000

python simulate-gl.py AnoGam --depths=1,5,10,20,30
python calc-kinship-gl.py AnoGam -k 16
python analyze-sim.py AnoGam 
```

### HomSap

```
python simulate-gt.py 248956422 1.15235e-08 1.29e-08 1 HomSap --ne 10000 -r 50
ls -d HomSap/* | xargs -P 0 -I % python subsample-vcf.py %/1.vcf.bgz %/GT.vcf.bgz 100000 -d 1000
python simulate-gl.py HomSap --depths=1,5,10,20,30
python calc-kinship-gl.py HomSap -k 16
python analyze-sim.py HomSap
```

## Real Data

### _Anopheles gambiae_ and _Anopheles stephensi_ from [Ag3](https://malariagen.github.io/vector-data/ag3/ag3.0.html) and [As1](https://malariagen.github.io/vector-data/as1/as1.0.html)

Run `download-anoph.ipynb` to download the VCF files for _An. gambiae_ and _An. stephensi_. Then

```
pv GAARD.vcf.bgz | bcftools view -S gambiae.txt -c 1 -Oz -o gambiae.vcf.bgz -
mkdir -p Anoph/{gambiae,stephensi}
python subsample-vcf.py gambiae.vcf.bgz Anoph/gambiae/GT.vcf.bgz 100000 -d 1000
python subsample-vcf.py stephensi.vcf.bgz Anoph/stephensi/GT.vcf.bgz 100000 -d 1000
python simulate-gl.py Anoph --depths=1,5,10,20,30
python calc-kinship-gl.py Anoph -t 20
python analyze-real.py Anoph
```

### _Homo sapiens_ from [gnomAD](https://gnomad.broadinstitute.org/news/2021-10-gnomad-v3-1-2-minor-release/)

A very helpful explanation of the gnomAD release can be found [here](https://gnomad.broadinstitute.org/news/2021-10-gnomad-v3-1-2-minor-release/).

Download the [sample metadata](https://storage.googleapis.com/gcp-public-data--gnomad/release/3.1.2/vcf/genomes/gnomad.genomes.v3.1.2.hgdp_1kg_subset_sample_meta.tsv.bgz) and [chromosome 1 VCF](https://storage.googleapis.com/gcp-public-data--gnomad/release/3.1.2/vcf/genomes/gnomad.genomes.v3.1.2.hgdp_tgp.chr1.vcf.bgz) (warning, 250 GB). The columns in the sample metadata and INFO fields in the VCF are documented [here](https://gnomad.broadinstitute.org/help/hgdp-1kg-annotations).

```
python hq-samples.py gnomad.genomes.v3.1.2.hgdp_1kg_subset_sample_meta.tsv.bgz
./filter-gnomad.sh gnomad.genomes.v3.1.2.hgdp_tgp.chr1.vcf.bgz chr1.filtered.vcf.bgz
pv chr1.filtered.vcf.bgz | bcftools view -S CEU.txt -c 1 -Oz -o CEU.vcf.bgz -
pv chr1.filtered.vcf.bgz | bcftools view -S PJL.txt -c 1 -Oz -o PJL.vcf.bgz -
mkdir -p gnomAD/{CEU,PJL}
python subsample-vcf.py CEU.vcf.bgz gnomAD/CEU/GT.vcf.bgz 100000 -d 1000
python subsample-vcf.py PJL.vcf.bgz gnomAD/PJL/GT.vcf.bgz 100000 -d 1000
python simulate-gl.py gnomAD --depths=1,5,10,20,30
python calc-kinship-gl.py gnomAD -t 20
python analyze-real.py gnomAD
```

### _Mus Musculus_

This is a dataset of 946 outbred mice sequenced to ~0.2x coverage described in [PMC12411389](https://pmc.ncbi.nlm.nih.gov/articles/PMC12411389/). The low coverage read data is at [PRJNA1230210](https://www.ncbi.nlm.nih.gov/bioproject/PRJNA1230210), though with only 943 samples. Our goal is construct VCF files with PLs for all the samples to estimate the kinship of the mice.

## Download VCF

The mouse genome is very large, so to avoid creating pileups for non-segregating sites we will extract a target list from the pre-processed VCF with hard-called genotypes from the paper [10.6075/J0ZP46BH](https://library.ucsd.edu/dc/object/bb5507359c).

```
unzip bb5507359c_2_1.zip
bcftools concat -Oz -o cfw-gt.vcf.bgz chr*_bgl_flt.vcf.gz
bcftools index cfw-gt.vcf.bgz
bcftools view -v snps -m 2 -M 2 -Ou cfw-gt.vcf.bgz | bcftools query -f '%CHROM\t%POS\n' | sed 's/^chr//' | bgzip -c > targets.tsv.bgz
tabix -s1 -b2 -e2 targets.tsv.bgz
```

## Download Reference Genome

We need to align the reads to the GRCm38 reference genome for mice, the same one used in the paper.

```
wget https://ftp.ensembl.org/pub/release-102/fasta/mus_musculus/dna/Mus_musculus.GRCm38.dna.primary_assembly.fa.gz
gunzip Mus_musculus.GRCm38.dna.primary_assembly.fa.gz
mv Mus_musculus.GRCm38.dna.primary_assembly.fa GRCm38.fa
samtools faidx GRCm38.fa
minibwa index GRCm38.fa
```

## Download FASTQ

These are the raw reads. Warning: this takes up around 500 GB of space.

```
RUSTFLAGS="-C target-cpu=native" cargo install --git https://github.com/rnabioco/sracha-rs sracha
sracha info --format=tsv PRJNA1230210 > metadata.tsv
sracha get PRJNA1230210
```

## Make BAMs

Next we align the reads to the reference genome using [minibwa](https://github.com/lh3/minibwa) and then process with samtools. This may take a day or two...

```
python make-bam.py metadata.tsv -t 8
```

## Make VCFs

```
python make-vcf.py bam -t 8
bcftools concat -Oz -o cfw-pl.vcf.bgz vcf/chr{1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19}.vcf.bgz
```

