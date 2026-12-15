This dataset is described in this article: https://pmc.ncbi.nlm.nih.gov/articles/PMC12411389/
Low sequence data: https://www.ncbi.nlm.nih.gov/bioproject/PRJNA1230210

## Download VCF

Download VCF from [10.6075/J0ZP46BH](https://library.ucsd.edu/dc/object/bb5507359c).

```
unzip bb5507359c_2_1.zip
bcftools concat -Oz -o cfw.vcf.bgz chr*_bgl_flt.vcf.gz
bcftools index cfw.vcf.bgz
bcftools view -v snps -m 2 -M 2 -Ou cfw.vcf.bgz | bcftools query -f '%CHROM\t%POS\n' | sed 's/^chr//' | bgzip -c > targets.tsv.gz
tabix -s1 -b2 -e2 targets.tsv.gz
```

## Download FASTA and Index

```
wget https://ftp.ensembl.org/pub/release-102/fasta/mus_musculus/dna/Mus_musculus.GRCm38.dna.primary_assembly.fa.gz
gunzip Mus_musculus.GRCm38.dna.primary_assembly.fa.gz
mv Mus_musculus.GRCm38.dna.primary_assembly.fa GRCm38.fa
samtools faidx GRCm38.fa
minibwa index GRCm38.fa
```

## Download FASTQ

```
RUSTFLAGS="-C target-cpu=native" cargo install --git https://github.com/rnabioco/sracha-rs sracha
sracha info --format=tsv PRJNA1230210 > metadata.tsv
```

## Make BAMs




## Old



