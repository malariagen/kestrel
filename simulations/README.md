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

ls -d AnoGam/* | xargs -P 0 -I % bcftools concat -Oz -o %/AnoGam.vcf.gz %/2L.vcf.gz %/2R.vcf.gz %/3L.vcf.gz %/3R.vcf.gz
ls -d AnoGam/* | xargs -P 0 -I % python subsample-vcf.py %/AnoGam.vcf.gz %/GT.vcf.gz 100000 -d 1000

python simulate-gl.py AnoGam --depths=1,5,10,20,30
python calc-kinship-gl.py AnoGam -k 16 -t 516
python analyze-sim.py AnoGam 
```

### HomSap

```
python simulate-gt.py 248956422 1.15235e-08 1.29e-08 1 HomSap --ne 10000 -r 50
ls -d HomSap/* | xargs -P 0 -I % python subsample-vcf.py %/1.vcf.gz %/GT.vcf.gz 100000 -d 1000
python simulate-gl.py HomSap --depths=1,5,10,20,30
python calc-kinship-gl.py HomSap -k 16 -t 516
python analyze-sim.py HomSap
```

## Real Data

### AnoGam

Run `download-gaard.ipynb` to download the VCF files. Then

```
bcftools concat -Oz -o GAARD.vcf.gz GAARD-2L.vcf.gz GAARD-2R.vcf.gz GAARD-3L.vcf.gz GAARD-3R.vcf.gz
mkdir -p GAARD-100k/0
python subsample-vcf.py GAARD.vcf.gz GAARD-100k/0/GT.vcf.gz 100000 -d 1000
python simulate-gl.py GAARD-100k --depths=1,5,10,20,30
python calc-kinship-gl.py GAARD-100k -k 238 -t 238
python analyze-real.py GAARD-100k gaard_related_pairs.csv
```

### HomSap

A very helpful explanation of the gnomAD release can be found [here](https://gnomad.broadinstitute.org/news/2021-10-gnomad-v3-1-2-minor-release/).

Download the [sample metadata](https://storage.googleapis.com/gcp-public-data--gnomad/release/3.1.2/vcf/genomes/gnomad.genomes.v3.1.2.hgdp_1kg_subset_sample_meta.tsv.bgz) and [chromosome 1 VCF](https://storage.googleapis.com/gcp-public-data--gnomad/release/3.1.2/vcf/genomes/gnomad.genomes.v3.1.2.hgdp_tgp.chr1.vcf.bgz) (warning, 250 GB). The columns in the sample metadata and INFO fields in the VCF are documented [here](https://gnomad.broadinstitute.org/help/hgdp-1kg-annotations).

```
python hq-samples.py gnomad.genomes.v3.1.2.hgdp_1kg_subset_sample_meta.tsv.bgz high_quality_samples.txt
./filter-gnomad.sh gnomad.genomes.v3.1.2.hgdp_tgp.chr1.vcf.bgz high_quality_samples.txt chr1.filtered.vcf.bgz
mkdir -p gnomAD-100k/0
python subsample-vcf.py chr1.filtered.vcf.gz gnomAD-100k/0/GT.vcf.gz 100000 -d 1000
python simulate-gl.py gnomAD-100k --depths=1,5,10,20,30
python calc-kinship-gl.py gnomAD-100k -k 1838 -t 1838
python analyze-real.py gnomAD-100k gnomad_related_pairs.csv
```
