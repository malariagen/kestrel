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
