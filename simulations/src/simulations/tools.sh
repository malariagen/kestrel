#!/usr/bin/bash
set -euxo pipefail

htslib() {
    git clone -b 1.25 https://github.com/samtools/htslib.git --recurse-submodules
    cd htslib
    autoreconf -i
    ./configure
    make
    cd ..
}

vcfgl() {
    git clone -b v1.3.0 https://github.com/isinaltinkaya/vcfgl.git
    cd vcfgl
    sed -i 's/^LIBS :=.*/& -ldeflate/' Makefile
    make HTSSRC=../htslib
    cp vcfgl $HOME/.local/bin
    cd ..
}

angsd() {
    git clone -b 0.944 https://github.com/ANGSD/angsd.git
    cd angsd
    sed -i 's/^LIBS =.*/& -ldeflate/' Makefile
    sed -i 's/^LIBS =.*/& -ldeflate/' misc/Makefile
    make HTSSRC=../htslib
    cp angsd $HOME/.local/bin
    cd ..
}

ngsrelate() {
    git clone -b v2.3.1 https://github.com/ANGSD/NgsRelate.git
    cd NgsRelate
    sed -i 's/^LDLIBS_COMMON :=.*/& -lcrypto -ldeflate/' Makefile
    make HTSSRC=../htslib
    cp ngsRelate $HOME/.local/bin
    cd ..
}

kestrel() {
    uv tool install kestrel-popgen
}

htslib
vcfgl
angsd
ngsrelate
kestrel
