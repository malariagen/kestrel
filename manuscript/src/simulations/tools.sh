#!/usr/bin/bash
set -euxo pipefail

htslib() {
    git clone https://github.com/samtools/htslib.git --recurse-submodules || true
    cd htslib
    git checkout 1.25
    autoreconf -i
    ./configure
    make
    cd ..
}

vcfgl() {
    git clone https://github.com/isinaltinkaya/vcfgl.git || true
    cd vcfgl
    git checkout v1.3.0
    sed -i 's/^LIBS :=.*/& -ldeflate/' Makefile
    make HTSSRC=../htslib
    cp vcfgl $HOME/.local/bin
    cd ..
}

angsd() {
    git clone https://github.com/ANGSD/angsd.git || true
    cd angsd
    git checkout 0.944
    sed -i 's/^LIBS =.*/& -ldeflate/' Makefile
    sed -i 's/^LIBS =.*/& -ldeflate/' misc/Makefile
    make HTSSRC=../htslib
    cp angsd $HOME/.local/bin
    cd ..
}

ngsrelate() {
    git clone https://github.com/ANGSD/NgsRelate.git || true
    cd NgsRelate
    git checkout v2.3.1
    sed -i 's/^LDLIBS_COMMON :=.*/& -lcrypto -ldeflate/' Makefile
    make HTSSRC=../htslib
    cp ngsRelate $HOME/.local/bin
    cd ..
}

kestrel() {
    RUSTFLAGS='-C target-cpu=native' cargo build --release --target-dir ./target
    cp ./target/release/kestrel $HOME/.local/bin
}

htslib
vcfgl
angsd
ngsrelate
kestrel
