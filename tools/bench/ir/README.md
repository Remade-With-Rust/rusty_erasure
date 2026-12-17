# Exact instruction counts, ours and ISA-L's

`step.c` single-steps a process between two marker functions and counts retired
instructions on real hardware. Callgrind cannot do this job here: Valgrind has
no model for `GF2P8AFFINEQB`, hides GFNI from `cpuid`, and would profile the
AVX2 path while you believe you are reading the shipping one.

- `probe.rs`: the Rust arm. One call of one operation between the markers,
  after three warm-up calls; prints an output hash and the kernel set.
- `isal.c`: the same operations through ISA-L.
- `ann.py`: attributes a histogram (`STEPOUT=file`) to functions or to lines
  of disassembly.

Build both arms static and non-PIE, so addresses match `nm`:

```sh
gcc -O2 step.c -o step
gcc -O2 -no-pie -static -I ~/isa-l/include isal.c ~/isa-l/.libs/libisal.a -o isal
# probe.rs as src/main.rs of a crate depending on rusty_erasure by path, with
# this workspace's release profile:
RUSTFLAGS="-C relocation-model=static -C target-feature=+crt-static" cargo build --release

./step ./probe encode 10 4 4096 0          # op k p len losses [kernels]
./step ./isal  encode 10 4 4096 0
STEPOUT=h ./step ./probe encode 10 4 4096 0 && python3 ann.py ./probe h
STEPOUT=h ./step ./probe encode 10 4 4096 0 && python3 ann.py ./probe h 'encode_group' 60
```

`RS=1` switches the probe to the Vandermonde matrix. `TREPS=n` makes either arm
time `n` calls instead (ns per call). Two builds may be compared only when
their hashes match. A count is not a time: confirm with an interleaved, pinned
run before claiming speed.
