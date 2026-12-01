<div align="center">

# Minecraft bedrock finder

###### Find any bedrock pattern blazingly fast.

<img width="500" alt="image" src="https://github.com/user-attachments/assets/4213b9ec-0a79-4f60-a6cb-01e32b10de02"/>

</div>

<br>

This tool searches a world's seed spiraling outwards from a given coordinate _(0,0 by default)_, until it finds the pattern specified.

---

## Table of contents

- [Installation](#installation)
  - [Linux](#linux)
- [Lore](#lore)
- [Features](#features)
  - [GUI](#gui)
  - [GPU Acceleration](#gpu-acceleration)
- [Benchmarks](#benchmarks)
  - [Test 1: Single loose block, floor, origin](#test-1-single-loose-block-floor-origin-maximum-throughput)
  - [Test 2: Guaranteed block, floor, origin](#test-2-guaranteed-block-floor-origin-startup-overhead)
  - [Test 3: Four blocks, mixed floor probabilities, origin](#test-3-four-blocks-mixed-floor-probabilities-origin-realistic-query)
  - [Test 4: Four blocks, floor, distant start](#test-4-four-blocks-floor-distant-start-large-spiral)
  - [Test 5: Six blocks, roof, origin](#test-5-six-blocks-roof-origin-tight-filter)
  - [Test 6: Six blocks, roof, negative distant start](#test-6-six-blocks-roof-negative-distant-start-worst-case)
  - [Summary](#summary)
- [Credits](#credits)

---

## Installation

### Linux

> [!NOTE]
> To build this project, you must have Rust and Cargo installed.

```bash
# Firstly, clone the repo.
git clone https://github.com/akai-hana/minecraft-bedrock-finder

# Go into the cloned directory...
cd minecraft-bedrock-finder

# ... And finally compile the project.
cargo build --release
```

And that's it!

Now you can then execute it by doing:

```bash
./target/release/bedrockformation
```

..., where the binary is located.

<sub>*(or just going there and double clicking the file)*</sub>

## Lore

This project started as the idea to make a Rust port of [Developer-Mike's Minecraft Bedrock Formation Finder](https://github.com/Developer-Mike/Minecraft-Bedrock-Formation-Finder-1.18), for better performance.

Now, since his implementation was done entirely using OOP, I decided to rewrite it basically from scratch, in order to achieve better performance, so consider this repo its own thing, featuring many new, very juicy features. I did get bits and pieces from Mike's code though, so I am thankful to thee. 

## Features

### GUI

Most prominently, this program offers a graphical and intuitive UI to point-and-click the bedrock patterns to search.

![Screenshot of the Bedrock Formation Finder GUI](docs/gui.png)

The GUI is written using Iced, a library to make GUIs in Rust. I picked it because it's the same library the guys at System76 use to write their COSMIC desktop, so I was interested because of that.

The grid's **Offset** fields set where the pattern's top-left cell sits relative to each candidate coordinate; they do not move the search center. This is useful when the pattern you want to match starts away from its own origin.

### GPU Acceleration

This program offers two modes of computing the pattern searches: CPU- or GPU-based. 

GPU acceleration speeds the searches nearly tenfold as compared to CPU mode _(specs and concrete tests on the next section; results depend on ur specs),_ so it is advised to check this option if you can.

Regardless, the CPU-based computation this program offers is already way, WAY faster and plenty more optimized in comparison to the competition, completely decimating it in the process _(again, see benchmarks)._

As an example, Developer-Mike's version works really well, but since it was written in Java, and as I said above the search computation logic relies on OOP, the searches are inherently _slow_. In comparison, this program is written in Rust, and offers multi-threading, parallelism, GPU acceleration, yada yada, making the search _absurdly_ fast.

A full performance comparison against the original Java implementation is available in the [Benchmarks](#benchmarks) section below.

---

## Benchmarks

Performance comparison between the original Java implementation
([v1.2.0](https://github.com/Developer-Mike/Minecraft-Bedrock-Formation-Finder-1.18/releases/tag/v1.2.0))
and this Rust port. Every command is run as a fresh process (no warm JVM) and
each row below is the median of 9 runs. `real` is wall-clock time; `user` and
`sys` are child-process CPU times. The Rust binary was compiled with
`cargo build --release`.

Passing arguments to the Rust binary runs a single headless search; launching it
with no arguments opens the GUI. For the Java comparison, put the upstream jar
and Guava on the classpath:

```bash
# Example classpath used for every Java command below.
# (The release asset is named bedrockformation-1.2.jar.)
JAVA_CP="bedrockformation-1.2.jar:guava-31.0.1-jre.jar"
```

**CPU: Ryzen 9 6900HX**
**GPU: RX 6850M XT**
**RAM: 32GB DDR4**
**Java version: OpenJDK 27.0.1.1 (Temurin)**
**rustc version: rustc 1.99.1 (58cf8f9c3 2026-10-13)**

---

### Test 1: Single loose block, floor, origin (maximum throughput)

One mid-probability block means ~50% of positions pass the filter. This measures raw candidate throughput with almost no short-circuiting.

```bash
# Java
time java -cp "$JAVA_CP" com.mike.Main 124352345 0:0 floor 0,-61,0:1

# Rust
time ./target/release/bedrockformation 124352345 0:0 floor 0,-61,0:1
```

| | `real` | `user` | `sys` |
|---|---|---|---|
| Java | 0.070 s | 0.118 s | 0.019 s |
| Rust | 0.004 s | 0.001 s | 0.008 s |

---

### Test 2: Guaranteed block, floor, origin (startup overhead)

Y=−64 is always bedrock, so every position trivially matches and the result is always the start coordinate. All measured time is process startup and initialisation.

```bash
# Java
time java -cp "$JAVA_CP" com.mike.Main 124352345 0:0 floor 0,-64,0:1

# Rust
time ./target/release/bedrockformation 124352345 0:0 floor 0,-64,0:1
```

| | `real` | `user` | `sys` |
|---|---|---|---|
| Java | 0.069 s | 0.108 s | 0.018 s |
| Rust | 0.001 s | 0.000 s | 0.001 s |

---

### Test 3: Four blocks, mixed floor probabilities, origin (realistic query)

Four blocks at different Y-levels give a combined pass rate of roughly 1-in-16. This is a typical real-world use case.

```bash
# Java
time java -cp "$JAVA_CP" com.mike.Main 124352345 0:0 floor \
  0,-63,0:1  1,-62,0:1  0,-63,1:0  -1,-61,0:1

# Rust
time ./target/release/bedrockformation 124352345 0:0 floor \
  0,-63,0:1  1,-62,0:1  0,-63,1:0  -1,-61,0:1
```

| | `real` | `user` | `sys` |
|---|---|---|---|
| Java | 0.068 s | 0.109 s | 0.018 s |
| Rust | 0.003 s | 0.001 s | 0.009 s |

---

### Test 4: Four blocks, floor, distant start (large spiral)

Same filter as test 3 but centered at X:5000 Z:5000. The match may be far from the center, exercising the spiral over many full 65 536-position chunks.

```bash
# Java
time java -cp "$JAVA_CP" com.mike.Main 987654321 5000:5000 floor \
  0,-63,0:1  1,-62,0:1  0,-63,1:0  -1,-61,0:1

# Rust
time ./target/release/bedrockformation 987654321 5000:5000 floor \
  0,-63,0:1  1,-62,0:1  0,-63,1:0  -1,-61,0:1
```

| | `real` | `user` | `sys` |
|---|---|---|---|
| Java | 0.070 s | 0.112 s | 0.017 s |
| Rust | 0.003 s | 0.000 s | 0.009 s |

---

### Test 5: Six blocks, roof, origin (tight filter)

Six roof blocks at mid-probability Y-levels give a combined pass rate of roughly 1-in-64. The most demanding filter test.

```bash
# Java
time java -cp "$JAVA_CP" com.mike.Main 112233445 0:0 roof \
  0,124,0:1  1,124,0:0  0,125,0:1  -1,124,0:1  0,124,1:0  1,125,0:1

# Rust
time ./target/release/bedrockformation 112233445 0:0 roof \
  0,124,0:1  1,124,0:0  0,125,0:1  -1,124,0:1  0,124,1:0  1,125,0:1
```

| | `real` | `user` | `sys` |
|---|---|---|---|
| Java | 0.069 s | 0.114 s | 0.020 s |
| Rust | 0.004 s | 0.001 s | 0.010 s |

---

### Test 6: Six blocks, roof, negative distant start (worst case)

Same tight filter as test 5, but centered at X:-10000 Z:-10000. Combines maximum filter difficulty with a large search space.

```bash
# Java
time java -cp "$JAVA_CP" com.mike.Main 556677889 -10000:-10000 roof \
  0,124,0:1  1,124,0:0  0,125,0:1  -1,124,0:1  0,124,1:0  1,125,0:1

# Rust
time ./target/release/bedrockformation 556677889 -10000:-10000 roof \
  0,124,0:1  1,124,0:0  0,125,0:1  -1,124,0:1  0,124,1:0  1,125,0:1
```

| | `real` | `user` | `sys` |
|---|---|---|---|
| Java | 0.069 s | 0.117 s | 0.018 s |
| Rust | 0.003 s | 0.000 s | 0.009 s |

---

### Summary

| # | Description | Java `real` | Rust `real` | Speedup |
|---|---|---|---|---|
| 1 | Single loose block, floor, origin | 0.070 s | 0.004 s | ~18× |
| 2 | Guaranteed block (startup overhead) | 0.069 s | 0.001 s | ~69× |
| 3 | Four blocks, floor, origin | 0.068 s | 0.003 s | ~23× |
| 4 | Four blocks, floor, distant start | 0.070 s | 0.003 s | ~23× |
| 5 | Six blocks, roof, origin | 0.069 s | 0.004 s | ~17× |
| 6 | Six blocks, roof, distant/negative | 0.069 s | 0.003 s | ~23× |

> **Note on JVM startup:** all times include process startup. On the machine above, JVM startup alone is roughly 50 ms and dominates every Java number because these filters match close to the search center. The Rust runs are likewise near process-startup cost, so the speedup here is mostly about startup overhead rather than raw search throughput. For searches that traverse a large spiral, the gap widens further in Rust's favour.

---

## Credits

- [Developer-Mike](https://github.com/Developer-Mike) for the original Java implementation and RNG reverse-engineering
- Rust port, bug fixes, performance work, GUI, GPU acceleration, and everything else in-between by [akai-hana](https://github.com/akai-hana) <sub>*AKA. me :-)*</sub> and commissioned by [More$!@#%](https://github.com/MoreOrgasm) <sub>sorry, not allowed to spell that one :-(</sub>
