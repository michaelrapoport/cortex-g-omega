![cortex-g-omega banner](assets/banner.png)

# cortex-g-omega

**Relativistic asynchronous mesh for Hyperdimensional Computing and geometric difference propagation.**

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache%202.0-green.svg?style=flat-square)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.9%2B-3776ab?style=flat-square&logo=python&logoColor=white)](requirements.txt)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c?style=flat-square&logo=pytorch&logoColor=white)](requirements.txt)
[![Sponsor](https://img.shields.io/badge/Sponsor-Michael%20Rapoport-ea4aaa?style=flat-square&logo=githubsponsors)](https://github.com/sponsors/michaelrapoport)

Cortex-G Omega is a neuromorphic Python kernel built on Hyperdimensional Computing (Vector Symbolic Architectures). Instead of running synchronous global matrix multiplications across every neuron at every timestep, nodes store 10,000-bit binary hypervectors, suppress predictable signals via Hamming-distance surprise gating, and propagate state changes asynchronously across a plastic graph.

## What Makes It Different

- **Difference-First Asynchronous Propagation:** `CortexOmega.propagate()` computes Hamming distance against a node's belief state and suppresses updates below an adaptive threshold, firing downstream spikes only on novel surprise.
- **Packed Binary Hypervector Algebra:** `HDC_Algebra` implements XOR binding, majority-rule bundling, and similarity over 10,000-bit spaces using PyTorch `int64` bit-packed tensors.
- **Liquid Topology & Local Time Dilation:** `TopologyManager` dynamically rewrites synapses via Hebbian potentiation, pruning, and path wormholing while nodes scale local clocks (`local_clocks`) based on surprise entropy.

## Key Capabilities

- **Core Algebra (`src/cortex_g/algebra.py`):** Bind, bundle, and normalized Hamming similarity primitives for binary hypervectors.
- **Cognitive Kernel (`src/cortex_g/kernel.py`):** Surprise noise gate, homeostatic threshold adaptation, and local clock dilation.
- **Plastic Graph (`src/cortex_g/topology.py`):** Directed cyclic synapse map with runtime structural plasticity.
- **Event Scheduler (`src/cortex_g/engine.py`):** Priority-queue `SimulationEngine` for asynchronous event injection and execution.

## Tech Stack

- **Language:** Python 3.9+
- **Tensor & Compute:** PyTorch (`>=2.0.0`), NumPy (`>=1.21.0`), `tqdm` (`>=4.65.0`)

## Quick Start

```bash
git clone https://github.com/michaelrapoport/cortex-g-omega.git
cd cortex-g-omega
pip install -r requirements.txt
python examples/simple_simulation.py
```

Minimal Python usage:

```python
import torch
from cortex_g.kernel import CortexOmega
from cortex_g.engine import SimulationEngine

kernel = CortexOmega(node_capacity=10000)
sim = SimulationEngine(kernel)
thought_vector = torch.randint(0, 2, (156,), dtype=torch.int64)
sim.inject_event(target_node=0, vector=thought_vector)
sim.run(max_duration=50.0)
```

## Support

- **GitHub Sponsors:** https://github.com/sponsors/michaelrapoport
- **Buy Me a Coffee:** https://www.buymeacoffee.com/michaelrapoport
- **Ko-fi:** https://ko-fi.com/michaelrapoport
- **Crypto:**
  - **USDT:** `TRcCpEQnsUTQWg4axgpqmEkkh99uSP8rdC`
  - **FARTCOIN:** `CEA4ngqYSPNMSK381StNp13g6bioNCHBgATJzQYZNAAa`
  - **USDC:** `CEA4ngqYSPNMSK381StNp13g6bioNCHBgATJzQYZNAAa`
  - **ETC:** `0xdfd9ACEF59E0A7ed2F9911BdEEe59301Fae5e79c`

## Author & License

- **Author:** **Michael Rapoport** — michaelrapoport@gmail.com · https://github.com/michaelrapoport
- **License:** Apache License 2.0 — see [LICENSE](LICENSE) for details.
