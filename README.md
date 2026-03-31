# TurboQuant: Unbiased High-Dimensional Quantization

---

This notebook implements and validates the TurboQuant algorithm, a state-of-the-art approach for quantizing Large Language Models (LLMs). Unlike standard MSE-based quantization, TurboQuant guarantees unbiased inner products, allowing massive models to run on consumer hardware without accumulating systematic errors.

Standard quantization (e.g., rounding to 4 bits) introduces a small, consistent bias in every calculation. In deep networks like LLMs, these tiny errors compound across layers, leading to significant "drift" and model degradation.

**TurboQuant** solves this using a two-stage "Bit Budget" strategy:
1. **MSE Stage** ($B-1$ bits): Minimizes local distortion using random rotation and optimized codebooks.
2. **QJL Stage** ($1$ bit): Uses a Quantized Johnson-Lindenstrauss (QJL) transform on the residual to ensure the final result is mathematically unbiased.

### Algorithm 1: TurboQuant MSE

- **Random Orthogonal Rotation ($\Pi$)**: Uses QR decomposition to "smear" sparse weights into a dense, predictable distribution.
- **Beta/Gaussian Convergence**: Demonstrates how high-dimensional vectors follow a predictable distribution after rotation.
- **Lloyd-Max Centroids**: Implements MSE-optimal codebook generation for Gaussian distributions.

### Algorithm 2: TurboQuant Product (Inner Product Optimization)

- **Residual Calculation**: Isolates the error ($r = x - \tilde{x}_{mse}$) for correction.
- **QJL Correction**: Applies a 1-bit sign-based projection to handle the "truth serum" of the calculation.
- **Unbiasedness Verification**: Proves that the Mean Error (Bias) of inner products approaches zero over multiple trials.

### Key Findings

- **Unbiasedness > Precision**: For deep models, it is better to have a slightly "noisier" result that centers at zero than a "precise" result that is consistently skewed.
- **Rotation is Mandatory**: Without the orthogonal rotation, the QJL stage cannot guarantee that errors will cancel out across all dimensions.
- **The 1-Bit Sacrifice**: Allocating exactly 1 bit to the QJL stage is the optimal way to use a fixed bit-budget for matrix multiplications.

### References

- [TurboQuant: Unbiased and Faster Quantization for LLMs (2024)](https://arxiv.org/pdf/2504.19874)
- [The benefits of random rotation in quantized vector search](https://opensearch.org/blog/the-benefits-of-random-rotation-in-quantized-vector-search/)
