# PyTorch Named Tensor Propagation Patches

This repository provides patch files for extending PyTorch Named Tensor name
propagation support.

The current patch adds name inference helper functions for convolution and
LayerNorm-related operators. It is intended to be applied on top of PyTorch
source code, rather than submitted as a direct upstream pull request.

## What This Patch Adds

The patch updates PyTorch's Named Tensor utilities in:

- `aten/src/ATen/NamedTensorUtils.h`
- `aten/src/ATen/NamedTensorUtils.cpp`

It adds helper functions for:

- convolution output name inference
- transposed convolution output name inference
- LayerNorm output name inference
- LayerNorm statistics tensor name inference

These helpers compute output dimension names from input and weight tensor names
where possible, and fall back to wildcard names when the name cannot be inferred
safely.

## Repository Layout

```text
.
├── README.md
├── LICENSE
├── docs/        # Not uploaded yet
├── examples/    # Not uploaded yet
└── patches/
    └── 0001-add-conv-layernorm-named-inference-helpers.patch
```

## Applying the Patch

From a PyTorch source checkout:

```bash
cd /path/to/pytorch
git apply /path/to/pytorch-named-tensor-patches/patches/0001-add-conv-layernorm-named-inference-helpers.patch
```

To check whether the patch can be applied cleanly without modifying files:

```bash
cd /path/to/pytorch
git apply --check /path/to/pytorch-named-tensor-patches/patches/0001-add-conv-layernorm-named-inference-helpers.patch
```

## Current Scope

This patch adds reusable name inference helpers. Depending on the target PyTorch
version and integration goal, additional operator call sites may still be needed
to invoke these helpers from convolution or LayerNorm implementations.

Support for additional operators is still under development.

## Example Use Case

Named Tensors allow dimensions to carry semantic names such as `N`, `C`, `H`,
and `W`. For example, a convolution input tensor may use names like:

```python
input = input.refine_names("N", "C", "H", "W")
weight = weight.refine_names("O", "I", "KH", "KW")
```

The added helper functions provide rules for deriving output names from such
named inputs, such as preserving the batch and spatial names from the input and
using the output-channel name from the convolution weight when available.

## Notes

- This repository contains patch files, documentation, and examples only.
- It does not include the full PyTorch source tree.
- The patch is experimental and should be reviewed and tested before use.
- Generated notebook checkpoint files such as `.ipynb_checkpoints/` should not
  be committed.

## License

The patch is derived from PyTorch source code. PyTorch is distributed under a
BSD-style license. Please keep the license and attribution requirements of
PyTorch in mind when using or redistributing this patch.
