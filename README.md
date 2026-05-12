# LoLA 
Simplified Implementation of LoLA: Low-Rank Linear Attention with Sparse Caching

This codebase was designed to be flexibly integrated into your own hybrid models. Our implementation uses Torch, Einops, & FlashAttention as a dependencies, but this can be swapped to a torch-only implementation.

We construct the LoLA `State` which consists of the Sliding Window Cache, Sparse Cache, and Linear Attention Hidden State.
This ``nn.module`` contains an `update` function which updates the caches according to our chunk-wise update rule. We also include a forward function when the whole sequence is available and a decode function when only single tokens are available. This decoding implementation uses a bounded memory footprint in a data streaming set up.

This code can easily be changed to support various hybrid mechanisms, such as swapping linear attention for GLA, GDN, Mamba, etc. 
