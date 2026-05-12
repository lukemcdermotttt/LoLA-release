"""
Simplified Implementation of LoLA
This code was written to be flexible with other hybrid linear attention mechanisms. 
Just change 
"""

import torch, torch.nn as nn, torch.nn.functional as F
from einops import rearrange
from typing import Optional, Tuple
from flash_attn import flash_attn_func

EPS = 1e-6


class State(nn.Module):
    """
    LoLA state:
        sliding window  (K_win & V_win, length C)
        top-G KV heap   (K_top & V_top, length G)
        low rank linear attn   (H & S)  for all remaining tokens
        [optional] decoding cache (K_dec & V_dec) to hold half of the sliding window during decoding for chunkwise state updates
    """

    def __init__(self, C: int, G: int, feature_map_size: int, dtype: torch.dtype, device: torch.device):
        super().__init__()
        self.C = C  # Chunk Size
        self.G = G  # Sparse Cache / Heap Size
        self.feature_map_size = feature_map_size
        self.tokens_seen = 0


        for name in [
            "K_win",  # Cache for sliding window keys, shape [B,C,H,D]
            "V_win",  # Cache for sliding window values, shape [B,C,H,D]
            "K_top",  # Cache for top-G keys in sparse cache, shape [B,G,H,D]
            "V_top",  # Cache for top-G values in sparse cache, shape [B,G,H,D]
            "H",  # Cache for low-rank linear attention numerator, shape [B,H,F,D]. F=feature dimension for linear attention
            "S",  # Cache for low-rank linear attention denominator, shape [B,H,F]
            "K_dec",  # Optional cache to perform chunked updates during decode, shape [B,<=C,H,D]
            "V_dec",  # Optional cache to perform chunked updates during decode, shape [B,<=C,H,D]
        ]:
            self.register_buffer(name, torch.empty(0, device=device, dtype=dtype))
        
    def compute_scores(self, fk: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        # Score(fk,v) = || v - v_pred ||, where v_pred is the value predicted by the current linear attention hidden state.
        B, C, H, D = fk.shape
        v_pred = compute_linear_attention_output(fk, self.H, self.S)  # [B,C,H,D]
        return torch.norm(v - v_pred, dim=-1)  # [B,C,H]

    def update(self,
        k: torch.Tensor,  # [B,C,H,D]
        v: torch.Tensor,  # [B,C,H,D]
        feature_map=lambda x: x,  # phi(k):  [B,C,H,D] -> [B,C,H,F]
    ):  # [B,C,H]
        
        """Update sliding window + sparse cache + linear attention states with a chunk of new tokens."""
        B, C, H, D = k.shape
        assert (C <= self.C)# "C is the size of current chunk. It could be < self.C if we are at the end of prefill."

        if self.K_win.numel() == 0:  # Initialize Caches
            self.K_win, self.V_win = k, v
            self.H = torch.zeros((B, H, self.feature_map_size, D), device=k.device, dtype=k.dtype)
            self.S = torch.zeros((B, H, self.feature_map_size), device=k.device, dtype=k.dtype)
            self.K_top = torch.empty((B, 0, H, D), device=k.device, dtype=k.dtype)
            self.V_top = torch.empty((B, 0, H, D), device=k.device, dtype=k.dtype)
        else:
            self.K_win = torch.cat([self.K_win, k], dim=1)
            self.V_win = torch.cat([self.V_win, v], dim=1)

            # If we have too many tokens in the sliding window, evict to sparse cache / hidden state!
            if self.K_win.size(1) > self.C:  

                # Not using sparse caching, directly add to hidden state
                if self.G == 0: 
                    self.H, self.S = update_linear_attention_state(keys=feature_map(self.K_win[:, : -self.C]), values=self.V_win[:, : -self.C], hidden_state=self.H, normalization_state=self.S)  # Update Hidden State
                    self.K_win, self.V_win = self.K_win[:, -self.C :], self.V_win[:, -self.C :]  # Keep only the last C tokens in the sliding window

                # If theres room for all the tokens in sparse + sliding window cache, no scoring needed.
                elif self.K_win.size(1) + self.K_top.size(1) <= self.G + self.C:  
                    self.K_top = torch.cat([self.K_top, self.K_win[:, : -self.C]], dim=1)  # Evict old tokens to the sparse cache
                    self.V_top = torch.cat([self.V_top, self.V_win[:, : -self.C]], dim=1)
                    self.K_win, self.V_win = self.K_win[:, -self.C :], self.V_win[:, -self.C :]

                # Too many tokens for the sparse cache. Need to score and evict the easy-to-memorize tokens to the hidden state
                else:  
                    # Score the last half of sliding window + the whole sparse cache.
                    eligible_keys = torch.cat([self.K_top, self.K_win[:, : -self.C]], dim=1)  
                    eligible_values = torch.cat([self.V_top, self.V_win[:, : -self.C]], dim=1)

                    # Compute scores for all eligible tokens, shape [B, G+C, H]
                    scores = self.compute_scores(feature_map(eligible_keys), eligible_values)  
                    sorted_idx = scores.argsort(dim=1, descending=True)  # Sort by score, shape [B, G+C, H]
                    top_idx = sorted_idx[:, : self.G, :]  # Get top G indices for sparse cache, shape [B, G, H]
                    bot_idx = sorted_idx[:, self.G :, :]  # Get bottom C indices for hidden state, shape [B, C, H]

                    # Place high scoring in sparse cache.
                    self.K_top = torch.gather(eligible_keys,dim=1,index=top_idx.unsqueeze(-1).expand(-1, -1, -1, eligible_keys.size(-1)))  # Update sparse cache with top G tokens
                    self.V_top = torch.gather(eligible_values,dim=1,index=top_idx.unsqueeze(-1).expand(-1, -1, -1, eligible_values.size(-1)))

                    # Place low scoring in hidden state.
                    bot_keys = torch.gather(eligible_keys, dim=1, index=bot_idx.unsqueeze(-1).expand(-1, -1, -1, eligible_keys.size(-1)))  # Get bottom C tokens to add to hidden state
                    bot_values = torch.gather(eligible_values, dim=1, index=bot_idx.unsqueeze(-1).expand(-1, -1, -1, eligible_values.size(-1)))
                    self.H, self.S = update_linear_attention_state(keys=feature_map(bot_keys), values=bot_values, hidden_state=self.H, normalization_state=self.S)  # Update Hidden State

                    # Keep only the last C tokens in the sliding window
                    self.K_win = self.K_win[:, -self.C :] 
                    self.V_win = self.V_win[:, -self.C :]

                    

        self.tokens_seen += C

        

""" PREFILL / CHUNKWISE-PARALLEL FORWARD PASS """
def forward(q,k,v,state,feature_map=lambda x: x):
    # Pad the sequences, so it can be chunked.
    C = state.C
    B, L, H, D = q.shape 
    pad = (C - L % C) % C #number of padding tokens needed
    if pad:
        pad_qd = torch.zeros(B, pad, H, D, dtype=q.dtype, device=q.device)
        q, k, v = [torch.cat([t, pad_qd], 1) for t in (q, k, v)]
        L += pad
    N = L // C #Number of chunks

    q, k, v = (rearrange(t, "b (n c) h d -> n b c h d", c=C) for t in (q, k, v))
    out = torch.empty((B, L, H, D), device=q.device, dtype=q.dtype)

    for n in range(N):
        # Step 1 ---- softmax over window and sparse cache ----------------
        union_K = torch.cat([state.K_top, state.K_win, k[n]], dim=1)  # cat (B C H D) along C
        union_V = torch.cat([state.V_top, state.V_win, v[n]], dim=1)

        #TODO: Replace with your favorite softmax attention mechanism.
        #Current query chunk attends to past two chunks in sliding window + entire sparse cache.
        y_soft, softmax_lse, _ = flash_attn_func(q[n], union_K, union_V, causal=True, return_attn_probs=True)  # softmax_lse is shape [B H C]
        #For now, we need to have the denominator & numerator separate so we can interpolate with linear attention.
        Z_soft = (torch.exp(softmax_lse).transpose(1, 2).unsqueeze(-1))
        y_soft_num = y_soft * Z_soft  # B C H D

        # Step 2 ---- linear attention on others --------------------------------
        if state.H.numel() == 0:  # If we haven't evicted a token to the hidden state yet, use softmax only.
            out[:, n * C : (n + 1) * C] = y_soft
        else:
            y_lin_num, Z_lin = compute_linear_attention_output(feature_map(q[n]), state.H, state.S, return_denominator=True)
            #NOTE: If you weighting coefficients for linear vs. softmax (e.g LoLCAT's gate term), add them here!
            y = (y_soft_num + y_lin_num) / (Z_soft + Z_lin + EPS) # Combine softmax and linear attention with weighted sum. 
            out[:, n * C : (n + 1) * C] = y

        # Step 3 ---- update state -------------------------------
        if (n < N - 1) or (pad == 0):
            state.update(k[n], v[n], feature_map)
        else:
            state.update(k[n,:,:-pad], v[n,:,:-pad], feature_map)


    return out[:, : L - pad]

""" SINGLE-TOKEN DECODING """
def decode(q,k,v,state,feature_map=lambda x: x):
    assert state.tokens_seen > 0, "Can't decode if we haven't seen any tokens yet! Please run prefill first to populate the state with some tokens."
    assert q.size(1) == k.size(1) == v.size(1) == 1, "During decoding, the sequence length of q,k,v should be 1."

    state.K_win = torch.cat([state.K_win, k], dim=1)
    state.V_win = torch.cat([state.V_win, v], dim=1)
    state.tokens_seen += 1

    #attend q, note: innefficient if sparse cache / hidden state does not hold any tokens.
    union_K = torch.cat([state.K_top, state.K_win], dim=1)  # (B C+G H D)
    union_V = torch.cat([state.V_top, state.V_win], dim=1)
    
    y_soft, softmax_lse, _ = flash_attn_func(q, union_K, union_V, causal=False, return_attn_probs=True)
    Z_soft = (torch.exp(softmax_lse).transpose(1, 2).unsqueeze(-1))
    y_soft_num = y_soft * Z_soft  # B 1 H D

    y_lin_num = torch.einsum("b c h f, b h f d -> b c h d", feature_map(q), state.H)
    Z_lin = torch.einsum("b c h f, b h f -> b c h", feature_map(q), state.S).unsqueeze(-1)
    y = (y_soft_num + y_lin_num) / (Z_soft + Z_lin + EPS) # Combine softmax and linear attention with weighted sum.

    #If sliding window full, update with empty chunk to trigger eviction to sparse cache / hidden state.
    if state.K_win.size(1) >= 2*state.C:
        state.update(k[:,:0], v[:,:0], feature_map)  

    return y.to(q.dtype)


""" LINEAR ATTENTION HELPER FUNCTIONS - REPLACE WITH YOUR OWN METHOD """
# Computes the online forward pass of linear attention as y = (H @ q) / (S @ q), where H and S are the current hidden state of the linear attention numerator and denominator respectively.
# This functionality assumes causality is handled before.
def compute_linear_attention_output(queries, hidden_state, normalization_state, return_denominator=False, EPS=1e-6):
    # TODO: Change this to your efficient linear attention method. We assume queries are already passed through the feature map function.
    numerator = torch.einsum("b c h f, b h f d -> b c h d", queries, hidden_state)
    denominator = torch.einsum("b c h f, b h f -> b c h", queries, normalization_state).unsqueeze(-1)
    if return_denominator:
        return numerator, denominator
    return numerator / (denominator + EPS)


# Computes the online backward pass of linear attention, where we update the hidden state H and normalization state S with new keys and values.
def update_linear_attention_state(keys, values, hidden_state, normalization_state):
    # TODO: Change this to your efficient linear attention method. We assume keys are already passed through the feature map function.
    hidden_state = hidden_state + torch.einsum("b c h d, b c h f -> b h f d", values, keys)
    normalization_state = normalization_state + keys.sum(1)  # [B,H,F]
    return hidden_state, normalization_state


"""TEST CODE"""
if __name__ == "__main__":
    # Batch size, sequence length, num_heads, head dimension
    B, L, H, D = 2, 1024, 16, 128
    q,k,v = [torch.randn((B, L, H, D), device='cuda:0', dtype=torch.bfloat16) for _ in range(3)]

    C = 128  # Chunk Size
    G = 256  # Sparse Cache Size

    #TODO: Replace with your favorite linear attention feature map. Ensure feature_map_size is the output dimension of this.
    feature_map = lambda x: x  #Identity feature map for now (so feature_map_size=D), can be changed to Hedgehog, ReLU, etc.

    state = State(C=C, G=G, feature_map_size=D, dtype=q.dtype, device=q.device) #Initialize 3-Cache Memory Systems 
    print(state.tokens_seen, "tokens seen in state\n")

    print("Running prefill...")
    y = forward(q, k, v, state, feature_map)
    print("Output shape:", y.shape, " and ", state.tokens_seen, "tokens seen in state\n")
    

    for i in range(5):
        q,k,v = [torch.randn((B, 1, H, D), device='cuda:0', dtype=torch.bfloat16) for _ in range(3)]
        print(f"Running decode step {i+1}...")
        y = decode(q, k, v, state=state, feature_map=feature_map)
        print("Output shape:", y.shape, " and ", state.tokens_seen, "tokens seen in state\n")


