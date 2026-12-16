the `class ResidualRecorder`: qwen2.5-0.5b-instruct has 24 transformer blocks inside `model.model.layers` and each block outputs the residual stream tensor of shape [batch, seq_len, 896]
-   `register()` attaches one hook function to each of the 24 blocks.
-   `capture_next(...)` clears `self.buffers` sets which seq and token to read and sets `self.active=True`
-   inside hook_fn, `hidden` handles both tuple and tensor layer o/ps
-   `vec` grabs one 896-nunmber vector per layer
-   `stop_and_read()` sets self.active=False and stacks all 24 vectors into one tensor.

what `DynamicCache` does: to process a new token self attn needs K and V vectors of every earlier token -> recomputing K anv V for the whole history on every step wastes compute -> so `DynamicCache` stores all earlier K and V tensors in GPU memory -> and on each decode step we pass 1 new token. the model compute that token's Q,K,V, writes the new K,V into the cache and attends over the entire cache

`run_mode_a_decode(...)`: genuine autoregressive decode:
1. the model reads the full prompt at once and it stores the prompt's attn memory in a cache and predicts the 1st new token
2. next a loop runs for 31 times and on each step we feed only one new token into the model 
3. passing one token forces the GPU to use its single token math kernel, gemv. we also use rope to pass the token's pos number in the sentence
4. on the final token our hooks sabe the hidden numbes from all 24 layers and model also predicts the next token 
5. we return the full token list (prompt plus generated token) so mode B can read the exact saem text 

`run_mode_b_prefill(...)`: exact-text parallel prefill: ![steps](assets/image-5.png)

`run_batched_prefill_slot0(...)`: ![steps](assets/image-6.png)

`evaluate_pair(...)`: ![steps](assets/image-7.png)

and then `main` runs the pipeline and check for bugs 