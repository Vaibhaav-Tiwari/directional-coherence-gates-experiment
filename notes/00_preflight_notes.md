![sysctl](assets/image.png) : `sysctl` is a built in macos command that asks the OS kernel directly about your hardware, here -> the apple silicon chip i have. we need this cause floating point rounding differences depend on the exact GPU microarchitecture and the exact versioni of apple's metal gpu driver shipped with my macOS release. 

![fallback_env](assets/image-1.png) : MPS? Apple's Metal Performance Shaders. why is PYTORCH_ENABLE_MPS_FALLBACK=0 so important? -> so if pytorch hits an op that doesn't have a metal GPU implementation yet then the fallback mode copies your tensors off the GPU and runs it on the CPU and copies the answer back. which seems fine, but not for our project. usually the only downside is that the code becomes slower but in our case, CPU math rounds differently than GPU math which would inject fake numerical drift that has nothing to do with prefill vs decode so instead setting it to `0` forces a hard no instead of going in the wrong direction

`test_dtype_forward_backward` : so later in the project we will be doing two invasive things to our qwen2.5: 1. looking at activations mid-pass without rewriting HF's model code and 2. train lora weights via backprop in low precision. now before downloadings GBs of weights, we are just testing our capabilities on a tiny dummy layer:
-- `nn.Linear` = why 896? cause qwen2.5-0.5b-instruct represents every token as an 896-number vector so we are creating one qwen-sized linear projection directly on the apple gpu
-- `register_forward_hooks` = when you call `y=layer(x)` then pytorch computes `x@W.T+b`. next pytorch loops through `layer._forward_hooks` and calls each fn in that dictionary. `handle` adds `hook_fn` to that dictionary so when layer(x) finishes, pytorch passes `out` to `hook_fn` without any edits to the hf code and later we use hooks to read the residual stream at every qwen layer
-- now the backward gradients-> `loss` casts `y` to `float32` so squaring does not overflow the 16-bit range () (which simply means converting a number into a higher-capacity format before squaring it so it doesn't break the math). then `loss.backward()` runs backprop on mps.


`micro_gemv_vs_gemm_probe` : this function tests whether one linear layer gives different o/ps for prefill and decode on the same vector. it creates one nn.Linear(896, 896) layer and one random tensor `x-seq` of shape(1, 32, 896). so the gpu runs two diff metal kernels based on the tensor shape: `layer(x_seq)` has shape(1,32,896) so mps runs gemm(matrix-matrix) kernels with 2D tiles and `layer(x_single)` has shape(1,1,896) so it runs gemv(matrix-vector) and both the kernels sum up the same 896 products in different orders.

### the overall takeaway is that floating point addition does not obey (a+b)+c = a+(b+c) -> hardware rounds up after each addition. bf16 has 7 mantissa bits, fp16 has 10 bits and fp32 has 23 bits. different summation orders cause different rounding errors and change the final bits.

`main()` runs both functions on bf16, fp32 and fp16. it selects bf16 if forward, backward and hooks all pass because 7 mantissa bits gives the largest drift. if bf16 fails on MPS it selects fp16. 

![output](assets/image-2.png) : from this o/p we can infer that bf16 and fp16 linear layers accumulate internally in fp32 then round down at the end. 

16-bit inputs (bf16 / fp16)
      │
      ▼
M5 Matrix Unit accumulates dot product in FP32
(GEMM vs GEMV differs by ~1.8e-6 inside the FP32 sum)
      │
      ├──► Keep as float32  (23 mantissa bits) ──► 1.8e-6 difference survives  (95.8% diverged)
      ├──► Round to float16 (10 mantissa bits) ──► Most values snap to same bin (0.2% flip 1 ULP)
      └──► Round to bfloat16 (7 mantissa bits) ──► Coarse bins absorb 1.8e-6   (0.0% on 1 layer)

inside fp32 sum, gemm and gemv differ by about 1.8e-6. when o/p stays in fp32, 95.8% of neurons expose that tiny shift but when o/p rounds to fp16 only 0.2% of values sit near a rounding boundary and flip by 1 bit and for bf16 its 0%.
`the takeaway from this o/p is that`: one linear layer cannot be a full transformer. qwen2.5 stacks 24 layers, 168 linear projections, RMSNorm, and causal self-attention across 32 decode steps so even if linear layer barely flips bf16, attn runs a parallel prefill kernel vs. a single-query KV-cache kernel 

talking simply: ![simpler visualization](assets/image-3.png)