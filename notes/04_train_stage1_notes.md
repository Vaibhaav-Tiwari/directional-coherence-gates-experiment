so right now two vectors enter Layer 6: H_dec (decode) and H_pre (prefill) and they represent the same words so 99% of their numbers are identical. only 1% differs and that 1% points in different direction for every prompt 
before epoch 1 starts this is the setup ![alt text](assets/image-13.png)
why are we casting lora to fp32? so base qwen sits in bf16 which only has 7 bits of precision and tiny adamW weight updates round straight to 0 in bf16 so keeping small lora matrices in fp32 lets them actually learn 

`precompute_base_references`:so before training starts the script turns lora off and pushes every cached pair through the untouched base model once and it records two ground truth answers on cpu ram: `base_norm` for how long Layer 15 vector is ||h_base|| and `base_logits` for the exact next-token probabilities normal qwen o/ps at Layer 2. plus it also averages h_pre - h_dec across all training prompts to initialize `w`

inside one training step `stage1_pair_loss` we have 3 loss terms pull on Layers 6-15 at the same time: L_probe, L_norm, L_KL. 
1. L_probe: creates the signal; it wants to put decode mode A near 0 and prefill mode B at +4 or higher on the ruler `w`; it works this in the manner that if the gap `prefill - decode` is smaller than 4? then penalty, if prefill below +4 then penalty and if decode drift outside [-.25, +.25] then penalty. it forces layers 6-15 to ignore the words which are identical and pull the tiny 1% gpu rounding difference apart into clean zones of 0 and +4
2. `loss_norm`: it wants to keep the layer 15 from getting longer than usual. without this rule lora takes a shortcut and instead of detecting 1% drift it just multiplies every activation by 5* to force the score past +4 ![alt text](assets/image-14.png)
3. `loss_kl`: this is to make sure that qwen still predicts the exact same words as the original base model ![alt text](assets/image-15.png)

for optimizer and re-normalizing `w`; right after adamW updates `w`, we divide `w` by its length to force ||w||=1.0 otherwise `w` would cheat the 4.0 margin by just stretching its length to 100 

![alt text](assets/image-16.png)