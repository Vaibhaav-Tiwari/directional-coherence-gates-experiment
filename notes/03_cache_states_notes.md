if we update layers 0 to 5, their weights change and erase the raw GPU rounding fingerprint, so in this phase we freeze layers 0...5 permanently. training will take hundreds of steps over the 400 prompts and running 32 slow token-by-token decode steps through layers 0 to 5 on every training step will waste hours and the frozen layers 0...5 o/p the exact same numbers every single time. so this step runs those layers once and saves their o/p to disk and will let training start directly from Layer 6

#### but then why Layers 6...23 stays fast during training?
during caching we run mode A's slow 32 step token by token loop onceand that loop glues all 32 steps into one full seq tensor H_dec of shape [1, P+31, 896] at Layer 5. so Layer 6...23 do not run the slow loop process during training and run in one fast parallel pass

`SingleLayerFullSeqRecorder`: it hooks only layer 5, and saves every token vector in the sentence in bf16 on cpu ram
we are feeding the saved tensor into layer 6 and it will run self attn which means that the last token will look back at every earlier token in the sentence. 

`collect_prompt_pair`: for each prompt this fn builds one complete training example:
1. mode A prompt pass -> feeds the P prompt tokens through Layers 0..5 and saves [P, 896]
2. mode A decode loop; t=1...31 -> generates 31 tokens one by one and each step gives one [1, 896] vector. clubbing step A and B together builds H_dec of shape [P+31, 896]. 
3. generate 24 more tokens -> after token 31, mode A keeps generating 24 more normal tokens and saves only their token IDs. we do this for the next stage to split the behaviour between decode and prefill
4. mode B parallel pass ->feeds the exactly same P+31 tokens all at once and saves H_pre 


### why we cache train and val but not test? ![alt text](assets/image-11.png)
so train is straight forward cause it trains stage 1 and stage 2 lora weights
for val it checks if the detector works on unseen prompts during training
but for test-> caching Layers 6...23 as parallel gemm during training. mode A runs layers 6...23 as a single token gemv. so we keep 100 test prompts untouched so our final check runs live end to end with 0 caching and proves the works in real decoding 
![alt text](assets/image-12.png)