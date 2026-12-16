### why this file was created 
we knew our first probe was overfitting with only 300 training vectors in an 896 dims space. so we created this file to seperate out 2 possibilites: either a clean linear direction existed and only needed more data or the numerical drift pointed in a different direction for every prompt.

### what it proved
by recording all 31 decoded tokens per prompt (9300 training vectors total) `02b` showed low coherence, chance accuracy on both Fisher LDA and a 2-layer MLP
That proved that the drifts is real but input-dependent and buried under ~100x larger text-meaning activations; so passive probes on a frozen model cannot read it and we must move to trainable lora adapter to cancel the text noise and amplify the drift into one clean direction

low directional coherence here mean - ![alt text](assets/image-8.png)

what is Fisher LDA? ![alt text](assets/image-9.png)

why we tested a 2-layer mlp? ![alt text](assets/image-10.png)

