<p align="center">
    <img alt="LLM Inference Engineering" src="https://github.com/amitshekhariitbhu/llm-inference-engineering/blob/main/assets/banner.png">
</p>

# LLM Inference Engineering

**Learn LLM Inference Engineering step by step - from KV cache, PagedAttention, and continuous batching to vLLM, SGLang, and GPUs.**

---

Prepared and maintained by the **Founder** of Outcome School: [Amit Shekhar](https://x.com/amitiitbhu)

## I teach at Outcome School

- [AI Engineering and Machine Learning](https://outcomeschool.com/program/ai-and-machine-learning)

---

**Note: This series will continue to grow as I write more blogs and create more videos on new topics. Keep learning.**

---

# Part 1: The Basics

Everything in inference optimization builds on one fact: an LLM generates text one token at a time. Let's understand that generation loop and the two phases behind it first.

---

## Autoregressive Models

In this blog, we will learn about Autoregressive Models, the family of models that generate one piece at a time by predicting the next step from the past.

We will cover the following:

* What is an Autoregressive Model?
* The Chain Rule of Probability
* The Generation Loop
* Step-by-Step Numeric Example
* Why GPT-style Models are Autoregressive
* Why Autoregressive Models Need Causal Masking
* The Connection with KV Cache
* Autoregressive vs Non-Autoregressive Generation
* Popular Autoregressive Models we should know
* Pros and Cons of Autoregressive Models
* Quick Summary

Let's get started: [Autoregressive Models](https://outcomeschool.com/blog/autoregressive-models)

---

## Prefill vs Decode: LLM Inference Optimization

In this blog, we will learn about Prefill vs Decode, the two phases of LLM inference, and how understanding them helps us optimize the speed of an LLM. We will also see how the KV cache connects the two phases and how we optimize each phase to make an LLM faster.

We will cover the following:

* What is LLM inference
* The two phases: Prefill and Decode
* Prefill explained in simple words
* Decode explained in simple words
* A diagram of the two phases and the KV cache flow
* The KV cache as the bridge between the two phases
* A step-by-step walkthrough of a few decode steps
* Prefill vs Decode comparison table
* Why this split matters: compute-bound vs memory-bound
* The key metrics: TTFT, TPOT, throughput, and end-to-end latency
* Optimization techniques mapped to each phase
* Conclusion

Let's get started: [Prefill vs Decode: LLM Inference Optimization](https://outcomeschool.com/blog/prefill-vs-decode-llm-inference-optimization)

---

## Prefill-Decode Disaggregation

In this blog, we will learn about Prefill-Decode Disaggregation, a way of running a large language model where the reading of the prompt and the writing of the answer happen on separate machines. We will also see how an LLM answers a request in two phases, what the KV Cache is, why the two phases need different things from the hardware, what goes wrong when both run on the same machine, how disaggregation solves it step by step, its advantages and disadvantages, and where it works well and where it is overkill.

We will cover the following:

* How an LLM answers a request
* What is the KV Cache?
* Prefill is compute-heavy, Decode is memory-heavy
* The problem when both run on the same GPU
* TTFT vs TPOT
* The naive approaches and their issues
* What is Prefill-Decode Disaggregation?
* How Prefill-Decode Disaggregation works
* Walkthrough of one request
* Advantages of Prefill-Decode Disaggregation
* Disadvantages of Prefill-Decode Disaggregation
* Where it works well and where it is overkill
* Co-located vs Disaggregated serving

Let's get started: [Prefill-Decode Disaggregation](https://outcomeschool.com/blog/prefill-decode-disaggregation)

---

# Part 2: Memory and Attention Optimizations

Now that we understand the generation loop, let's attack its biggest bottlenecks: repeated computation, wasted GPU memory, and the cost of attention itself.

---

## KV Cache in LLMs

In this blog, we will learn about KV Cache - where K stands for Key and V stands for Value. We will also see why it is used in Large Language Models (LLMs) to speed up text generation.

Let's get started: [KV Cache in LLMs](https://outcomeschool.com/blog/kv-cache-in-llms)

We can calculate the KV cache size of any model with our [KV Cache Calculator](https://outcomeschool.com/tools/kv-cache-calculator).

---

## KV Cache Compression

In this blog, we will learn about KV Cache Compression, the set of techniques that shrink the memory an AI model uses to remember the conversation while it is writing its reply. We will also see how an LLM writes one token at a time, what the KV Cache is and why we need it, why this cache becomes so huge, how quantization stores the same memory in fewer bits, how we can throw away the tokens that do not matter, how sharing across attention heads reduces the cache, how the cache can be squeezed into a small hidden vector, and when to use which one.

We will cover the following:

* What is an LLM and how it writes text
* What is Attention
* What is the KV Cache
* Why the KV Cache becomes huge
* What is KV Cache Compression
* Approach 1: Quantization
* Approach 2: Token Eviction
* Approach 3: Sharing Keys and Values across Heads
* Approach 4: Low-Rank Compression
* Comparison of the approaches
* When to use which one

Let's get started: [KV Cache Compression](https://outcomeschool.com/blog/kv-cache-compression)

---

## How does an LLM use GPU memory?

In this blog, we will learn about how an LLM uses GPU memory. We will also see what GPU memory is, the formula VRAM = weights + KV cache + overhead, how the weights, the KV cache, and the overhead each take up space, a complete worked-out example, and how we can reduce GPU memory usage.

We will cover the following:

* What is GPU memory (VRAM)?
* The simple formula for GPU memory usage
* What are weights and how much memory they take
* What is the KV cache and how much memory it takes?
* What is the overhead?
* A complete worked-out example
* How to reduce GPU memory usage

Let's get started: [How does an LLM use GPU memory?](https://outcomeschool.com/blog/llm-gpu-memory)

---

## How Much GPU Memory Does a 70B Model Need?

In this blog, we will learn about how much GPU memory a 70B model needs. We will also see how to calculate the memory for the weights, how the KV cache grows with the context length and the number of users, a Python calculator for the total memory, which GPUs can hold the model, and what we can do when the model does not fit.

We will cover the following:

* The three parts of the GPU memory
* Part 1: The weights
* Part 2: The KV cache
* Part 3: The extra memory
* A calculator in Python
* Which GPUs can hold a 70B model?
* What if the model does not fit?

Let's get started: [How Much GPU Memory Does a 70B Model Need?](https://outcomeschool.com/blog/gpu-memory-for-70b-model)

We can calculate the GPU memory for any other model with our [LLM GPU Memory Calculator](https://outcomeschool.com/tools/llm-gpu-memory-calculator).

---

## Paged Attention in LLMs

In this blog, we will learn about Paged Attention, a technique that solves the memory waste problem of KV Cache. It allows LLMs to serve many more users at the same time.

Let's get started: [Paged Attention in LLMs](https://outcomeschool.com/blog/paged-attention-in-llms)

---

## Decoding Flash Attention in LLMs

In this blog, we will learn about Flash Attention by decoding it piece by piece - understanding why standard attention is slow, what makes Flash Attention fast, how it uses GPU memory cleverly, and why it is used in almost every modern Large Language Model (LLM).

We will cover the following:

* A quick recap of standard attention
* Why standard attention is slow
* How GPU memory actually works (HBM vs SRAM)
* The core idea behind Flash Attention
* Tiling: breaking the work into small blocks
* Online softmax: computing softmax without the full matrix
* Recomputation in the backward pass
* Flash Attention 2
* Flash Attention 3
* Advantages and impact of Flash Attention

Let's get started: [Decoding Flash Attention in LLMs](https://outcomeschool.com/blog/decoding-flash-attention)

---

## Grouped Query Attention

In this blog, we will learn about Grouped-Query Attention (GQA) and how it differs from Multi-Head Attention (MHA).

We will cover the following:

* The Big Picture
* Quick Recap: Multi-Head Attention (MHA)
* The Problem with Multi-Head Attention
* What is Multi-Query Attention (MQA)?
* What is Grouped-Query Attention (GQA)?
* How Grouped-Query Attention Works
* GQA is a Generalization of MHA and MQA
* GQA vs MHA vs MQA
* Real-World Use Cases
* A Note on Terminology
* Uptraining: Converting MHA to GQA
* Quick Summary

Let's get started: [Grouped Query Attention](https://outcomeschool.com/blog/grouped-query-attention)

---

## How does Multi-Head Latent Attention work?

In this blog, we will learn about how Multi-Head Latent Attention works. We will also see why the KV cache becomes a big memory problem, how Multi-Query and Grouped-Query Attention tried to solve it, how MLA compresses keys and values into a small latent vector, the weight-merging trick that keeps it fast, how decoupled RoPE handles position information, and where it works well and where it has trade-offs.

We will cover the following:

* What is attention?
* What is multi-head attention?
* The problem: the KV cache becomes huge
* Earlier fixes: Multi-Query and Grouped-Query Attention
* What is Multi-Head Latent Attention?
* How does MLA work step by step?
* How much memory does MLA save?
* Merging the weights
* The position problem and decoupled RoPE
* MLA in code
* MHA vs MQA vs GQA vs MLA
* Where it works well and where it has trade-offs

Let's get started: [How does Multi-Head Latent Attention work?](https://outcomeschool.com/blog/multi-head-latent-attention-mla)

---

# Part 3: Throughput and Latency

With memory under control, the next goal is to serve more users per GPU and make every response feel faster.

---

## Continuous Batching in LLMs

In this blog, we will learn about Continuous Batching, a technique that lets LLM servers handle many more users at the same time by keeping the GPU busy at every single step of generation.

We will cover the following:

* The Big Picture
* Quick Recap: How an LLM Generates Tokens
* Why Batching Matters for LLMs
* The Old Way: Static Batching
* The Problem with Static Batching
* What is Continuous Batching?
* The Ride-Share Analogy
* How Continuous Batching Works Step by Step
* A Numeric Example
* Real Numbers and Speedup
* Benefits of Continuous Batching
* A Few Important Notes
* Quick Summary

Let's get started: [Continuous Batching in LLMs](https://outcomeschool.com/blog/continuous-batching-in-llms)

---

## Speculative Decoding

In this blog, we will learn about Speculative Decoding - what it is, why LLM generation is slow without it, how a small draft model and a big target model work together to produce tokens faster, the rejection sampling math that guarantees no quality loss, real numbers showing the 2x to 3x speedup, where it is used in production, and the trade-offs to watch out for.

We will cover the following:

* What problem does Speculative Decoding solve?
* The Big Picture
* Why is LLM generation slow?
* The core idea behind Speculative Decoding
* Step-by-step walkthrough
* The verification step
* Real numbers and speedup
* Where it is used
* Trade-offs
* Quick Summary

Let's get started: [Speculative Decoding](https://outcomeschool.com/blog/speculative-decoding)

---

## Decoding Medusa

In this blog, we will learn about Medusa, a simple way to make a language model generate text 2 to 3 times faster by giving it several extra heads that guess multiple future tokens at once.

We will cover the following:

* What is Medusa
* Why text generation is slow
* A quick recap of speculative decoding
* The problem with needing a draft model
* The big idea: many heads on one model
* How tree attention checks many guesses at once
* The math behind the speedup with small numbers
* The results
* How Medusa lives on today
* Quick Summary

Let's get started: [Decoding Medusa](https://outcomeschool.com/blog/decoding-medusa)

---

## Decoding EAGLE

In this blog, we will learn about EAGLE, a state-of-the-art way to speed up language model generation by drafting tokens at the feature level instead of the token level.

We will cover the following:

* What is EAGLE
* A quick recap of speculative decoding
* The problem with token-level drafting
* The big idea: draft at the feature level
* Resolving the uncertainty by feeding back the token
* The math behind the speedup with small numbers
* EAGLE-2 and dynamic draft trees
* How EAGLE lives on today
* Quick Summary

Let's get started: [Decoding EAGLE](https://outcomeschool.com/blog/decoding-eagle)

---

## N-gram Speculation in LLMs

In this blog, we will learn about N-gram Speculation in LLMs, a simple trick that makes a language model write its answer faster by guessing the next few words from the text it has already seen. We will also see how an LLM writes one token at a time, why that is slow, what Speculative Decoding is, what an n-gram is, how N-gram Speculation guesses the next tokens by looking up the prompt, how the model verifies those guesses without changing the final answer, and where it works well and where it fails.

We will cover the following:

* How an LLM generates text
* Why generating text is slow
* What is Speculative Decoding
* The cost of a draft model
* What is an N-gram
* What is N-gram Speculation
* N-gram Speculation step by step
* Why the output stays exactly the same
* Where it works well and where it fails
* N-gram Speculation vs Draft Model Speculative Decoding

Let's get started: [N-gram Speculation in LLMs](https://outcomeschool.com/blog/n-gram-speculation-in-llms)

---

## Multi-Token Prediction (MTP)

In this blog, we will learn about Multi-Token Prediction (MTP), a way of training an LLM to guess several upcoming tokens at each position instead of only the very next token. This gives the model a richer learning signal during training, and the extra guesses can also be used to generate text faster.

We will cover the following:

* How does a normal LLM learn?
* The problem with predicting only the next token
* What is Multi-Token Prediction?
* How does MTP work during training?
* Design 1: Parallel heads (Meta)
* Design 2: Sequential modules (DeepSeek-V3)
* How does MTP make generation faster?
* MTP in code
* Next-Token Prediction vs Multi-Token Prediction
* Where MTP works well and where it fails

Let's get started: [Multi-Token Prediction (MTP)](https://outcomeschool.com/blog/multi-token-prediction-mtp)

---

## How does Token Streaming work?

In this blog, we will learn about how Token Streaming works. We will also see why we need it, how the server and the browser talk to each other to make it happen, and where it is used in real systems like ChatGPT and Claude.

We will cover the following:

* What is token streaming
* A quick recap of how an LLM generates text
* Why we need streaming at all
* What is SSE
* How the HTTP connection stays open
* The format of a streamed message
* A full walkthrough from server to screen
* The [DONE] marker that ends the stream
* SSE vs WebSockets
* Token streaming in the real world

Let's get started: [How does Token Streaming work?](https://outcomeschool.com/blog/how-does-token-streaming-work)

---

## How does Prompt Caching work?

In this blog, we will learn about how Prompt Caching works. We will also see why we need it, how it actually works inside a large language model, and where it is used in real systems like AI assistants and agents.

We will cover the following:

* What is a prompt
* A quick recap of how an LLM reads a prompt
* What is Prompt Caching
* Why we need Prompt Caching
* The core idea behind Prompt Caching
* The exact-prefix rule
* Cache write vs cache read and TTL
* What we should put in the cache
* The benefits of Prompt Caching
* Prompt Caching in the real world

Let's get started: [How does Prompt Caching work?](https://outcomeschool.com/blog/how-does-prompt-caching-work)

---

## How do you serve a speech LLM with low latency?

In this blog, we will learn about how we serve a speech LLM with low latency. We will also see where the waiting time comes from in a voice conversation, how streaming the input and the output remove most of that waiting, how the server keeps the audio faster than real time, how it reuses the past conversation, how it handles a user who interrupts, and which trade-offs we must accept.

We will cover the following:

* What is a speech LLM?
* What does low latency mean in a voice conversation?
* Where does the waiting time come from?
* Streaming the input while the user speaks
* Detecting the end of the turn quickly
* Getting the first audio out fast
* Staying faster than real time
* Reusing the conversation with the KV cache
* Handling interruptions
* Sending the audio over the network
* The trade-offs we must accept

Let's get started: [How do you serve a speech LLM with low latency?](https://outcomeschool.com/blog/speech-llm-serving)

---

## How does speculative decoding speed up speech token generation?

In this blog, we will learn about how speculative decoding speeds up speech token generation. We will also see why speech token generation is slow, how a draft model guesses and a main model verifies, why the normal checking rule struggles with speech tokens, how a tolerance rule fixes it, how draft heads can replace a separate draft model, and where it works well and where it fails.

We will cover the following:

* What are speech tokens?
* Why is speech token generation slow?
* What is speculative decoding?
* How does speculative decoding work step by step?
* Why does the normal checking rule struggle with speech tokens?
* How does a tolerance rule fix it?
* Draft heads instead of a separate draft model
* Where it works well and where it fails

Let's get started: [How does speculative decoding speed up speech token generation?](https://outcomeschool.com/blog/speculative-decoding-for-speech-tokens)

---

# Part 4: Engines and Formats

These optimizations come together inside real serving engines and model formats. Let's see how the most important ones work.

---

## How does Model Serving work?

In this blog, we will learn about how Model Serving works. We will also see why we need it, what happens step by step when a request comes in, how batching and replicas make it fast and scalable, online serving vs batch serving, and how monitoring and versioning keep it reliable.

We will cover the following:

* What is Model Serving?
* Why we need Model Serving
* The steps inside Model Serving
* Loading the model weights into memory
* Batching requests together for the GPU
* Latency vs throughput
* Scaling with replicas and a load balancer
* Online serving vs batch serving
* Serving frameworks
* Monitoring and versioning

Let's get started: [How does Model Serving work?](https://outcomeschool.com/blog/model-serving)

---

## How does vLLM work?

In this blog, we will learn about how vLLM works. We will also see why we need it, how it manages memory so cleverly, and where it is used in the real world to serve large language models to many users at once.

We will cover the following:

* What is serving an LLM
* A quick recap of prefill, decode, and the KV cache
* The problem: the KV cache eats GPU memory
* Why naive serving wastes memory
* What is vLLM
* PagedAttention, the core idea
* How PagedAttention shares memory
* Continuous batching
* The OpenAI-compatible API server
* The benefits of vLLM
* vLLM in the real world

Let's get started: [How does vLLM work?](https://outcomeschool.com/blog/how-does-vllm-work)

---

## How Many Users Can One GPU Serve with vLLM?

In this blog, we will learn about how many users one GPU can serve with vLLM. We will also see how vLLM serves many users together, how to calculate the limit from the GPU memory, how the speed for each user puts a second limit, how to convert online users into active requests, how to measure the real number, and how to serve more users on the same GPU.

We will cover the following:

* Online users vs active requests
* How does vLLM serve many users together?
* Limit 1: The GPU memory
* Limit 2: The speed for each user
* From online users to active requests
* How to find the real number
* What happens when we cross the limit?
* How to serve more users on the same GPU

Let's get started: [How Many Users Can One GPU Serve with vLLM?](https://outcomeschool.com/blog/vllm-concurrent-users)

---

## How Do You Fix CUDA Out of Memory in vLLM?

In this blog, we will learn about how to fix CUDA out of memory in vLLM. We will also see where the GPU memory goes when vLLM runs, how to find the moment of the error from the logs, how to fix the error at each moment, what `--gpu-memory-utilization` really does, and in which order we must try the fixes.

We will cover the following:

* Where does the GPU memory go in vLLM?
* Step 1: Check who is using the GPU
* Step 2: Find when the error comes
* Case 1: The error comes while loading the model
* Case 2: The error comes while creating the KV cache
* Case 3: The error comes during the warmup
* Case 4: The error comes while serving the requests
* What does --gpu-memory-utilization really do?
* In which order must we try the fixes?

Let's get started: [How Do You Fix CUDA Out of Memory in vLLM?](https://outcomeschool.com/blog/cuda-out-of-memory-in-vllm)

---

## How to Deploy an LLM in Production?

In this blog, we will learn about how to deploy an LLM in production. We will also see how running an LLM for real users differs from running it on our laptop, how to choose between an API and self-hosting, how to calculate the GPU memory we need, how an inference server serves many users at once, and how to scale, monitor, and safely update the deployment.

We will cover the following:

* Laptop vs production
* Step 1: Choose how to get the model
* Step 2: Calculate the GPU memory
* Step 3: Run an inference server
* Step 4: Put an API layer in front
* Step 5: Scale with the traffic
* Step 6: Monitor the deployment
* Step 7: Roll out new versions safely

Let's get started: [How to Deploy an LLM in Production?](https://outcomeschool.com/blog/llm-deployment-in-production)

---

## Self-Hosted LLM vs API: When Does Self-Hosting Become Cheaper?

In this blog, we will learn about Self-Hosted LLM vs API and when self-hosting becomes cheaper. We will also see how each one charges us, how to find the number of requests where both cost the same, why an idle GPU makes the tokens expensive, how to check if one GPU can handle our traffic, and when to use which one.

We will cover the following:

* How does an API charge us?
* How does self-hosting charge us?
* The break-even point
* A calculator in Python
* The API price changes everything
* The problem of the idle GPU
* Can our GPU handle the traffic?
* Reasons other than the cost
* Self-Hosted LLM vs API
* When to use which one?

Let's get started: [Self-Hosted LLM vs API: When Does Self-Hosting Become Cheaper?](https://outcomeschool.com/blog/self-hosted-llm-vs-api)

We can calculate the monthly cost of an LLM API with our [LLM API Cost Calculator](https://outcomeschool.com/tools/llm-api-cost-calculator).

---

## How does SGLang work?

In this blog, we will learn about how SGLang works. We will also see what problem it solves, how it makes serving large language models faster, and the clever ideas that make it special.

We will cover the following:

* What is SGLang
* A quick recap of how an LLM generates text
* The problem SGLang solves
* RadixAttention: the heart of SGLang
* How RadixAttention reuses past work
* The frontend language of SGLang
* How the runtime and the frontend work together
* Continuous batching in SGLang
* Structured output and faster decoding
* A simple end-to-end picture
* More powerful features of SGLang
* How SGLang compares to vLLM

Let's get started: [How does SGLang work?](https://outcomeschool.com/blog/how-does-sglang-work)

---

## How does TensorRT-LLM work?

In this blog, we will learn about how TensorRT-LLM works, NVIDIA's own engine that squeezes the highest possible speed out of an NVIDIA GPU when it runs a large language model. We will also see what inference means, what a GPU kernel is, why a normal model run wastes a lot of the GPU's time, how TensorRT-LLM prepares the model ahead of time instead of figuring things out on the fly, how kernel fusion, quantization, the paged KV cache, in-flight batching, CUDA graphs, and speculative decoding each add speed, how one model is spread across many GPUs, and where it works well and where it fails.

We will cover the following:

* What is inference
* What is a GPU and what is a kernel
* The problem: the GPU spends its time on the wrong things
* What is TensorRT-LLM
* The big idea: prepare the model ahead of time
* The build step: from a model to an engine
* Kernel fusion
* Quantization
* Custom attention kernels
* The paged KV cache
* In-flight batching
* CUDA graphs
* Speculative decoding
* Running one model across many GPUs
* How we actually serve the model
* The PyTorch backend, the newer and easier path
* The full journey of one request
* TensorRT-LLM vs vLLM
* Where it works well and where it fails

Let's get started: [How does TensorRT-LLM work?](https://outcomeschool.com/blog/how-does-tensorrt-llm-work)

---

## How does GGUF work?

In this blog, we will learn about how GGUF works. We will also see what problem it solves, what is stored inside a GGUF file, how quantization makes big models fit on a normal laptop, and where it is used in real tools.

We will cover the following:

* What is a model and what are weights
* What is local inference
* The problem before GGUF
* What is GGUF
* What is stored inside a GGUF file
* What is quantization
* Understanding quantization names like Q4_K_M
* How GGUF loads fast with memory mapping
* Why GGUF is cross-platform and extensible
* GGUF in the real world

Let's get started: [How does GGUF work?](https://outcomeschool.com/blog/how-does-gguf-work)

---

## Q4 vs Q5 vs Q8: Which Quantization Should You Use?

In this blog, we will learn about Q4 vs Q5 vs Q8. We will also see what quantization does to a number, what the letters in a name like Q4_K_M mean, how the size, the quality, and the speed change with each level, and when to use which one.

We will cover the following:

* What is Quantization?
* What do Q4, Q5, and Q8 do to a number?
* What does Q4_K_M mean?
* The size
* The quality
* The speed
* Q4 vs Q5 vs Q8
* Which one should we use?
* How to test it on our own task

Let's get started: [Q4 vs Q5 vs Q8: Which Quantization Should You Use?](https://outcomeschool.com/blog/q4-vs-q5-vs-q8-quantization)

---

## How does Ollama work?

In this blog, we will learn about how Ollama works. We will also see what running an LLM locally means, how quantization and the GGUF format make big models fit on a laptop, how the client and server talk to each other, what happens step by step when we run a model, and how we can use Ollama from our code.

We will cover the following:

* What does running an LLM locally mean
* What is Ollama
* The big problem: models are huge
* Quantization and the GGUF file format
* The architecture: client and server
* What happens when we run a model
* How models are downloaded and stored
* How the model runs on CPU and GPU
* What is a Modelfile
* Using Ollama from code through its API
* Where it works well and where it fails

Let's get started: [How does Ollama work?](https://outcomeschool.com/blog/how-does-ollama-work)

---

# Part 5: Architecture-Level Optimizations

Beyond serving techniques, the model itself can be designed, picked, or shrunk for cheaper and faster inference.

---

## Mixture of Experts Explained

In this blog, we will learn about the Mixture of Experts (MoE) architecture - understanding what experts are, how the router picks them, why MoE makes large models faster and cheaper, and why it powers many of today's most powerful Large Language Models (LLMs).

We will cover the following:

* Why Mixture of Experts was needed
* What an "expert" really means
* The router and how it picks experts
* Where MoE sits inside a Transformer
* Sparse activation and why it saves compute
* Load balancing across experts
* Advantages and challenges of MoE
* Why MoE powers many modern LLMs

Let's get started: [Mixture of Experts Explained](https://outcomeschool.com/blog/mixture-of-experts)

We can count the total and the active parameters of an MoE model in our [Transformer Parameter Calculator](https://outcomeschool.com/tools/transformer-parameter-calculator).

---

## Small Language Models (SLMs)

In this blog, we will learn about Small Language Models (SLMs), what counts as small, why they matter, where they shine, and the trade-offs we must keep in mind.

We will cover the following:

* SLM = Small + Language Model
* What is a Language Model?
* What Counts as "Small"?
* Popular SLMs we should know
* How SLMs Stay Capable Despite Being Small
* Why SLMs Matter
* SLM vs LLM
* The Size Spectrum
* Where SLMs Shine - Use Cases
* Trade-offs of SLMs
* When to Pick an SLM
* Quick Summary

Let's get started: [Small Language Models (SLMs)](https://outcomeschool.com/blog/small-language-models-slms)

---

## LLM Routing

In this blog, we will learn about LLM Routing, why it matters, and how to send each user query to the right LLM based on cost, latency, and quality.

We will cover the following:

* The Big Picture
* What is LLM Routing
* Why we need LLM Routing
* Anatomy of an LLM Router
* Routing Strategies
* A Full Trace Example
* LLM Routing vs Mixture of Experts
* When LLM Routing is Worth It
* Common Mistakes and How to Fix Them
* Quick Summary

Let's get started: [LLM Routing](https://outcomeschool.com/blog/llm-routing)

---

## How does Knowledge Distillation work?

In this blog, we will learn about how Knowledge Distillation works. We will also see why we need it, how a small model learns from a big model, and how this lets us run powerful AI on a phone, on an edge device, and at low cost.

We will cover the following:

* What is Knowledge Distillation?
* Why we need Knowledge Distillation
* Hard labels vs soft labels
* Dark knowledge
* Temperature in the softmax
* The distillation loss
* A step-by-step training walkthrough
* Types of Knowledge Distillation
* Real examples of Knowledge Distillation
* Wrapping up Knowledge Distillation

Let's get started: [How does Knowledge Distillation work?](https://outcomeschool.com/blog/how-does-knowledge-distillation-work)

---

# Part 6: Hardware

Finally, all of this runs on hardware. Understanding how GPUs and TPUs actually work explains why every optimization above matters.

---

## How does a GPU work for Deep Learning?

In this blog, we will learn about how a GPU works for Deep Learning. We will also see why the GPU is perfect for deep learning, how they do so much math at the same time, and why companies like NVIDIA power almost all of modern AI.

We will cover the following:

* What is a GPU?
* Why is the GPU perfect for deep learning?
* CPU vs GPU
* The math professor and the thousands of students
* Why deep learning is mostly matrix multiplication
* Serial work vs parallel work
* GPU memory (VRAM) and memory bandwidth
* Why the model must fit in VRAM
* Tensor Cores and lower precision (FP16, BF16, INT8)
* CUDA and the software stack (cuDNN)
* Training vs inference on GPUs
* Multiple GPUs working together
* Why NVIDIA GPUs power modern AI

Let's get started: [How does a GPU work for Deep Learning?](https://outcomeschool.com/blog/how-does-a-gpu-work-for-deep-learning)

---

## How do CUDA Kernels work?

In this blog, we will learn about how CUDA Kernels work. We will also see why we need a GPU, what CUDA is, how one kernel runs on thousands of threads at the same time, how each thread finds its own work, what happens inside the GPU when a kernel runs, and why CUDA Kernels matter so much for AI.

We will cover the following:

* Why do we need a GPU?
* What is CUDA?
* What is a CUDA Kernel?
* Threads, Blocks, and Grids
* Host and Device
* Writing our first CUDA Kernel
* How a thread finds its own work
* What happens inside the GPU when a kernel runs
* Memory in CUDA
* Why CUDA Kernels matter for AI
* Where CUDA Kernels work well and where they fail

Let's get started: [How do CUDA Kernels work?](https://outcomeschool.com/blog/how-do-cuda-kernels-work)

---

## How does a Google TPU work?

In this blog, we will learn about how a Google TPU works. We will also see what a TPU is, why Google built it, how it is different from a CPU and a GPU, and how it makes machine learning fast.

We will cover the following:

* What is a TPU
* Why Google built the TPU
* A quick refresher: CPU and GPU
* The one operation that matters most
* The big idea: Systolic Array
* How data flows through a TPU
* The full journey of a TPU computation
* Why a TPU is so fast and power efficient
* Where TPUs are used
* Limitations of a TPU

Let's get started: [How does a Google TPU work?](https://outcomeschool.com/blog/how-does-a-google-tpu-work)

---

## How does an LPU work?

In this blog, we will learn about how an LPU works, the chip that was built for one single job, running a large language model and printing words on our screen as fast as possible. We will also see what an LPU actually is, how a language model writes text one token at a time, why memory and not math is the real bottleneck, how an LPU keeps the model right next to the compute, how the compiler plans every single cycle in advance, how hundreds of chips work together like an assembly line, and where it works well and where it fails.

We will cover the following:

* What is an LPU?
* How an LLM writes text, one token at a time
* The real bottleneck is memory, not math
* Why a GPU struggles here
* Idea 1: Keep the model on the chip
* The problem with on-chip memory
* Idea 2: Remove all the guesswork
* Idea 3: A network that never waits
* The assembly line
* What happens when we send a prompt
* Why an LPU is fast, all in one place
* Where an LPU works well
* Where an LPU does not work well
* LPU vs GPU
* When to use which one

Let's get started: [How does an LPU work?](https://outcomeschool.com/blog/how-does-an-lpu-work)

---

## More blogs and videos coming soon!

### License
```
   Copyright (C) 2026 Outcome School

   Licensed under the Apache License, Version 2.0 (the "License");
   you may not use this file except in compliance with the License.
   You may obtain a copy of the License at

       http://www.apache.org/licenses/LICENSE-2.0

   Unless required by applicable law or agreed to in writing, software
   distributed under the License is distributed on an "AS IS" BASIS,
   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
   See the License for the specific language governing permissions and
   limitations under the License.
```
