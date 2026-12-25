
<div align="center">
<h1>AI Papers</h1>

<p>A curated collection of AI research papers worth reading, with a one-line takeaway and key figures for each.</p>

<p><a href="docs/index.html"><b>Study companion:</b> How LLMs Actually Get Fast: inference from first principles with annotated diagrams, plus the rest of the collection’s categories (model methods, data, speech, vision, prompting, engineering)</a></p>

[![Papers](https://img.shields.io/badge/papers-53-2f6feb?style=flat)](#contents)
[![arXiv](https://img.shields.io/badge/source-arXiv-B31B1B?logo=arxiv&logoColor=white)](https://arxiv.org)
[![Stars](https://img.shields.io/github/stars/d1pankarmedhi/ai-papers?style=flat&logo=github&label=stars)](https://github.com/d1pankarmedhi/ai-papers/stargazers)
[![Last commit](https://img.shields.io/github/last-commit/d1pankarmedhi/ai-papers?style=flat)](https://github.com/d1pankarmedhi/ai-papers/commits/main)
[![PRs welcome](https://img.shields.io/badge/PRs-welcome-brightgreen?style=flat)](#contributing)

</div>

## Contents

- [Data and Evaluation](#data-and-evaluation)
- [LLM](#llm)
  - [Embedding](#embedding)
  - [Reinforcement Learning](#reinforcement-learning)
  - [Security](#security)
  - [Recursion](#recursion)
  - [Diffusion Transformer](#diffusion-transformer)
- [Speech and Audio AI](#speech-and-audio-ai)
  - [Speech to Text](#speech-to-text)
  - [Text to Speech](#text-to-speech)
- [Vision](#vision)
  - [OCR](#ocr)
  - [Image Enhancement](#image-enhancement)
  - [Image Generation](#image-generation)
- [Optimization](#optimization)
  - [Prompt Engineering](#prompt-engineering)
  - [Flash Attention](#flash-attention)
- [Inference Engines](#inference-engines)
- [AI&ML Engineering](#aiml-engineering)
- [Contributing](#contributing)

## Data and Evaluation

- Shanmugam, Divya, et al. "**Evaluating multiple models using labeled and unlabeled data.**" arXiv:2501.11866 (2025). [Paper](https://arxiv.org/abs/2501.11866)

  > Introduces Semi-Supervised Model Evaluation (SSME), which evaluates ML classifiers
  > using both labeled and unlabeled data, reducing estimation error by over 5.1x.

  <details>
  <summary>Figures</summary>

  <table>
    <tbody>
      <tr>
        <td> <img width="700" alt="SSME evaluation overview" src="https://github.com/user-attachments/assets/c7f58f68-5e56-4851-8ecd-fcd0ae8aad58" /></td>
      </tr>
    </tbody>
  </table>

  </details>

- Liu, Yang, et al. "**Datasets for large language models: A comprehensive survey.**" arXiv:2402.18041 (2024). [Paper](https://arxiv.org/abs/2402.18041)

  > Surveys the different datasets used for training large language models.

## LLM

### Embedding

- Su, Jianlin, et al. "**RoFormer: Enhanced transformer with rotary position embedding.**" Neurocomputing 568 (2024): 127063. [Paper](https://arxiv.org/abs/2104.09864)

  > Introduces Rotary Positional Embedding (RoPE) for encoding positional
  > information in Transformer-based language models.

  <details>
  <summary>Figures</summary>

  <table>
    <tbody>
      <tr>
        <td> <img width="500" alt="RoPE architecture" src="https://github.com/user-attachments/assets/907ec402-0f69-460a-8a29-09c8524cdd64" /></td>
        <td> <img width="450" alt="RoPE rotation matrix" src="https://github.com/user-attachments/assets/1683b5c8-0f8f-4f1d-823e-2c794593a773" /></td>
      </tr>
    </tbody>
  </table>

  </details>

### Reinforcement Learning

- Khatri, Devvrit, et al. "**The Art of Scaling Reinforcement Learning Compute for LLMs.**" arXiv:2510.13786 (2025). [Paper](https://arxiv.org/abs/2510.13786)

  > Introduces ScaleRL, a framework for analyzing and scaling RL compute for LLMs,
  > studying design choices across a large-scale training run.

### Security

- Souly, Alexandra, et al. "**Poisoning Attacks on LLMs Require a Near-constant Number of Poison Samples.**" arXiv:2510.07192 (2025). [Paper](https://arxiv.org/abs/2510.07192) · [Blog](https://www.anthropic.com/research/small-samples-poison)

  > Shows LLMs can be poisoned with a near-constant ~250 documents, regardless of
  > model size (600M to 13B).

  <details>
  <summary>Figures</summary>

  <table>
    <tbody>
      <tr>
        <td> <img width="500" alt="Poisoning attack results" src="https://github.com/user-attachments/assets/618a8272-d4de-4aa0-88a8-3be790c92e52" /></td>
        <td> <img width="500" alt="Poison sample scaling" src="https://github.com/user-attachments/assets/721b059f-6409-46aa-9182-44d700695523" /></td>
      </tr>
    </tbody>
  </table>

  </details>

### Recursion

- Jolicoeur-Martineau, Alexia. "**Less is More: Recursive Reasoning with Tiny Networks.**" arXiv:2510.04871 (2025). [Paper](https://arxiv.org/abs/2510.04871)

  > Introduces TRM, a 7M-parameter Tiny Recursion Model that uses recursive
  > reasoning and outperforms HRM on generalization.

  <details>
  <summary>Figures</summary>

  <table>
    <tbody>
      <tr>
        <td> <img width="100" alt="TRM architecture" src="https://github.com/user-attachments/assets/81e8688a-9762-4d0f-b0d2-7e8b433fecba" /></td>
        <td> <img width="300" alt="TRM recursion diagram" src="https://github.com/user-attachments/assets/b3962712-e3ec-4828-a748-f9dfe0dfb45a" /></td>
        <td> <img width="250" alt="TRM benchmark comparison" src="https://github.com/user-attachments/assets/835959ae-2be8-44b6-84cd-ff67bcf64877" /></td>
      </tr>
    </tbody>
  </table>

  </details>

### Diffusion Transformer

- Nie, Shen, et al. "**Large language diffusion models.**" arXiv:2502.09992 (2025). [Paper](https://arxiv.org/abs/2502.09992)

  > Presents LLaDA, a diffusion model trained for language modelling that competes
  > with autoregressive language models.

  <details>
  <summary>Figures</summary>

  <table>
    <tbody>
      <tr>
        <td> <img width="300" height="364" alt="LLaDA scaling" src="https://github.com/user-attachments/assets/ef501f29-97c3-4309-b82b-539fc85fc5cc" /></td>
        <td> <img width="850" height="276" alt="LLaDA results" src="https://github.com/user-attachments/assets/afede1ba-3574-4ea3-a7b3-e72641666208" /></td>
      </tr>
    </tbody>
  </table>

  </details>

## Speech and Audio AI

### Speech to Text

- Wei, Kun, et al. "**Conversational speech recognition by learning audio-textual cross-modal contextual representation.**" IEEE/ACM Transactions on Audio, Speech, and Language Processing 32 (2024): 2432-2444. [Paper](https://arxiv.org/abs/2310.14278)

  > Describes the limitations and challenges of ASR in conversational systems and
  > presents a novel ASR system based on an attention-based Conformer and a Conditional VAE.

  <details>
  <summary>Figures</summary>

  <table>
    <tbody>
      <tr>
        <td> <img width="300" alt="Cross-modal contextual architecture" src="https://github.com/user-attachments/assets/39d97b9a-215b-403d-a42d-f3e41e981073" /></td>
        <td> <img width="600" alt="Conformer-CVAE model" src="https://github.com/user-attachments/assets/da6bc287-e747-4b6d-adc1-123c0ed00339" /></td>
      </tr>
    </tbody>
  </table>

  </details>

- Nozaki, Jumon, and Tatsuya Komatsu. "**Relaxing the conditional independence assumption of CTC-based ASR by conditioning on intermediate predictions.**" Interspeech, arXiv:2104.02724 (2021). [Paper](https://www.isca-archive.org/interspeech_2021/nozaki21_interspeech.pdf)

  > CTC-based ASR suffers from the "conditional independence assumption", which hurts
  > accuracy; this paper conditions on intermediate predictions to relax it.

  <details>
  <summary>Figures</summary>

  <table>
    <tbody>
      <tr>
        <td> <img width="900" alt="Intermediate prediction CTC diagram" src="https://github.com/user-attachments/assets/78410117-fec3-47aa-9956-c23cbb1a8d67" /></td>
        <td> <img width="300" alt="CTC conditioning results" src="https://github.com/user-attachments/assets/a0ef47ed-ab77-43dc-a6cc-b8755bbfaf8e" /></td>
      </tr>
    </tbody>
  </table>

  </details>

- Watanabe, Shinji, et al. "**Hybrid CTC/attention architecture for end-to-end speech recognition.**" IEEE Journal of Selected Topics in Signal Processing 11.8 (2017): 1240-1253. [Paper](https://merl.com/publications/docs/TR2017-190.pdf)

  > Discusses CTC and Transformer-based ASR architectures and proposes a hybrid
  > CTC/attention end-to-end ASR system for better accuracy and performance.

### Text to Speech

- Tan, Xu, et al. "**A survey on neural speech synthesis.**" arXiv:2106.15561 (2021). [Paper](https://arxiv.org/abs/2106.15561)

  > Covers the history of text-to-speech and speech synthesis, focusing mostly on
  > neural-network-based TTS.

- Ren, Yi, et al. "**FastSpeech 2: Fast and high-quality end-to-end text to speech.**" arXiv:2006.04558 (2020). [Paper](https://arxiv.org/abs/2006.04558)

  > Discusses the rapid progress of TTS and the limitations of autoregressive models,
  > presenting non-autoregressive TTS as a solution.

## Vision

### OCR

- Cui, Cheng, et al. "**PaddleOCR-VL: Boosting Multilingual Document Parsing via a 0.9B Ultra-Compact Vision-Language Model.**" arXiv:2510.14528 (2025). [Paper](https://arxiv.org/abs/2510.14528)

  > Introduces PaddleOCR-VL, a high-performance, resource-efficient document parsing
  > solution built on a compact vision-language model.

  <details>
  <summary>Figures</summary>

  <table>
    <tbody>
      <tr>
        <td> <img width="600" alt="PaddleOCR-VL architecture" src="https://github.com/user-attachments/assets/cffda414-fca3-4972-9669-455eacc0a892" /></td>
        <td> <img width="200" alt="PaddleOCR-VL results" src="https://github.com/user-attachments/assets/64f1b9e5-e3a3-4796-a3b2-2d12c2d21617" /></td>
      </tr>
    </tbody>
  </table>

  </details>

- Cui, Cheng, et al. "**PaddleOCR 3.0 Technical Report.**" arXiv:2507.05595 (2025). [Paper](https://arxiv.org/abs/2507.05595)

  > Introduces PaddleOCR 3.0, an Apache-licensed open-source toolkit for OCR and
  > document parsing.

### Image Enhancement

- Liu, Fangxue, and Lei Fan. "**A review of advancements in low-light image enhancement using deep learning.**" arXiv:2505.05759 (2025). [Paper](https://arxiv.org/abs/2505.05759)

  > Discusses low-light conditions in computer-vision tasks, the limitations of
  > hardware-based methods, and deep-learning approaches to address them.

- Liang, Jingyun, et al. "**SwinIR: Image restoration using swin transformer.**" ICCV, 2021. [Paper](https://arxiv.org/abs/2108.10257)

  > Presents SwinIR for image restoration based on Swin Transformer, achieving SOTA
  > performance on restoration, denoising and compression tasks.

- Wang, Zhihao, Jian Chen, and Steven CH Hoi. "**Deep learning for image super-resolution: A survey.**" IEEE TPAMI 43.10 (2020): 3365-3387. [Paper](https://arxiv.org/abs/1902.06068)

  > Surveys recent developments in image super-resolution with deep learning.

- Yang, Fuzhi, et al. "**Learning texture transformer network for image super-resolution.**" CVPR, 2020. [Paper](https://arxiv.org/abs/2006.04139)

  > Describes limitations of existing approaches and presents the Texture Transformer
  > Network (TTSR) for image super-resolution.

- Ledig, Christian, et al. "**Photo-realistic single image super-resolution using a generative adversarial network.**" CVPR, 2017. [Paper](https://arxiv.org/abs/1609.04802)

  > Presents SRGAN, capable of inferring photo-realistic images for 4x upscaling,
  > and proposes a perceptual loss function.

- Dong, Chao, Chen Change Loy, and Xiaoou Tang. "**Accelerating the super-resolution convolutional neural network.**" ECCV, 2016. [Paper](https://arxiv.org/abs/1608.00367)

  > Accelerates SRCNN by introducing a deconvolution layer at the end of the
  > network, achieving more than 40x speedup.

- Dong, Chao, et al. "**Image super-resolution using deep convolutional networks.**" IEEE TPAMI 38.2 (2015): 295-307. [Paper](https://arxiv.org/abs/1501.00092)

  > Presents a deep-learning method for single-image super-resolution called the
  > Super-Resolution Convolutional Neural Network (SRCNN).

### Image Generation

- Peebles, William, and Saining Xie. "**Scalable diffusion models with transformers.**" ICCV, 2023. [Paper](https://arxiv.org/abs/2212.09748)

  > Introduces diffusion models based on Transformer architectures, replacing the
  > UNet with a Transformer that operates on latent patches.

  <details>
  <summary>Figures</summary>

  <table>
    <tbody>
      <tr>
        <td> <img width="400" alt="Diffusion transformer architecture" src="https://github.com/user-attachments/assets/e44389b8-f8a0-4109-8d6d-94b134733ee6" /></td>
        <td> <img width="400" alt="DiT results" src="https://github.com/user-attachments/assets/45113673-e82b-4ed8-81bd-fa6e38034b95" /></td>
      </tr>
    </tbody>
  </table>

  </details>

- Zhang, Lvmin, Anyi Rao, and Maneesh Agrawala. "**Adding conditional control to text-to-image diffusion models.**" ICCV, 2023. [Paper](https://arxiv.org/abs/2302.05543)

  > Presents ControlNet, a neural network architecture for controlling text-to-image
  > models, introducing "zero convolution" to connect a trainable copy to the locked original model.

  <details>
  <summary>Figures</summary>

  <table>
    <tbody>
      <tr>
        <td> <img width="200" alt="ControlNet architecture" src="https://github.com/user-attachments/assets/8d56ba59-5b67-4580-9e06-ddf1314bbfa4" /></td>
        <td> <img width="250" alt="Zero convolution" src="https://github.com/user-attachments/assets/8d8ce4c2-744a-4aff-8ad3-2d3aeca822a7" /></td>
        <td> <img width="500" alt="ControlNet results" src="https://github.com/user-attachments/assets/d8192c53-3b1b-44f0-8a0a-26eb8e4c8204" /></td>
      </tr>
    </tbody>
  </table>

  </details>

- Ramesh, Aditya, et al. "**Hierarchical text-conditional image generation with CLIP latents.**" arXiv:2204.06125 (2022). [Paper](https://arxiv.org/abs/2204.06125)

  > Introduces a two-stage model for generating images: the first stage generates
  > CLIP image embeddings, and the second stage generates an image from them.

  <details>
  <summary>Figures</summary>

  <table>
    <tbody>
      <tr>
        <td> <img width="500" alt="DALL-E 2 two-stage overview" src="https://github.com/user-attachments/assets/05b2d7d5-35a8-4749-865d-779c709b3c35" /></td>
        <td> <img width="350" alt="CLIP latent generation" src="https://github.com/user-attachments/assets/8851777b-bceb-4bc0-93ae-01fd71e7b8ea" /></td>
      </tr>
    </tbody>
  </table>

  </details>

## Optimization

### Prompt Engineering

- Zhang, Jiayi, et al. "**Verbalized Sampling: How to Mitigate Mode Collapse and Unlock LLM Diversity.**" arXiv:2510.01171 (2025). [Paper](https://arxiv.org/abs/2510.01171)

  > Introduces Verbalized Sampling, which verbalizes a probability distribution over a
  > set of responses, e.g. "Generate 5 responses with their corresponding probabilities,
  > sampled from the full distribution:".

  <details>
  <summary>Figures</summary>

  <table>
    <tbody>
      <tr>
        <td> <img width="500" alt="Verbalized sampling overview" src="https://github.com/user-attachments/assets/6cdf1921-87b3-46bc-8650-f89b63579cb4" /></td>
        <td> <img width="450" alt="Diversity results" src="https://github.com/user-attachments/assets/5d4decce-bbe8-4c04-97f7-78593a30480f" /></td>
      </tr>
    </tbody>
  </table>

  </details>

### Flash Attention

- Dao, Tri, et al. "**FlashAttention: Fast and memory-efficient exact attention with IO-awareness.**" NeurIPS 35 (2022): 16344-16359. [Paper](https://papers.nips.cc/paper_files/paper/2022/file/67d57c32e20fd0a7a302cb81d36e40d5-Paper-Conference.pdf)

  > Introduces FlashAttention, an algorithm that reduces the number of memory
  > read/write operations between GPU HBM and SRAM.

  <details>
  <summary>Figures</summary>

  <table>
    <tbody>
      <tr>
        <td> <img width="500" alt="FlashAttention tiling" src="https://github.com/user-attachments/assets/f53b9a98-0443-4283-9054-6d6754f9b76a" /></td>
        <td> <img width="500" alt="Memory hierarchy" src="https://github.com/user-attachments/assets/66f0b74e-1805-4137-aa08-3665cccab9e2" /></td>
      </tr>
    </tbody>
  </table>

  </details>

- Shah, Jay, et al. "**FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision.**" arXiv:2407.08608 (2024). [Paper](https://arxiv.org/abs/2407.08608)

  > Attention kernel for Hopper GPUs that overlaps matmul and softmax via
  > asynchronous execution (TMA, WGMMA) and FP8, reaching higher GPU utilization.

## Inference Engines

Serving systems and the techniques that make LLM inference fast. Jump to an engine, or read the survey at the end of this section first.

| Engine | Reference |
| --- | --- |
| **vLLM** | [PagedAttention (SOSP'23)](https://arxiv.org/abs/2309.06180) · [repo](https://github.com/vllm-project/vllm) |
| **SGLang** | [SGLang (NeurIPS'24)](https://arxiv.org/abs/2312.07104) · [repo](https://github.com/sgl-project/sglang) |
| **TensorRT-LLM** | No paper: [docs](https://nvidia.github.io/TensorRT-LLM/) · [NVIDIA blog](https://developer.nvidia.com/blog/nvidia-tensorrt-llm-supercharges-large-language-model-inference-on-nvidia-h100-gpus/) · [repo](https://github.com/NVIDIA/TensorRT-LLM) |
| **TGI** | No paper: [repo](https://github.com/huggingface/text-generation-inference) |
| **LMDeploy** | No paper: [repo](https://github.com/InternLM/lmdeploy) |
| **llama.cpp** | No paper: [repo](https://github.com/ggml-org/llama.cpp) |
| **FlashInfer** | [FlashInfer (2025)](https://arxiv.org/abs/2501.01005) · [repo](https://github.com/flashinfer-ai/flashinfer) |
| **Orca** | [Orca (OSDI'22)](https://www.usenix.org/system/files/osdi22-yu.pdf) |

- Yu, Gyeong-In, et al. "**Orca: A Distributed Serving System for Transformer-Based Generative Models.**" OSDI, 2022. [Paper](https://www.usenix.org/system/files/osdi22-yu.pdf)

  > Introduces iteration-level scheduling (continuous batching) and selective
  > batching, so requests can enter and leave the batch, raising GPU utilization.

- Frantar, Elias, et al. "**GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers.**" arXiv:2210.17323 (2022). [Paper](https://arxiv.org/abs/2210.17323)

  > One-shot post-training quantization that rounds weights column-by-column using
  > second-order information, compressing GPT models to 3-4 bits with little accuracy loss.

- Pope, Reiner, et al. "**Efficiently Scaling Transformer Inference.**" arXiv:2211.05102 (2022). [Paper](https://arxiv.org/abs/2211.05102)

  > Studies how to partition large transformer inference across accelerators,
  > analyzing the tradeoff between latency and throughput for decoding and long-context workloads.

- Xiao, Guangxuan, et al. "**SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models.**" arXiv:2211.10438 (2022). [Paper](https://arxiv.org/abs/2211.10438)

  > Post-training quantization that migrates activation outliers into weights,
  > enabling accurate INT8 (W8A8) inference for LLMs.

- Leviathan, Yaniv, et al. "**Fast Inference from Transformers via Speculative Decoding.**" arXiv:2211.17192 (2022). [Paper](https://arxiv.org/abs/2211.17192)

  > Introduces speculative decoding: a small draft model proposes tokens that the
  > large model verifies in parallel, giving exact sampling with 2-3x speedup.

- Chen, Charlie, et al. "**Accelerating Large Language Model Decoding with Speculative Sampling.**" arXiv:2302.01318 (2023). [Paper](https://arxiv.org/abs/2302.01318)

  > A contemporaneous speculative sampling method that drafts and verifies tokens
  > in parallel, speeding up decoding without changing the output distribution.

- Li, Zhuohan, et al. "**AlpaServe: Statistical Multiplexing with Model Parallelism for Deep Learning Serving.**" arXiv:2302.11665 (2023). [Paper](https://arxiv.org/abs/2302.11665)

  > Combines intra-operator model parallelism with statistical multiplexing across
  > many models to meet latency SLOs without over-provisioning GPUs.

- Sheng, Ying, et al. "**FlexGen: High-Throughput Generative Inference of Large Language Models with a Single GPU.**" arXiv:2303.06865 (2023). [Paper](https://arxiv.org/abs/2303.06865)

  > High-throughput inference on a single GPU by offloading weights and KV cache
  > to CPU/disk, with a linear-programming scheduler choosing I/O patterns.

- Lin, Ji, et al. "**AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration.**" arXiv:2306.00978 (2023). [Paper](https://arxiv.org/abs/2306.00978)

  > Protects the ~1% of salient weights by scaling them from activation magnitudes,
  > giving 4-bit weight-only quantization with low serving latency.

- Kwon, Woosuk, et al. "**Efficient Memory Management for Large Language Model Serving with PagedAttention.**" SOSP, 2023. [Paper](https://arxiv.org/abs/2309.06180)

  > **vLLM**: introduces PagedAttention, which stores the KV cache in non-contiguous
  > pages like virtual memory, reducing memory waste and boosting serving throughput.

- Chen, Lequn, et al. "**Punica: Multi-Tenant LoRA Serving.**" arXiv:2310.18547 (2023). [Paper](https://arxiv.org/abs/2310.18547)

  > Presents multi-tenant LoRA serving with the SGMV kernel, batching requests
  > from many different adapters into a single GPU kernel.

- Alizadeh, Keivan, et al. "**LLM in a flash: Efficient Large Language Model Inference with Limited Memory.**" arXiv:2312.11514 (2023). [Paper](https://arxiv.org/abs/2312.11514)

  > Runs LLMs on memory-constrained devices by keeping weights on flash storage
  > and streaming only the neurons needed for the current token.

- Zheng, Lianmin, et al. "**SGLang: Efficient Execution of Structured Language Model Programs.**" NeurIPS, 2024. [Paper](https://arxiv.org/abs/2312.07104)

  > **SGLang**: a frontend language plus runtime with RadixAttention for KV-cache
  > reuse across calls and compressed finite-state machines for constrained decoding.

- Song, Yixin, et al. "**PowerInfer: Fast Large Language Model Serving with a Consumer-grade GPU.**" arXiv:2312.12456 (2023). [Paper](https://arxiv.org/abs/2312.12456)

  > Serves LLMs on a consumer GPU by exploiting activation sparsity: hot neurons
  > stay on the GPU while cold ones are computed on the CPU.

- Holmes, Connor, et al. "**DeepSpeed-FastGen: High-throughput Text Generation for LLMs via MII and DeepSpeed-Inference.**" arXiv:2401.08671 (2024). [Paper](https://arxiv.org/abs/2401.08671)

  > Introduces Dynamic SplitFuse, combining prompt chunking with continuous
  > batching to balance latency and throughput.

- Zhong, Yinmin, et al. "**DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving.**" OSDI, 2024. [Paper](https://arxiv.org/abs/2401.09670)

  > Runs prefill and decoding on separate GPU pools so each phase can be tuned
  > independently, improving goodput under latency SLOs.

- Cai, Tianle, et al. "**Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads.**" arXiv:2401.10774 (2024). [Paper](https://arxiv.org/abs/2401.10774)

  > Adds multiple decoding heads to a frozen LLM to draft candidate continuations
  > in parallel, speeding up generation via speculative decoding.

- Li, Yuhui, et al. "**EAGLE: Speculative Sampling Requires Rethinking Feature Uncertainty.**" arXiv:2401.15077 (2024). [Paper](https://arxiv.org/abs/2401.15077)

  > Runs speculative sampling at the feature (second-to-top-layer) level rather
  > than the token level, using a lightweight autoregressive head to draft and
  > reporting 2.7-3.5x latency speedup on LLaMA2-Chat 70B.

- Agrawal, Amey, et al. "**Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve.**" arXiv:2403.02310 (2024). [Paper](https://arxiv.org/abs/2403.02310)

  > Proposes chunked prefill with stall-free batching, splitting long prompts so
  > prefill does not block decode steps, improving the throughput-latency tradeoff.

- Prabhu, Ramya, et al. "**vAttention: Dynamic Memory Management for Serving LLMs without PagedAttention.**" arXiv:2405.04437 (2024). [Paper](https://arxiv.org/abs/2405.04437)

  > Manages the KV cache in contiguous virtual memory instead of pages, keeping
  > dynamic allocation while letting attention kernels stay simple and fast.

- Sun, Biao, et al. "**Llumnix: Dynamic Scheduling for Large Language Model Serving.**" OSDI, 2024. [Paper](https://arxiv.org/abs/2406.03243)

  > Adds a dynamic scheduling layer that migrates requests across serving
  > instances to absorb load imbalance and cut scheduling overhead.

- Li, Yuhui, et al. "**EAGLE-2: Faster Inference of Language Models with Dynamic Draft Trees.**" arXiv:2406.16858 (2024). [Paper](https://arxiv.org/abs/2406.16858)

  > Improves speculative decoding with context-aware dynamic draft trees,
  > raising draft acceptance and end-to-end speedup over static schemes.

- Qin, Ruoyu, et al. "**Mooncake: A KVCache-centric Disaggregated Architecture for LLM Serving.**" arXiv:2407.00079 (2024). [Paper](https://arxiv.org/abs/2407.00079)

  > A KV-cache-centric disaggregated architecture that separates prefill and decode
  > clusters and pools KV cache across storage tiers to maximize cache reuse.

- Ye, Zihao, et al. "**FlashInfer: Efficient and Customizable Attention Engine for LLM Inference Serving.**" arXiv:2501.01005 (2025). [Paper](https://arxiv.org/abs/2501.01005)

  > **FlashInfer**: a library of composable, customizable attention kernels
  > for serving workloads such as paged, speculative and prefix-shared decoding.

- Park, Sihyeong, et al. "**A Survey on Inference Engines for Large Language Models: Perspectives on Optimization and Efficiency.**" arXiv:2505.01658 (2025). [Paper](https://arxiv.org/abs/2505.01658)

  > Surveys LLM inference engines such as vLLM, TensorRT-LLM, SGLang, TGI and
  > LMDeploy, comparing their optimization and efficiency techniques. Good starting point.

## AI&ML Engineering

- Markov, Igor L., et al. "**Looper: An end-to-end ML platform for product decisions.**" KDD, 2022. [Paper](https://arxiv.org/abs/2110.07554)

  > Introduces Looper, an end-to-end ML platform for real-time smart decision making.

  <details>
  <summary>Figures</summary>

  <table>
    <tbody>
      <tr>
        <td> <img width="500" alt="Looper architecture" src="https://github.com/user-attachments/assets/08a67cde-eab4-4c2c-8f87-ac00c14f0b5d" /></td>
        <td> <img width="500" alt="Looper workflow" src="https://github.com/user-attachments/assets/c40399b8-abd9-4677-98cc-a1c434996d82" /></td>
      </tr>
    </tbody>
  </table>

  </details>

## Contributing

Contributions are welcome. To add a paper:

1. Pick the most relevant section (or add a new one, updating the Contents list).
2. Append an entry at the end of that section, in this format:

   ```markdown
   - Authors. "**Paper Title.**" Venue or arXiv:ID (Year). [Paper](url) · [Blog](url)

     > One- or two-sentence takeaway written in your own words.

     <details>
     <summary>Figures</summary>

     <table>
       <tbody>
         <tr>
           <td> <img width="500" alt="Description" src="https://github.com/user-attachments/assets/..." /></td>
         </tr>
       </tbody>
     </table>

     </details>
     ```

3. Prefer an arXiv abstract link (`https://arxiv.org/abs/ID`) for the paper link, and place figures in a collapsed `<details>` block so the list stays scannable.
4. Bump the paper count badge at the top if you add or remove an entry.
5. Open a pull request with a short note on why the paper is worth reading.

## Notes

- Figures are screenshots from the cited papers and remain the property of their respective authors.
- Link rot happens: if a paper or blog link breaks, please open an issue or a PR.
