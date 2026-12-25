
<div align="center">
<h1>AI Papers</h1>

<p>A curated collection of AI research papers worth reading, with a one-line takeaway and key figures for each.</p>

<p><a href="docs/index.html"><b>Study companion:</b> AI from First Principles: a first-principles textbook covering the foundations of machine learning, LLMs, data and evaluation, inference and serving, prompting, vision, speech and engineering, with annotated diagrams</a></p>

[![Papers](https://img.shields.io/badge/papers-132-2f6feb?style=flat)](#contents)
[![arXiv](https://img.shields.io/badge/source-arXiv-B31B1B?logo=arxiv&logoColor=white)](https://arxiv.org)
[![Stars](https://img.shields.io/github/stars/d1pankarmedhi/ai-papers?style=flat&logo=github&label=stars)](https://github.com/d1pankarmedhi/ai-papers/stargazers)
[![Last commit](https://img.shields.io/github/last-commit/d1pankarmedhi/ai-papers?style=flat)](https://github.com/d1pankarmedhi/ai-papers/commits/main)
[![PRs welcome](https://img.shields.io/badge/PRs-welcome-brightgreen?style=flat)](#contributing)

</div>

## Contents

- [Data and Evaluation](#data-and-evaluation)
- [LLM](#llm)
  - [Embedding](#embedding)
  - [Architecture and Pretraining](#architecture-and-pretraining)
  - [Alignment and Adaptation](#alignment-and-adaptation)
  - [Reinforcement Learning](#reinforcement-learning)
  - [Security](#security)
  - [Recursion](#recursion)
  - [Diffusion Transformer](#diffusion-transformer)
- [Speech and Audio AI](#speech-and-audio-ai)
  - [Speech to Text](#speech-to-text)
  - [Text to Speech](#text-to-speech)
- [Vision](#vision)
  - [Backbones and Representation](#backbones-and-representation)
  - [OCR](#ocr)
  - [Image Enhancement](#image-enhancement)
  - [Perception and Multimodal](#perception-and-multimodal)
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

- Raffel, Colin, et al. "**Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer.**" JMLR 21.140 (2020). [Paper](https://arxiv.org/abs/1910.10683)

  > Introduces T5 and the Colossal Clean Crawled Corpus (C4), making a transparent text-to-text framework and web-cleaning recipe the baseline for pretraining-data work.

- Gao, Leo, et al. "**The Pile: An 800GB Dataset of Diverse Text for Language Modeling.**" arXiv:2101.00027 (2020). [Paper](https://arxiv.org/abs/2101.00027)

  > An 825 GiB, 22-domain corpus that established domain-diverse pretraining data as a research standard.

- Penedo, Guilherme, et al. "**The FineWeb Datasets: Decanting the Web for the Finest Text Data at Scale.**" NeurIPS Datasets and Benchmarks (2024). [Paper](https://arxiv.org/abs/2406.17557)

  > A 15T-token Common Crawl corpus with documented filtering and deduplication ablations, plus FineWeb-Edu, which improves knowledge and reasoning benchmarks.

- Soldaini, Luca, et al. "**Dolma: an Open Corpus of Three Trillion Tokens for Language Model Pretraining Research.**" ACL (2024). [Paper](https://arxiv.org/abs/2402.00159)

  > A fully documented, open 3T-token corpus and curation toolkit that makes pretraining data recipes reproducible.

- Lee, Katherine, et al. "**Deduplicating Training Data Makes Language Models Better.**" ACL (2022). [Paper](https://arxiv.org/abs/2107.06499)

  > Combines suffix-array exact substring deduplication with MinHash near-duplicate removal, cutting verbatim memorization about tenfold and removing train-test overlap.

- Wang, Yizhong, et al. "**Self-Instruct: Aligning Language Models with Self-Generated Instructions.**" ACL (2023). [Paper](https://arxiv.org/abs/2212.10560)

  > Bootstraps instruction-tuning data from a model's own generations, filtering invalid or overly similar examples.

- Hendrycks, Dan, et al. "**Measuring Massive Multitask Language Understanding.**" ICLR (2021). [Paper](https://arxiv.org/abs/2009.03300)

  > A 57-subject multiple-choice benchmark spanning STEM, law, medicine, humanities and social sciences; the canonical general-knowledge benchmark for LLMs.

- Liang, Percy, et al. "**Holistic Evaluation of Language Models.**" TMLR (2023). [Paper](https://arxiv.org/abs/2211.09110)

  > Evaluates many models across scenarios and seven metrics under standardized conditions, arguing for multi-metric, transparent evaluation.

- Cobbe, Karl, et al. "**Training Verifiers to Solve Math Word Problems.**" arXiv:2110.14168 (2021). [Paper](https://arxiv.org/abs/2110.14168)

  > 8.5K grade-school math word problems with step-by-step solutions; introduced verifier-based reranking and became a standard reasoning benchmark.

- Hendrycks, Dan, et al. "**Measuring Mathematical Problem Solving With the MATH Dataset.**" NeurIPS Datasets and Benchmarks (2021). [Paper](https://arxiv.org/abs/2103.03874)

  > 12.5K competition-level math problems with full step-by-step solutions, exposing how hard mathematical reasoning remained for scale alone.

- Gao, Leo, et al. "**A Framework for Few-Shot Language Model Evaluation.**" Zenodo (2021). [Paper](https://zenodo.org/records/5371629) · [Code](https://github.com/EleutherAI/lm-evaluation-harness)

  > The open-source harness behind standardized few-shot evaluation of autoregressive LMs across benchmarks and public leaderboards.

- Zheng, Lianmin, et al. "**Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena.**" NeurIPS Datasets and Benchmarks (2023). [Paper](https://arxiv.org/abs/2306.05685)

  > Shows strong LLM judges agree with human preferences over 80% of the time while documenting position, verbosity and self-enhancement biases; introduces MT-Bench and Chatbot Arena.

- Deng, Chunyuan, et al. "**Investigating Data Contamination in Modern Benchmarks for Large Language Models.**" NAACL (2024). [Paper](https://arxiv.org/abs/2311.09783)

  > Proposes retrieval-based overlap detection and TS-Guessing, showing benchmark scores can be inflated by test-set contamination.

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

### Architecture and Pretraining

- Vaswani, Ashish, et al. "**Attention Is All You Need.**" NeurIPS (2017). [Paper](https://arxiv.org/abs/1706.03762)

  > Replaces recurrence with scaled dot-product multi-head self-attention, the substrate every later method in this collection modifies.

- Brown, Tom B., et al. "**Language Models are Few-Shot Learners.**" NeurIPS (2020). [Paper](https://arxiv.org/abs/2005.14165)

  > Shows that scale plus next-token pretraining yields in-context and few-shot learning without gradient updates.

- Kaplan, Jared, et al. "**Scaling Laws for Neural Language Models.**" arXiv:2001.08361 (2020). [Paper](https://arxiv.org/abs/2001.08361)

  > Loss falls as a power law in parameters, data and compute over more than seven orders of magnitude, making model size a predictable budget line.

- Hoffmann, Jordan, et al. "**Training Compute-Optimal Large Language Models.**" NeurIPS (2022). [Paper](https://arxiv.org/abs/2203.15556)

  > Shows parameters and training tokens should scale roughly equally (~20 tokens per parameter), so most contemporaneous models were badly undertrained; Chinchilla 70B beats Gopher 280B at equal FLOPs.

- Fedus, William, Zoph, Barret, and Noam Shazeer. "**Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity.**" JMLR 23.120 (2022). [Paper](https://arxiv.org/abs/2101.03961)

  > Simplifies mixture-of-experts routing to top-1 expert selection plus a load-balancing loss, decoupling total parameters from per-token FLOPs.

- Shazeer, Noam. "**Fast Transformer Decoding: One Write-Head is All You Need.**" arXiv:1911.02150 (2019). [Paper](https://arxiv.org/abs/1911.02150)

  > Multi-query attention shares one K/V head across query heads, slashing incremental-decoding memory bandwidth.

- Ainslie, Joshua, et al. "**GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints.**" EMNLP (2023). [Paper](https://arxiv.org/abs/2305.13245)

  > Group-query attention interpolates between MHA and MQA by sharing KV heads across groups of query heads, and shows MHA checkpoints can be uptrained to GQA using ~5% of pretraining compute.

- Gu, Albert, and Tri Dao. "**Mamba: Linear-Time Sequence Modeling with Selective State Spaces.**" arXiv:2312.00752 (2023). [Paper](https://arxiv.org/abs/2312.00752)

  > Makes state-space model parameters input-dependent, giving linear-time sequence modeling with attention-like recall and quality.

- Peng, Bowen, et al. "**YaRN: Efficient Context Window Extension of Large Language Models.**" ICLR (2024). [Paper](https://arxiv.org/abs/2309.00071)

  > Extends RoPE context windows with NTK-by-parts frequency scaling and attention temperature scaling, using far fewer tokens than prior methods.

### Alignment and Adaptation

- Ouyang, Long, et al. "**Training Language Models to Follow Instructions with Human Feedback.**" NeurIPS (2022). [Paper](https://arxiv.org/abs/2203.02155)

  > Defines the InstructGPT pipeline (SFT, then a reward model, then PPO with a KL penalty) and shows a 1.3B aligned model is preferred to a 175B base model.

- Rafailov, Rafael, et al. "**Direct Preference Optimization: Your Language Model is Secretly a Reward Model.**" NeurIPS (2023). [Paper](https://arxiv.org/abs/2305.18290)

  > Shows the KL-constrained RLHF objective has a closed-form reparameterization, collapsing it into a preference-ranking classification loss with no reward model or sampling loop.

- Hu, Edward J., et al. "**LoRA: Low-Rank Adaptation of Large Language Models.**" ICLR (2022). [Paper](https://arxiv.org/abs/2106.09685)

  > Freezes base weights and learns a low-rank update BA, cutting trainable parameters roughly 10,000x for GPT-3 with no added inference latency once merged.

- Wei, Jason, et al. "**Finetuned Language Models Are Zero-Shot Learners.**" ICLR (2022). [Paper](https://arxiv.org/abs/2109.01652)

  > Shows instruction tuning across many tasks phrased as instructions yields strong zero-shot generalization to unseen tasks.

### Reinforcement Learning

- Khatri, Devvrit, et al. "**The Art of Scaling Reinforcement Learning Compute for LLMs.**" arXiv:2510.13786 (2025). [Paper](https://arxiv.org/abs/2510.13786)

  > Introduces ScaleRL, a framework for analyzing and scaling RL compute for LLMs,
  > studying design choices across a large-scale training run.

- Shao, Zhihong, et al. "**DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models.**" arXiv:2402.03300 (2024). [Paper](https://arxiv.org/abs/2402.03300)

  > Introduces Group Relative Policy Optimization (GRPO), which drops PPO's value network and uses the average reward of sampled outputs as the baseline.

- DeepSeek-AI, et al. "**DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning.**" arXiv:2501.12948 (2025). [Paper](https://arxiv.org/abs/2501.12948)

  > RL with verifiable rewards elicits long chain-of-thought, self-verification and reflection without supervised reasoning traces.

- Snell, Charlie, et al. "**Scaling LLM Test-Time Compute Optimally can be More Effective than Scaling Model Parameters.**" arXiv:2408.03314 (2024). [Paper](https://arxiv.org/abs/2408.03314)

  > Under a matched FLOPs budget, optimal test-time compute (best-of-N or iterative revision) can beat a ~14x larger model on hard problems.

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

- Baevski, Alexei, et al. "**wav2vec 2.0: A Framework for Self-Supervised Learning of Speech Representations.**" NeurIPS (2020). [Paper](https://arxiv.org/abs/2006.11477)

  > Masked contrastive pretraining over quantized latent speech units made self-supervised speech representation learning the default for ASR.

- Hsu, Wei-Ning, et al. "**HuBERT: Self-Supervised Speech Representation Learning by Masked Prediction of Hidden Units.**" IEEE/ACM TASLP 29 (2021). [Paper](https://arxiv.org/abs/2106.07447)

  > Replaces contrastive loss with masked prediction of iteratively refined cluster IDs, the direct ancestor of discrete speech units.

- Gulati, Anmol, et al. "**Conformer: Convolution-augmented Transformer for Speech Recognition.**" Interspeech (2020). [Paper](https://arxiv.org/abs/2005.08100)

  > Interleaves self-attention with depthwise convolution to model both global content and local features in one encoder.

- Radford, Alec, et al. "**Robust Speech Recognition via Large-Scale Weak Supervision.**" ICML (2023). [Paper](https://arxiv.org/abs/2212.04356)

  > A single multitask transformer trained on 680k hours of weakly labeled web audio achieves strong zero-shot multilingual ASR and translation.

### Text to Speech

- Tan, Xu, et al. "**A survey on neural speech synthesis.**" arXiv:2106.15561 (2021). [Paper](https://arxiv.org/abs/2106.15561)

  > Covers the history of text-to-speech and speech synthesis, focusing mostly on
  > neural-network-based TTS.

- Ren, Yi, et al. "**FastSpeech 2: Fast and high-quality end-to-end text to speech.**" arXiv:2006.04558 (2020). [Paper](https://arxiv.org/abs/2006.04558)

  > Discusses the rapid progress of TTS and the limitations of autoregressive models,
  > presenting non-autoregressive TTS as a solution.
- van den Oord, Aaron, et al. "**WaveNet: A Generative Model for Raw Audio.**" arXiv:1609.03499 (2016). [Paper](https://arxiv.org/abs/1609.03499)

  > Dilated causal convolutions generate raw waveform samples autoregressively; the origin of neural audio generation and vocoders.

- Shen, Jonathan, et al. "**Natural TTS Synthesis by Conditioning WaveNet on Mel Spectrogram Predictions.**" ICASSP (2018). [Paper](https://arxiv.org/abs/1712.05884)

  > Seq2seq text-to-mel encoder-attention plus a neural vocoder; the two-stage TTS template that FastSpeech and VITS react against.

- Kong, Jungil, et al. "**HiFi-GAN: Generative Adversarial Networks for Efficient and High Fidelity Speech Synthesis.**" NeurIPS (2020). [Paper](https://arxiv.org/abs/2010.05646)

  > Multi-period and multi-scale adversarial waveform generation made GAN vocoders fast and near-human quality.

- Kim, Jaehyeon, et al. "**Conditional Variational Autoencoder with Adversarial Learning for End-to-End Text-to-Speech.**" ICML (2021). [Paper](https://arxiv.org/abs/2106.06103)

  > Single-stage end-to-end TTS combining VAE, normalizing flows, adversarial training and a stochastic duration predictor for one-to-many prosody.

- Borsos, Zalán, et al. "**AudioLM: a Language Modeling Approach to Audio Generation.**" arXiv:2209.03143 (2022). [Paper](https://arxiv.org/abs/2209.03143)

  > Casts audio generation as next-token prediction over semantic and acoustic codec tokens, enabling coherent speech continuations and music.

- Défossez, Alexandre, et al. "**High Fidelity Neural Audio Compression.**" arXiv:2210.13438 (2022). [Paper](https://arxiv.org/abs/2210.13438)

  > Streaming encoder-decoder codec with quantized latents and an adversarial loss; the tokenizer substrate for later audio language models.

## Vision

### Backbones and Representation

- Krizhevsky, Alex, Sutskever, Ilya, and Geoffrey E. Hinton. "**ImageNet Classification with Deep Convolutional Neural Networks.**" NeurIPS (2012). [Paper](https://papers.nips.cc/paper_files/paper/2012/hash/c399862d3b9d6b76c8436e924a68c45b-Abstract.html)

  > ReLU, dropout and GPU training of a deep CNN on ImageNet; the result that opened the deep-learning era in vision.

- He, Kaiming, et al. "**Deep Residual Learning for Image Recognition.**" CVPR (2016). [Paper](https://arxiv.org/abs/1512.03385)

  > Identity residual connections make very deep networks trainable; the default vision backbone for a decade.

- Dosovitskiy, Alexey, et al. "**An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale.**" ICLR (2021). [Paper](https://arxiv.org/abs/2010.11929)

  > A pure transformer over image patches, pretrained at scale, beats CNNs and removes the convolutional inductive bias.

- Radford, Alec, et al. "**Learning Transferable Visual Models From Natural Language Supervision.**" ICML (2021). [Paper](https://arxiv.org/abs/2103.00020)

  > Contrastive image-text pretraining yields zero-shot classification and the visual encoder behind most later multimodal systems.

- Oquab, Maxime, et al. "**DINOv2: Learning Robust Visual Features without Supervision.**" TMLR (2024). [Paper](https://arxiv.org/abs/2304.07193)

  > Self-supervised ViT features that transfer as a frozen backbone across image-level and dense tasks.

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

- Li, Minghao, et al. "**TrOCR: Transformer-based Optical Character Recognition with Pre-trained Models.**" AAAI (2023). [Paper](https://arxiv.org/abs/2109.10282)

  > Encoder-decoder transformer for text recognition built on pretrained image and text transformers.

- Kim, Geewook, et al. "**OCR-free Document Understanding Transformer.**" ECCV (2022). [Paper](https://arxiv.org/abs/2111.15664)

  > Reads and understands documents end-to-end from pixels, motivating the OCR-free and VLM document direction.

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

### Perception and Multimodal

- Kirillov, Alexander, et al. "**Segment Anything.**" ICCV (2023). [Paper](https://arxiv.org/abs/2304.02643)

  > Promptable segmentation model trained on a billion-mask dataset; defines the foundation-model pattern for dense prediction.

- Liu, Haotian, et al. "**Visual Instruction Tuning.**" NeurIPS (2023). [Paper](https://arxiv.org/abs/2304.08485)

  > Connects a vision encoder to an LLM and instruction-tunes on GPT-4-generated multimodal data; the reference recipe for visual chat models.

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

- Goodfellow, Ian, et al. "**Generative Adversarial Nets.**" NeurIPS (2014). [Paper](https://arxiv.org/abs/1406.2661)

  > Two-player generator/discriminator training; the framework behind SRGAN, TTSR and much of the restoration literature.

- Ho, Jonathan, Jain, Ajay, and Pieter Abbeel. "**Denoising Diffusion Probabilistic Models.**" NeurIPS (2020). [Paper](https://arxiv.org/abs/2006.11239)

  > Trains a model to reverse a Gaussian noising process, establishing diffusion as the dominant high-quality image generator.

- Song, Jiaming, Meng, Chenlin, and Stefano Ermon. "**Denoising Diffusion Implicit Models.**" ICLR (2021). [Paper](https://arxiv.org/abs/2010.02502)

  > Non-Markovian deterministic sampling cuts diffusion steps 10-50x; the basis of fast schedulers.

- Rombach, Robin, et al. "**High-Resolution Image Synthesis with Latent Diffusion Models.**" CVPR (2022). [Paper](https://arxiv.org/abs/2112.10752)

  > Runs diffusion in a compressed VAE latent space with cross-attention conditioning, making text-to-image tractable.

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

- Wei, Jason, et al. "**Chain-of-Thought Prompting Elicits Reasoning in Large Language Models.**" NeurIPS (2022). [Paper](https://arxiv.org/abs/2201.11903)

  > Eliciting intermediate reasoning steps unlocks multi-step reasoning gains in large models.

- Wang, Xuezhi, et al. "**Self-Consistency Improves Chain of Thought Reasoning in Language Models.**" ICLR (2023). [Paper](https://arxiv.org/abs/2203.11171)

  > Samples multiple reasoning paths and takes the majority answer, a training-free decoding strategy that beats greedy chain-of-thought.

- Yao, Shunyu, et al. "**ReAct: Synergizing Reasoning and Acting in Language Models.**" ICLR (2023). [Paper](https://arxiv.org/abs/2210.03629)

  > Interleaving reasoning traces with tool actions lets LLMs ground decisions and recover from errors.

- Yao, Shunyu, et al. "**Tree of Thoughts: Deliberate Problem Solving with Large Language Models.**" NeurIPS (2023). [Paper](https://arxiv.org/abs/2305.10601)

  > Generalizes chain-of-thought to search over thoughts with self-evaluation and backtracking.

- Zhou, Yongchao, et al. "**Large Language Models Are Human-Level Prompt Engineers.**" ICLR (2023). [Paper](https://arxiv.org/abs/2211.01910)

  > An LLM proposes and scores candidate instructions, matching human-written prompts on most benchmark tasks.

- Yang, Chengrun, et al. "**Large Language Models as Optimizers.**" ICLR (2024). [Paper](https://arxiv.org/abs/2309.03409)

  > Describes an optimization problem in natural language and iteratively asks the LLM to propose better solutions.

- Khattab, Omar, et al. "**DSPy: Compiling Declarative Language Model Calls into Self-Improving Pipelines.**" ICLR (2024). [Paper](https://arxiv.org/abs/2310.03714)

  > Replaces hand-written prompt strings with declarative modules and optimizers that compile a pipeline against a metric.

- Shinn, Noah, et al. "**Reflexion: Language Agents with Verbal Reinforcement Learning.**" NeurIPS (2023). [Paper](https://arxiv.org/abs/2303.11366)

  > Agents store verbal self-reflection over failed trials in memory and improve on later attempts without weight updates.

- Holtzman, Ari, et al. "**The Curious Case of Neural Text Degeneration.**" ICLR (2020). [Paper](https://arxiv.org/abs/1904.09751)

  > Shows maximization and pure sampling both produce degenerate text; nucleus (top-p) sampling truncates the unreliable tail.

- Willard, Brandon T., and Rémi Louf. "**Efficient Guided Generation for Large Language Models.**" arXiv:2307.09702 (2023). [Paper](https://arxiv.org/abs/2307.09702)

  > Formalizes constrained decoding as regex-to-FSM indexing over the vocabulary, making guaranteed-valid structured output cheap.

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

- Dao, Tri. "**FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning.**" ICLR (2024). [Paper](https://arxiv.org/abs/2307.08691)

  > Improves FlashAttention parallelism and work partitioning to approach peak GPU throughput.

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

- Zhang, Zhenyu, et al. "**H2O: Heavy-Hitter Oracle for Efficient Generative Inference of Large Language Models.**" NeurIPS (2023). [Paper](https://arxiv.org/abs/2306.14048)

  > Retains a small set of heavy-hitter tokens plus recent tokens, cutting KV cache substantially with little quality loss.

- Xiao, Guangxuan, et al. "**Efficient Streaming Language Models with Attention Sinks.**" ICLR (2024). [Paper](https://arxiv.org/abs/2309.17453)

  > Keeps a few initial attention-sink tokens plus a sliding window for stable streaming generation over millions of tokens.

- Liu, Zirui, et al. "**KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache.**" ICML (2024). [Paper](https://arxiv.org/abs/2402.02750)

  > Per-channel key and per-token value 2-bit quantization shrinks the KV cache several-fold with negligible accuracy loss.

- DeepSeek-AI. "**DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model.**" arXiv:2405.04434 (2024). [Paper](https://arxiv.org/abs/2405.04434)

  > Multi-head Latent Attention compresses KV into a low-rank latent, reporting a 93% KV-cache reduction and much higher generation throughput than DeepSeek 67B.

- Liu, Hao, Zaharia, Matei, and Pieter Abbeel. "**Ring Attention with Blockwise Transformers for Near-Infinite Context.**" ICLR (2024). [Paper](https://arxiv.org/abs/2310.01889)

  > Distributes a long sequence across devices in a ring, overlapping blockwise attention with KV exchange.

- Dao, Tri, et al. "**Flash-Decoding for Long-Context Inference.**" PyTorch Blog (2023). [Blog](https://pytorch.org/blog/flash-decoding/)

  > Splits the KV sequence across SMs with a log-sum-exp combine, fixing decode under-utilization when batch size is small and context is long.

- Dong, Yixin, et al. "**XGrammar: Flexible and Efficient Structured Generation Engine for Large Language Models.**" MLSys (2025). [Paper](https://arxiv.org/abs/2411.15100)

  > Splits vocabulary into context-independent prechecked tokens and context-dependent tokens with a persistent stack, making grammar-constrained decoding near-free.

- Rajbhandari, Samyam, et al. "**DeepSpeed-MoE: Advancing Mixture-of-Experts Inference and Training to Power Next-Generation AI Scale.**" ICML (2022). [Paper](https://arxiv.org/abs/2201.05596)

  > MoE training and inference system with expert parallelism, tensor slicing of experts and communication-minimizing architectures.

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

- Lewis, Patrick, et al. "**Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks.**" NeurIPS (2020). [Paper](https://arxiv.org/abs/2005.11401)

  > Joins a dense retriever with a seq2seq generator trained end-to-end, treating retrieved passages as latent variables; the canonical RAG paper.

- Malkov, Yu A., and D. A. Yashunin. "**Efficient and Robust Approximate Nearest Neighbor Search Using Hierarchical Navigable Small World Graphs.**" IEEE TPAMI 42.4 (2020). [Paper](https://arxiv.org/abs/1603.09320)

  > A multi-layer proximity graph index for approximate nearest-neighbor search; the default behind most vector databases.

- Johnson, Jeff, Douze, Matthijs, and Hervé Jégou. "**Billion-scale Similarity Search with GPUs.**" IEEE Transactions on Big Data 7.3 (2021). [Paper](https://arxiv.org/abs/1702.08734)

  > GPU k-selection and IVF-PQ/product-quantization indexes for billion-scale similarity search.

- Schick, Timo, et al. "**Toolformer: Language Models Can Teach Themselves to Use Tools.**" NeurIPS (2023). [Paper](https://arxiv.org/abs/2302.04761)

  > Self-supervises which API calls to insert by checking whether the result helps predict the next token.

- Sumers, Theodore R., et al. "**Cognitive Architectures for Language Agents.**" arXiv:2309.02427 (2023). [Paper](https://arxiv.org/abs/2309.02427)

  > A modular framework of memory, action space and decision loop for organizing language-agent systems.

- Shoeybi, Mohammad, et al. "**Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism.**" arXiv:1909.08053 (2019). [Paper](https://arxiv.org/abs/1909.08053)

  > Tensor (intra-layer) parallelism splits attention heads and MLPs across GPUs with only two all-reduces per layer.

- Huang, Yanping, et al. "**GPipe: Efficient Training of Giant Neural Networks using Pipeline Parallelism.**" NeurIPS (2019). [Paper](https://arxiv.org/abs/1811.06965)

  > Pipeline parallelism with micro-batches and synchronous gradient accumulation to fill the pipeline bubble.

- Rajbhandari, Samyam, et al. "**ZeRO: Memory Optimizations Toward Training Trillion Parameter Models.**" SC (2020). [Paper](https://arxiv.org/abs/1910.02054)

  > Shards optimizer state, gradients and parameters across data-parallel ranks (ZeRO stages 1-3); the idea behind FSDP.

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
