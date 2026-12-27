# MoE Architecture and Routing/Gating Design (state of the field as of late December 2026)

Scope: architecture, routing/gating, load balancing and expert design of Mixture-of-Experts (MoE) LLMs. Theory/scaling laws, serving systems, interpretability, fine-tuning and non-language uses are only touched where they bear directly on a routing or expert-design decision.

How to read the evidence in these notes:
- "cfg" links are Hugging Face `config.json` files downloaded and parsed on 2026-12-27. They are primary sources for expert counts, top-k, shared experts and (where the field exists) scoring function, but they do NOT document the training-time balancing recipe. Fields such as `router_aux_loss_coef` are often library defaults (gpt-oss shows 0.9) and are not evidence of what was used in training.
- In the "Router score" column, "sigmoid", "sqrt(softplus)" and DeepSeek-V2's "softmax" are read from config fields. "softmax (impl.)" means the config has no score field and the value is what I recall of the model's reference implementation; it was not re-checked against code this session.
- Papers were read through a summarising fetch tool unless marked "(read directly)". Direct reads (relevant passages of the extracted PDF text): the DeepSeek-V4 report, GMoE, STAR and "Myth of Expert Specialization".
- Anything dated before 2024 is labelled HISTORICAL. Those summaries rest on the well-known content of the papers; arXiv IDs, titles and dates were verified through the arXiv API this session, but the papers were not re-read in full.
- Release dates and total/active parameter counts in the model tables come from Sebastian Raschka's LLM Architecture Gallery (a secondary source) unless a technical report is cited.

## Which major LLMs released 2024-2026 are MoE, and how are they configured? (includes the design lineage)

### Takeaway
By December 2026 nearly every large open-weight LLM is a fine-grained sparse MoE, and most have converged on one recipe that descends from DeepSeek-V3: a per-layer linear router with sigmoid (not softmax) scores, top-k renormalisation, bias-based auxiliary-loss-free balancing, one always-on shared expert, and 128 to 896 routed experts with 4 to 22 active. The points where shipped models visibly disagree are top-k and expert width (Mistral Large 4 ships 128 experts as wide as the residual stream with top-4; Nemotron 3 ships 512 latent experts with top-22), whether a shared expert is needed, the score function (softmax, sigmoid, sqrt-softplus), and whether the per-token expert count should be fixed.

### Cited Findings

Historical lineage (pre-2024 background)
- HISTORICAL (1991): Jacobs, Jordan, Nowlan and Hinton introduced the mixture of local experts: a softmax gating network weights several expert networks, trained with a competitive objective so that experts specialise on sub-regions of the input rather than co-adapt. All experts are evaluated (dense gating). — [Adaptive Mixtures of Local Experts](https://doi.org/10.1162/neco.1991.3.1.79)
- HISTORICAL (1994): Jordan and Jacobs made gating hierarchical (a tree of gates) and trained it with EM. This is the origin of "hierarchical routers". — [Hierarchical Mixtures of Experts and the EM Algorithm](https://doi.org/10.1162/neco.1994.6.2.181)
- HISTORICAL (Dec 2013): Eigen, Ranzato and Sutskever stacked MoE layers, each with its own gate, giving an exponential number of expert combinations across depth. — [arXiv 1312.4314](https://arxiv.org/abs/1312.4314)
- HISTORICAL (Jan 2017): Shazeer et al. made gating sparse: noisy top-k gating over up to thousands of experts, with an importance loss and a load loss to keep experts evenly used. — [arXiv 1701.06538](https://arxiv.org/abs/1701.06538)
- HISTORICAL (Jun 2020): GShard put MoE into Transformer FFN blocks for translation, with top-2 routing, expert capacity limits, an auxiliary balance loss and random dispatch of the second expert. — [arXiv 2006.16668](https://arxiv.org/abs/2006.16668)
- HISTORICAL (Jan 2021): Switch Transformer simplified to top-1 routing with a capacity factor and a single auxiliary load-balancing loss, scaling to trillion-parameter models. — [arXiv 2101.03961](https://arxiv.org/abs/2101.03961)
- HISTORICAL (2021-2022): BASE layers replaced the balance loss with a balanced linear-assignment solve ([arXiv 2103.16716](https://arxiv.org/abs/2103.16716)); Hash Layers routed by a fixed hash of the token ([arXiv 2106.04426](https://arxiv.org/abs/2106.04426)); ST-MoE added the router z-loss for stability ([arXiv 2202.08906](https://arxiv.org/abs/2202.08906)); Expert Choice inverted the selection so experts pick their top tokens ([arXiv 2202.09368](https://arxiv.org/abs/2202.09368)).
- Jan 2024: DeepSeekMoE introduced the two ideas that define 2025-2026 production MoE: fine-grained expert segmentation (many small experts) and shared-expert isolation (always-on experts beside the routed ones). — [arXiv 2401.06066](https://arxiv.org/abs/2401.06066)
- The Aug 2026 survey by Li frames the lineage as eight milestones forming a dependency graph, analysed through four "control planes" (expert topology, routing, balance, expert parallelism), and concludes the field is moving toward decoupling semantic routing, compute budget and physical execution rather than just activating more sparse parameters. — [Li 2026, arXiv 2608.08650](https://arxiv.org/abs/2608.08650)
- A secondary overview (Aug 2026) describes the open-weight trend as expert pools growing from 8 to 256 to 896 per layer while balancing moved from auxiliary losses to bias-based and then quantile-based selection. — [freeCodeCamp, 27 Aug 2026](https://www.freecodecamp.org/news/from-mixtral-to-kimi-k3-how-mixture-of-experts-models-evolved)

Comparison table A: 2024-2025 releases

| Model (org) | Release | Total / active params | Routed experts per MoE layer | Top-k routed | Shared / always-on | Expert width / d_model | Router score | Balancing and notes | Source |
|---|---|---|---|---|---|---|---|---|---|
| Mixtral 8x7B (Mistral) | paper 2024-01-08 | 46.7B / 12.9B | 8 | 2 | none | 14336 / 4096 | softmax over top-k | coarse, full-size experts | [cfg](https://huggingface.co/mistralai/Mixtral-8x7B-v0.1/raw/main/config.json), [arXiv 2401.04088](https://arxiv.org/abs/2401.04088), [Li](https://arxiv.org/abs/2608.08650) |
| Mixtral 8x22B (Mistral) | 2024 | not verified | 8 | 2 | none | 16384 / 6144 | as above | | [cfg](https://huggingface.co/mistralai/Mixtral-8x22B-v0.1/raw/main/config.json) |
| Qwen1.5-MoE-A2.7B (Alibaba) | 2024 | 2.7B active | 60 | 4 | shared FFN of width 5632 (4x a routed expert) | 1408 / 2048 | softmax (impl.), no top-k renorm | | [cfg](https://huggingface.co/Qwen/Qwen1.5-MoE-A2.7B/raw/main/config.json) |
| Snowflake Arctic | 2024 | not verified | 128 | 2 | none | 4864 / 7168 | not stated | config carries capacity-factor and token-dropping flags | [cfg](https://huggingface.co/Snowflake/snowflake-arctic-instruct/raw/main/config.json) |
| DeepSeek-V2 | 2024-05-07 | 236B / 21B | 160 | 6 | 2 | 1536 / 5120 | softmax | auxiliary balance losses; device-limited routing (`group_limited_greedy`, 3 groups); layer 1 dense | [cfg](https://huggingface.co/deepseek-ai/DeepSeek-V2/raw/main/config.json), [arXiv 2405.04434](https://arxiv.org/abs/2405.04434) |
| Qwen2-57B-A14B (Alibaba) | 2024 | 57B / 14B (per name) | 64 | 8 | shared FFN of width 20480 | 2560 / 3584 | softmax (impl.) | | [cfg](https://huggingface.co/Qwen/Qwen2-57B-A14B-Instruct/raw/main/config.json) |
| Phi-3.5-MoE (Microsoft) | 2024 | not verified | 16 | 2 | none | 6400 / 4096 | not stated | config has router jitter noise 0.01 | [cfg](https://huggingface.co/microsoft/Phi-3.5-MoE-instruct/raw/main/config.json) |
| OLMoE-1B-7B (AI2) | 2024-09-03 | 6.9B / 1.3B | 64 | 8 | none (tested, rejected) | 1024 / 2048 | softmax (impl.) | balance loss 0.01 + z-loss 0.001 | [cfg](https://huggingface.co/allenai/OLMoE-1B-7B-0924/raw/main/config.json), [arXiv 2409.02060](https://arxiv.org/abs/2409.02060) |
| DeepSeek-V3 | 2024-12-26 | 671B / 37B | 256 | 8 | 1 | 2048 / 7168 | sigmoid, renormalised over selected | aux-loss-free bias (`noaux_tc`) + weak sequence-wise loss; node-limited routing (4 groups); first 3 layers dense | [cfg](https://huggingface.co/deepseek-ai/DeepSeek-V3/raw/main/config.json), [arXiv 2412.19437](https://arxiv.org/abs/2412.19437) |
| MiniMax-Text-01 | 2025-01-14 | not verified | 32 | 2 | none | 9216 / 6144 | not stated | | [cfg](https://huggingface.co/MiniMaxAI/MiniMax-Text-01/raw/main/config.json), [arXiv 2501.08313](https://arxiv.org/abs/2501.08313) |
| Llama 4 Maverick (Meta) | 2025-04-05 | 400B / 17B | 128 | 1 | 1 | 8192 / 5120 | not disclosed | MoE only in alternating layers (24 of 48) | [cfg mirror](https://huggingface.co/unsloth/Llama-4-Maverick-17B-128E-Instruct/raw/main/config.json), [Meta blog](https://ai.meta.com/blog/llama-4-multimodal-intelligence/) |
| Llama 4 Scout (Meta) | 2025-04-05 | 109B / 17B | 16 | 1 | not stated in blog | 8192 / 5120 | not disclosed | MoE in all 48 layers | [cfg mirror](https://huggingface.co/unsloth/Llama-4-Scout-17B-16E-Instruct/raw/main/config.json), [Meta blog](https://ai.meta.com/blog/llama-4-multimodal-intelligence/) |
| Qwen3-235B-A22B (Alibaba) | 2025-04-28 | 235B / 22B | 128 | 8 | none (removed) | 1536 / 4096 | softmax (impl.), top-k renorm | global-batch load-balancing loss | [cfg](https://huggingface.co/Qwen/Qwen3-235B-A22B/raw/main/config.json), [arXiv 2505.09388](https://arxiv.org/abs/2505.09388) |
| Qwen3-30B-A3B | 2025-04-28 | 30B / 3B | 128 | 8 | none | 768 / 2048 | softmax (impl.) | as above | [cfg](https://huggingface.co/Qwen/Qwen3-30B-A3B/raw/main/config.json) |
| Hunyuan-A13B (Tencent) | 2025 | 13B active (per name) | 64 | 8 | 1 | 3072 / 4096 | not stated | | [cfg](https://huggingface.co/tencent/Hunyuan-A13B-Instruct/raw/main/config.json) |
| ERNIE-4.5-300B-A47B (Baidu) | 2025 | 300B / 47B (per name) | 64 | 8 | none | 3584 / 8192 | not stated | MoE in layers 3-53 | [cfg](https://huggingface.co/baidu/ERNIE-4.5-300B-A47B-PT/raw/main/config.json) |
| Kimi K2 (Moonshot) | 2025-07-10 | 1.04T / 32.6B | 384 | 8 | 1 | 2048 / 7168 | sigmoid | `noaux_tc`; layer 1 dense | [cfg](https://huggingface.co/moonshotai/Kimi-K2-Instruct/raw/main/config.json), [arXiv 2507.20534](https://arxiv.org/abs/2507.20534), [Li](https://arxiv.org/abs/2608.08650) |
| GLM-4.5 (Zhipu / Z.ai) | 2025-07-28 | 355B / 32B | 160 | 8 | 1 | 1536 / 5120 | not stated | first 3 layers dense | [cfg](https://huggingface.co/zai-org/GLM-4.5/raw/main/config.json) |
| gpt-oss-120b (OpenAI) | 2025-08-04 | 116.8B / 5.1B | 128 | 4 | none | 2880 / 2880 | not in config | | [cfg](https://huggingface.co/openai/gpt-oss-120b/raw/main/config.json), [arXiv 2508.10925](https://arxiv.org/abs/2508.10925), [Li](https://arxiv.org/abs/2608.08650) |
| gpt-oss-20b (OpenAI) | 2025-08-04 | 21B / 3.6B | 32 | 4 | none | 2880 / 2880 | not in config | | [cfg](https://huggingface.co/openai/gpt-oss-20b/raw/main/config.json) |
| Grok 2 open weights, "Grok 2.5" (xAI) | 2025-08-22 | 270B / about 115B | 8 | 2 | `residual_moe: true` (dense FFN width 32768 beside experts) | 16384 / 8192 | router logit soft-capping at 30 | coarse experts, 42.6% active | [cfg](https://huggingface.co/xai-org/grok-2/raw/main/config.json), [gallery](https://www.sebastianraschka.com/llm-architecture-gallery/active-parameter-ratio/) |
| LongCat-Flash (Meituan) | 2025-09-01 | 560B / 18.6-31.3B (avg about 27B) | 512 FFN + 256 zero-computation (identity) | 12 over both kinds | none | 2048 / 6144 | not stated | PID-controlled expert bias; per-token compute varies | [cfg](https://huggingface.co/meituan-longcat/LongCat-Flash-Chat/raw/main/config.json), [arXiv 2509.01322](https://arxiv.org/abs/2509.01322) |
| Qwen3-Next-80B-A3B | 2025-09-09 | 80B / 3B | 512 | 10 | 1 (width 512) | 512 / 2048 | softmax (impl.) | shared expert returns | [cfg](https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct/raw/main/config.json) |
| MiniMax M2 | 2025-10-23 | 230B / 10B | 256 | 8 | none (shared size 0) | 1536 / 3072 | sigmoid + routing bias | | [cfg](https://huggingface.co/MiniMaxAI/MiniMax-M2/raw/main/config.json) |
| Kimi Linear 48B-A3B | 2025-10-30 | 48B / 3B | 256 | 8 | 1 | 1024 / 2304 | sigmoid | hybrid linear-attention backbone | [cfg](https://huggingface.co/moonshotai/Kimi-Linear-48B-A3B-Instruct/raw/main/config.json) |
| Nemotron 3 Nano 30B-A3B (NVIDIA) | 2025-12-04 | 30B / 3B | 128 | 6 | 1 (width 3712) | 1856 / 2688 | not stated | Mamba-2 + attention hybrid | [cfg](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16/raw/main/config.json), [arXiv 2512.20856](https://arxiv.org/abs/2512.20856) |
| MiMo-V2-Flash (Xiaomi) | 2025-12-16 | 309B / 15B | 256 | 8 | none | 2048 / 4096 | sigmoid, `noaux_tc` | layer 1 dense | [cfg](https://huggingface.co/XiaomiMiMo/MiMo-V2-Flash/raw/main/config.json) |

Comparison table B: 2026 releases

| Model (org) | Release | Total / active params | Routed experts per MoE layer | Top-k routed | Shared / always-on | Expert width / d_model | Router score | Balancing and notes | Source |
|---|---|---|---|---|---|---|---|---|---|
| Trinity Large (Arcee) | 2026-01-27 | 400B / 13B | 256 | 4 | 1 | 3072 / 3072 | normalised sigmoid | SMEBU bias update + sequence-wise loss + z-loss; 6 dense layers | [cfg](https://huggingface.co/arcee-ai/Trinity-Large-Preview/raw/main/config.json), [arXiv 2602.17004](https://arxiv.org/abs/2602.17004) |
| Step-3.5-Flash (StepFun) | 2026-02-01 | 196B / 11B | 288 | 8 | shared (dim 1280) | 1280 / 4096 | sigmoid + router bias | first 3 layers dense | [cfg](https://huggingface.co/stepfun-ai/Step-3.5-Flash/raw/main/config.json) |
| GLM-5 (Z.ai) | 2026-02-11 | 744B / 40B | 256 | 8 | 1 | 2048 / 6144 | sigmoid, `noaux_tc` | | [cfg](https://huggingface.co/zai-org/GLM-5/raw/main/config.json) |
| Qwen3.5-397B-A17B | 2026-02-16 | 397B / 17B | 512 | 10 | 1 (width 1024) | 1024 / 4096 | not in config | hybrid Gated DeltaNet backbone | [cfg](https://huggingface.co/Qwen/Qwen3.5-397B-A17B/raw/main/config.json) |
| Sarvam 105B | 2026-03-03 | 105B / 10.3B | 128 | 8 | 1 | 2048 / 4096 | expert bias enabled | | [cfg](https://huggingface.co/sarvamai/sarvam-105b/raw/main/config.json) |
| Nemotron 3 Super 120B-A12B | 2026-03-11 | 120B / 12B | 512 | 22 | 1 (width 5376) | 2688 in latent 1024 / 4096 | not stated | LatentMoE | [cfg](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16/raw/main/config.json), [arXiv 2601.18089](https://arxiv.org/abs/2601.18089) |
| Mistral Small 4 | 2026-03-16 | 119B / 6.63B | 128 | 4 | 1 | 2048 / 4096 | not stated | | [cfg](https://huggingface.co/mistralai/Mistral-Small-4-119B-2603/raw/main/config.json) |
| Gemma 4 26B-A4B (Google) | 2026-04-02 | 25.2B / 3.8B | 128 | 8 | not determined (config lists a dense FFN width 2112 beside MoE width 704) | 704 / 2816 | not stated | first open Google MoE found | [cfg](https://huggingface.co/google/gemma-4-26b-a4b-it/raw/main/config.json) |
| Qwen3.6-35B-A3B | 2026-04-15 | 35B / 3B | 256 | 8 | 1 (width 512) | 512 / 2048 | not in config | | [cfg](https://huggingface.co/Qwen/Qwen3.6-35B-A3B/raw/main/config.json) |
| MiMo-V2.5-Pro (Xiaomi) | 2026-04-22 | 1.02T / 42B | 384 | 8 | none | 2048 / 6144 | sigmoid, `noaux_tc` | | [cfg](https://huggingface.co/XiaomiMiMo/MiMo-V2.5-Pro/raw/main/config.json) |
| Hy3-preview (Tencent) | 2026-04-23 | 295B / 21B | 192 | 8 | 1 | 1536 / 4096 | sigmoid + expert bias | | [cfg](https://huggingface.co/tencent/Hy3-preview/raw/main/config.json) |
| DeepSeek-V4-Pro | 2026-04-24 (report June 2026) | 1.6T / 49B | 384 | 6 | 1 | 3072 / 7168 | sqrt(softplus) | aux-loss-free bias (speed 0.001) + sequence loss 1e-4; hash routing in first 3 MoE layers; node limit removed; FP4 expert weights | [cfg](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro/raw/main/config.json), [arXiv 2606.19348](https://arxiv.org/abs/2606.19348) |
| DeepSeek-V4-Flash | 2026-04-24 | 284B / 13B | 256 | 6 | 1 | 2048 / 4096 | sqrt(softplus) | as V4-Pro | [cfg](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/raw/main/config.json), [arXiv 2606.19348](https://arxiv.org/abs/2606.19348) |
| Command A+ (Cohere) | 2026-05-20 | 218B / 25B | 128 | 8 | 4 (combined by averaging) | not in config / 4096 | sigmoid | | [cfg](https://huggingface.co/CohereLabs/command-a-plus-05-2026-bf16/raw/main/config.json) |
| Nemotron 3 Ultra 550B-A55B | 2026-06-04 | 550B / 55B | 512 | 22 | 1 (width 10240) | 5120 in latent 2048 / 8192 | not stated | LatentMoE | [cfg](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16/raw/main/config.json) |
| MiniMax M3 | 2026-06-13 | 428B / 23B | 128 | 4 | 1 | 3072 / 6144 | sigmoid + routing bias | first 3 layers dense | [cfg](https://huggingface.co/MiniMaxAI/MiniMax-M3/raw/main/config.json) |
| LongCat-2.0 (Meituan) | 2026 | 1.6T / 33-56B | 768 FFN + 128 zero-computation | 12 over both | none | 2048 / 8192 | not stated | dynamic compute | [cfg](https://huggingface.co/meituan-longcat/LongCat-2.0/raw/main/config.json), [Li](https://arxiv.org/abs/2608.08650) |
| Solar Open 2 (Upstage) | 2026-07-22 | 250B / 15B | 320 | 8 | 1 | 1280 / 4096 | not stated | | [cfg](https://huggingface.co/upstage/Solar-Open2-250B/raw/main/config.json) |
| Kimi K3 (Moonshot) | 2026-07-27 | 2.78T / 104.2B | 896 | 16 | 2 (full width) | 3072 in latent 3584 / 7168 | sigmoid, renormalised | Stable LatentMoE; Quantile Balancing; layer 1 dense | [cfg](https://huggingface.co/moonshotai/Kimi-K3/raw/main/config.json), [arXiv 2607.24653](https://arxiv.org/abs/2607.24653) |
| GLM-5.3-Flash | 2026-08-26 | 320B / 18B | 288 | 8 | 1 | 2048 / 4096 | sigmoid, `noaux_tc` | | [cfg](https://huggingface.co/zai-org/GLM-5.3-Flash/raw/main/config.json) |
| Step-5 Preview | 2026-09-20 | 600B / 27B | 352 | 8 | shared (dim 1536) | 1536 / 4096 | router bias enabled | | [cfg](https://huggingface.co/stepfun-ai/Step-5-Preview-BF16/raw/main/config.json) |
| DeepSeek-V4.1-Flash | 2026-10-17 | 552B backbone / 16B decode | 384 | 6 | 1 | 2304 / 5120 | sqrt(softplus), `noaux_tc` | config also has unexplained `dspark_n_routed_experts=128`, `dspark_num_experts_per_tok=3` | [cfg](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/raw/main/config.json) |
| Mistral Large 4 | 2026-10-29 | 1T / 52B | 128 | 4 | 1 | 6144 / 6144 | not stated | few, wide experts | [cfg](https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B/raw/main/config.json) |
| LongCat-2.5 | 2026-11-02 | 1.6T / about 48B | 768 FFN + 128 zero-computation | 12 | none | 2048 / 8192 | not stated | | [cfg](https://huggingface.co/meituan-longcat/LongCat-2.5/raw/main/config.json) |
| Kimi K3.1 Pro | 2026-11-04 | 2.8T / 104B | 896 | 16 | 2 | 3072 in latent 3584 / 7168 | sigmoid | same MoE as K3 | [cfg](https://huggingface.co/moonshotai/Kimi-K3.1-Pro/raw/main/config.json) |
| ERNIE 5.5 Flash (Baidu) | 2026-11 | 280B / 14B | 512 | 10 | 1 | 2048 in latent 2048 / 4096 | sigmoid, `noaux_tc` | latent MoE with norm; learnable routed scaling factor | [cfg](https://huggingface.co/baidu/ERNIE-5.5-Flash-Preview/raw/main/config.json) |
| Hy4-flash (Tencent) | 2026-11-16 | 155.5B backbone / 11.3B | 512 | 16 | 1 | 1536 / 3072 | sigmoid + expert bias | aux-loss coefficient 0.0 in config; a `routed_expert_hidden_size` of 1536 (half of d_model) may indicate a latent-style routed path, not confirmed | [cfg](https://huggingface.co/tencent/Hy4-flash/raw/main/config.json) |
| Hy4 (Tencent) | 2026-11-20 | 770B / 49B | 256 | 8 | 1 | 2048 / 6144 | not stated | | [cfg](https://huggingface.co/tencent/Hy4/raw/main/config.json) |
| Qwen4-35B-A3B | 2026-12-03 | 35B / 3B | 256 | 8 | 1 (width 512) | 512 / 2048 | not in config | | [cfg](https://huggingface.co/Qwen/Qwen4-35B-A3B/raw/main/config.json) |
| GLM-5.4 | 2026-12-23 | 744B / 40B | 256 | 8 | 1 | 2048 / 6144 | sigmoid, `noaux_tc` | model type `glm_loop` | [cfg](https://huggingface.co/zai-org/GLM-5.4-BF16/raw/main/config.json) |

Other facts about the model landscape
- The Raschka gallery lists 106 open-weight MoE or hybrid-MoE entries through 2026-12-25, with active-parameter share ranging from 2.4% (MiniMax M4, 2.74T / 66B, 2026-12-03) to 42.6% (Grok 2.5); most 2026 flagships sit at 3-6% active. — [LLM Architecture Gallery](https://www.sebastianraschka.com/llm-architecture-gallery/active-parameter-ratio/)
- DeepSeek-V4 (read directly) says of its MoE: "we still adopt the DeepSeekMoE ... architecture, with only minor adjustments from DeepSeek-V3". The adjustments are (1) affinity score changed "from Sigmoid(·) into Sqrt(Softplus(·))", (2) removal of "the constraint on the number of routing target nodes", and (3) replacing the dense FFNs in the first blocks with MoE layers using hash routing on the input token ID. No ablation is given for any of the three. — [DeepSeek-V4 report, arXiv 2606.19348](https://arxiv.org/abs/2606.19348)
- Kimi K3 moves from K2's 384 routed / 8 active / 1 shared to 896 / 16 / 2, with sigmoid scores, selection on score plus bias, and mixture weights renormalised over the selected experts with the bias excluded. — [Kimi K3, arXiv 2607.24653](https://arxiv.org/abs/2607.24653)
- Qwen3 (May 2025) states "Unlike Qwen2.5-MoE, the Qwen3-MoE design excludes shared experts" and adopts a global-batch load-balancing loss; yet the configs of Qwen3-Next (Sep 2025), Qwen3.5, Qwen3.6 and Qwen4 all carry a shared expert again. — [Qwen3 report, arXiv 2505.09388](https://arxiv.org/abs/2505.09388); [Qwen3-Next cfg](https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct/raw/main/config.json); [Qwen4 cfg](https://huggingface.co/Qwen/Qwen4-35B-A3B/raw/main/config.json)
- Llama 4 Maverick: "MoE layers use 128 routed experts and a shared expert. Each token is sent to the shared expert and also to one of the 128 routed experts", with alternating dense and MoE layers. This is the only 2025-2026 flagship found that ships top-1 routing. — [Meta blog, 5 Apr 2025](https://ai.meta.com/blog/llama-4-multimodal-intelligence/)
- LatentMoE (NVIDIA, Jan 2026) says it "has been adopted by the flagship Nemotron-3 Super and Ultra models"; the released configs confirm a `moe_latent_size` with 512 routed experts and top-22. Kimi K3 and ERNIE 5.5 Flash configs also carry latent-MoE fields. — [arXiv 2601.18089](https://arxiv.org/abs/2601.18089); [Nemotron 3 Ultra cfg](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16/raw/main/config.json); [ERNIE 5.5 cfg](https://huggingface.co/baidu/ERNIE-5.5-Flash-Preview/raw/main/config.json)
- The Li survey warns that cross-model figures "should not be treated as causal comparisons" because training data, token counts and evaluation settings differ. — [Li 2026](https://arxiv.org/abs/2608.08650)

### Inferences
- The DeepSeek-V3 recipe is the de facto standard. Of the 2026 configs that expose a score function, all but DeepSeek's own (now sqrt-softplus) use sigmoid. The Qwen line and gpt-oss expose no score field and are, as far as I recall their reference implementations, the softmax holdouts (not re-checked against code). No adopter's ablation showing sigmoid beats softmax at their scale was found, so the convergence looks like recipe inheritance rather than independent validation.
- Top-k and expert width have NOT converged. Shipped designs in 2026 span top-4 with experts as wide as the residual stream (Mistral Large 4, Trinity Large), top-6 (DeepSeek V4), top-8 (most), top-10 (Qwen3.5), top-16 (Kimi K3, Hy4-flash) and top-22 in a compressed latent space (Nemotron 3). This is a live, unresolved design axis with no public equal-budget comparison.
- The shared expert is contested in practice: Qwen removed it and then restored it, MiniMax added one between M2 and M3, while gpt-oss, MiMo and LongCat ship without one and Cohere ships four.
- Fixed per-token k remains the norm. Meituan's LongCat line is the only production family found with variable per-token compute.
- Hybrid backbones (Mamba-2, Gated DeltaNet, Kimi Delta Attention, convolution blocks) all keep a conventional FFN-MoE, so the MoE layer is being treated as a backbone-independent module.

### Gaps
- Closed frontier models: no primary disclosure of MoE configuration was found for Gemini 2.x/3.x, GPT-5.x or Claude. The only Google statement I know of is the March 2024 Gemini 1.5 report ([arXiv 2403.05530](https://arxiv.org/abs/2403.05530)), which I recall describing Gemini 1.5 Pro as a sparse MoE Transformer; I did not re-read it this session, and it gives no expert counts.
- Configs not retrieved: Mistral Large 3 (673B / 41B per the gallery; repo guess returned 404), MiniMax M4, Amazon Ergo, Muse Spark Open, Inkling, Ember-1. A secondary write-up claims a "Qwen3.8-2.4T-A95B" with 512 experts and 10+1 active; I could not find its config and treat it as unverified.
- Parameter totals marked "not verified" (Mixtral 8x22B, Arctic, Phi-3.5-MoE, MiniMax-Text-01, Hunyuan-Large, Grok-1) are known to me from memory only and are omitted rather than guessed.
- Training-time balancing is undocumented for most models. Only DeepSeek, Moonshot, Arcee, Meituan, Alibaba (Qwen3) and AI2 describe it in a report.
- Llama 4's router function and balancing are not disclosed in the blog. An arXiv document titled "The Llama 4 Herd" (2601.11659) shows its author field as "Redacted by arXiv" and its HTML returns 404, so I did not rely on it.
- Unexplained config fields that may indicate new designs: DeepSeek-V4.1's `dspark_*` expert fields, GLM-5.4's `glm_loop` model type, ERNIE 5.5's `moe_split_feature_routing`.

## What routing mechanisms exist and how do they compare?

### Takeaway
Dozens of routing mechanisms have been published, but production LLMs use almost exclusively token-choice top-k with a single linear router per layer; the alternatives (expert-choice, soft/differentiable, ReLU, recurrent or cross-layer, sequence-level budgets, subspace or cosine routers) have evidence only below about 2.5B active parameters and often fail to reproduce in later papers' baseline tables. Two production deviations matter: zero-computation experts for dynamic k (LongCat) and hash routing in the first layers (DeepSeek-V4).

### Cited Findings

Token-choice top-k and its score functions
- HISTORICAL (2017-2021): noisy top-k softmax gating (Shazeer), top-2 with stochastic second expert (GShard), top-1 (Switch). — [arXiv 1701.06538](https://arxiv.org/abs/1701.06538); [arXiv 2006.16668](https://arxiv.org/abs/2006.16668); [arXiv 2101.03961](https://arxiv.org/abs/2101.03961)
- The Li survey calls noisy top-k token-choice the "current backbone of large decoder MoE" because each token's routing depends only on its own state, which suits online autoregressive decoding; it says balanced assignment and expert-choice "did not displace Top-k in LLMs" for that reason. — [Li 2026](https://arxiv.org/abs/2608.08650)
- Softmax to sigmoid: DeepSeek-V2's config uses `scoring_func: softmax` without top-k renormalisation; DeepSeek-V3's uses `sigmoid` with renormalisation over the selected experts. — [V2 cfg](https://huggingface.co/deepseek-ai/DeepSeek-V2/raw/main/config.json); [V3 cfg](https://huggingface.co/deepseek-ai/DeepSeek-V3/raw/main/config.json)
- A May 2024 theory paper argues sigmoid gating is more sample-efficient than softmax gating in MoE (statistical setting, not LLM scale). — [arXiv 2405.13997](https://arxiv.org/abs/2405.13997)
- Sigmoid to sqrt(softplus): DeepSeek-V4 changes the score function again and gives no rationale or ablation. — [arXiv 2606.19348](https://arxiv.org/abs/2606.19348)
- Grok 2's config applies soft-capping to router logits (`router_logit_softcapping: 30`). — [cfg](https://huggingface.co/xai-org/grok-2/raw/main/config.json)

Is a learned router needed at all? (see the load-balancing question for the full evidence table)
- Self-Routing (Apr 2026) deletes the router and uses the last N coordinates of the hidden state as expert logits; at GPT-2-small scale (8 experts, top-2) it matches or beats the learned router on 3 of 5 metrics, and a frozen random projection is also competitive, while uniformly random routing is clearly worse. — [arXiv 2604.00421](https://arxiv.org/abs/2604.00421)
- DeepSeek-V4 uses hash routing on the input token ID in its first 3 MoE layers, at 1.6T scale. — [arXiv 2606.19348](https://arxiv.org/abs/2606.19348)

Cosine, low-rank, prototype and subspace routers
- HISTORICAL (Apr 2022): X-MoE identified representation collapse under linear routing and proposed routing in a low-dimensional, L2-normalised (cosine) space. — [arXiv 2204.09179](https://arxiv.org/abs/2204.09179)
- L2R (Jan 2026, v3 Sep 2026) argues linear routers suffer representation mismatch, angular concentration and scale-sensitive scoring; it routes in a low-rank latent space with a Lipschitz-controlled score and multiple anchors per expert, tested on an OLMoE-based model and a ViT. — [arXiv 2601.21349](https://arxiv.org/abs/2601.21349)
- Latent Prototype Routing (Jun 2025) treats routing as clustering and reports reducing the Gini coefficient of expert load from 0.70 to 0.035 on average and raising the min-max load ratio from 1e-6 to 0.70 across DeepSeek-V3, Qwen3-MoE and Mixtral. — [arXiv 2506.21328](https://arxiv.org/abs/2506.21328)
- STAR (Jun 2026, read directly) augments the linear gate with a principal subspace tracked online by the Generalized Hebbian Algorithm. Its pretraining test is small: 8 experts, top-1, 182M and 469M active parameters, 30B tokens. — [arXiv 2606.08814](https://arxiv.org/abs/2606.08814)
- A K-Means router (EMA centroids, cosine similarity, no learned parameters) reached the lowest load imbalance (MaxVio 0.037 vs 0.084 for loss-free balancing) at a 2.6% training-perplexity cost; the authors call it "a constructive test of the coupling view rather than a practical router". — [Routers Learn the Geometry of Their Experts, arXiv 2605.12476](https://arxiv.org/abs/2605.12476)

Expert-choice, balanced assignment and thresholds
- HISTORICAL: Expert Choice (2022) lets each expert take its top tokens, fixing load exactly and allowing a variable number of experts per token; BASE (2021) solves a balanced assignment. — [arXiv 2202.09368](https://arxiv.org/abs/2202.09368); [arXiv 2103.16716](https://arxiv.org/abs/2103.16716)
- OLMoE (2024) found token choice beat expert choice at equal token budget, although expert choice was about 20% faster (29,400 vs 24,400 tokens/s/device). — [arXiv 2409.02060](https://arxiv.org/abs/2409.02060)
- Expert Threshold routing (Mar 2026) states "EC routing fundamentally violates causality, making it unsuitable for autoregressive language models", and replaces batch-level top-k with a per-expert EMA threshold ("EC over an infinitely large batch"). At up to 2.4B parameters on FineWeb-Edu it reports cross-entropy 2.620 vs 2.687 for token-choice with auxiliary loss, described as equal quality with 1.6x fewer tokens. Expert choice is batch-size sensitive: 2.910 at a 2k-token batch vs 2.843 at 512k. — [arXiv 2603.11535](https://arxiv.org/abs/2603.11535)
- Disagreement: in STAR's own table at 182M active, expert choice (avg 40.13) and ReMoE (39.94) both score below standard top-1 MoE (40.65). — [arXiv 2606.08814](https://arxiv.org/abs/2606.08814)

Differentiable and soft routing
- HISTORICAL: DSelect-k (2021) gave a differentiable k-sparse gate; Soft MoE (2023) replaced hard routing with soft token mixing in vision. — [arXiv 2106.03760](https://arxiv.org/abs/2106.03760); [arXiv 2308.00951](https://arxiv.org/abs/2308.00951)
- The Cai et al. survey notes that for soft token merging, "merging input tokens complicates its application in auto-regressive decoders". — [arXiv 2407.06204](https://arxiv.org/abs/2407.06204)
- Lory (May 2024) makes autoregressive MoE fully differentiable by merging expert parameters with segment-level routing. — [arXiv 2405.03133](https://arxiv.org/abs/2405.03133)
- ReMoE (Dec 2024, ICLR 2025) replaces top-k plus softmax with a ReLU gate whose sparsity is regularised toward 1 - k/E, and claims gains over top-k across 182M-978M active parameters, 4-128 experts and granularity 1-64. — [arXiv 2412.14711](https://arxiv.org/abs/2412.14711)
- DirMoE (Feb 2026, ICLR 2026) builds a differentiable router on a Dirichlet variational autoencoder with Gumbel-Sigmoid selection. — [arXiv 2602.09001](https://arxiv.org/abs/2602.09001)
- Dense backpropagation ("Default MoE", Apr 2025) keeps sparse forward computation but gives the router a dense gradient signal. — [arXiv 2504.12463](https://arxiv.org/abs/2504.12463)
- Li's assessment: for Soft MoE and Lory, "system advantages have not yet been proven on ultra-large-scale decoder and low-latency EP". — [Li 2026](https://arxiv.org/abs/2608.08650)

Dynamic k (adaptive number of experts per token)
- 2024 proposals: threshold on cumulative gate mass ([Harder Tasks Need More Experts, arXiv 2403.07652](https://arxiv.org/abs/2403.07652)); null experts ([AdaMoE, arXiv 2406.13233](https://arxiv.org/abs/2406.13233)); auto-tuned expert count and k ([DynMoE, arXiv 2405.14297](https://arxiv.org/abs/2405.14297), whose authors note the adaptive process is not yet efficient enough); token-importance-based allocation ([DA-MoE, arXiv 2409.06669](https://arxiv.org/abs/2409.06669)); zero-computation experts ([MoE++, arXiv 2410.07348](https://arxiv.org/abs/2410.07348)).
- Production: LongCat-Flash routes top-12 over 512 FFN experts plus 256 identity experts, with a PID controller steering the average real-expert count; activated parameters range 18.6B-31.3B per token, the average count converged within about 20B tokens, and per-token standard deviation stayed around 3. The zero-expert variant showed lower validation loss than a fixed top-8 baseline at matched compute (curves only, no numbers). — [arXiv 2509.01322](https://arxiv.org/abs/2509.01322)
- SeqTopK (Nov 2025, v2 Mar 2026) moves the budget to the sequence (top T·K over all tokens), claims under 1% overhead, compatibility with pretrained MoEs and gains up to 16.9% under higher sparsity. — [arXiv 2511.06494](https://arxiv.org/abs/2511.06494)
- DynaMoE (Mar 2026, single author) selects experts above a gate percentile with min/max bounds and varies capacity across layers. — [arXiv 2603.01697](https://arxiv.org/abs/2603.01697)
- Li on dynamic compute: "Constraining average training FLOPs does not guarantee tail latency"; average budget, variance and P99 must be controlled together, and closed-loop joint control of routing and compute budget is listed as unsolved. — [Li 2026](https://arxiv.org/abs/2608.08650)

Sequence-level and task-level routing
- HISTORICAL (Sep 2021): Task-level MoE routes whole tasks to experts so a small sub-network can be extracted at inference. — [arXiv 2110.03742](https://arxiv.org/abs/2110.03742)
- Fan et al. (Feb 2024, ICLR 2024) compared token-level and sequence-level routing and also reported a frozen, randomly initialised router performing comparably to a learned one. — [arXiv 2402.13089](https://arxiv.org/abs/2402.13089)

Hierarchical and group-limited routing
- DeepSeek-V2 and V3 restrict each token's experts to a few device groups (`topk_group` 3 and 4) to bound communication; Li notes this "can exclude the semantically best expert". DeepSeek-V4 removed the restriction. — [V2 cfg](https://huggingface.co/deepseek-ai/DeepSeek-V2/raw/main/config.json); [Li 2026](https://arxiv.org/abs/2608.08650); [arXiv 2606.19348](https://arxiv.org/abs/2606.19348)
- MoHGE (Apr 2026) uses two-level routing: a group gate picks top groups of same-size experts, then an expert gate picks within them. — [arXiv 2604.23108](https://arxiv.org/abs/2604.23108)

Routers conditioned on earlier layers; global and cross-layer routing
- RMoE (Aug 2024, ICLR 2025) shares a GRU across layers so each layer's routing depends on earlier routing decisions. — [arXiv 2408.06793](https://arxiv.org/abs/2408.06793)
- PathMoE (Apple, Mar 2026) argues independent routing gives N^L possible expert paths, far more than data can cover, and shares router parameters within blocks of consecutive layers (best block size 4). At 16.2B total / 2.13B active (64 experts, top-6) it wins 10 of 12 tasks (avg 50.34% vs 48.39%) and trains without any balance loss. Its reproduced recurrent-router baseline barely moves from independent routing (47.84% vs 47.53% at 0.9B). Stated limitation: "preliminary experiments show no benefit for expert-choice routing". — [arXiv 2603.18297](https://arxiv.org/abs/2603.18297)
- GMoE (ACL 2026, read directly) shares a pool of Global Experts across all layers plus one Local Expert per layer, with a GRU-based global router that propagates routing logits. Limitations stated: experiments only "up to 1.9B parameters trained on 50B tokens", and the logit propagation requires an MoE layer in every block, which "deviates from the conventional practice of interleaving MoE layers". — [GMoE, ACL 2026](https://aclanthology.org/2026.acl-long.2065.pdf)
- Chain-of-Experts (Jun 2025) lets experts within a layer communicate sequentially rather than in parallel. — [arXiv 2506.18945](https://arxiv.org/abs/2506.18945)

Routing quality diagnostics
- Counterfactual routing analysis (May 2026): on "fragile" tokens in hard reasoning, the router's chosen route was the best of 33 evaluated equal-compute routes only 0.8% of the time for Qwen3-30B-A3B (final layer, MATH Level-5); the best sampled route raised next-token probability by 20.4 points (11.8-24.9 points across gpt-oss-20b, DeepSeek-V2-Lite, OLMoE). The authors attribute this to a "counterfactual blind spot": the LM loss scores only the executed route and balance losses see only aggregates. A router-only fix changed little, and they call it "a minimal existence check rather than ... a routing improvement method". — [arXiv 2605.07260](https://arxiv.org/abs/2605.07260)
- DeepSeek-V4's Anticipatory Routing computes routing indices with parameters from an earlier step (θ at t − Δt) to decouple backbone and router updates; it is switched on only when a loss spike is detected. — [arXiv 2606.19348](https://arxiv.org/abs/2606.19348)

### Inferences
- The only routing ideas that crossed from papers to shipped models in 2025-2026 are those that leave per-token causality and the single linear router intact: bias terms for balance, zero-computation experts, latent projection, and hash routing. Anything that needs batch-level decisions (expert choice, sequence top-k) or changes the expert-parallel communication pattern has not shipped.
- Several "better router" papers are not reproduced by later papers' baselines (ReMoE and expert choice in STAR's table; the recurrent router in PathMoE's table). Router comparisons appear highly sensitive to scale, expert count, top-k and batch size.
- The counterfactual result suggests a different target than "better balance": routers are well calibrated on easy tokens and nearly uninformative on hard ones. No training objective yet exploits this.
- Cross-layer path structure (PathMoE, GMoE, RMoE) is the mechanism family with the largest claimed gains that has no production adoption and no test above about 16B total parameters.

### Gaps
- No public head-to-head of softmax vs sigmoid vs sqrt-softplus scoring at any scale was found; one search specifically for a sigmoid-vs-softmax router ablation returned nothing.
- No paper was found evaluating hash routing in early layers as a deliberate design choice against learned routing there; DeepSeek-V4 gives no numbers.
- SeqTopK's and Expert Threshold routing's limitation sections were not reachable (abstract or truncated page only), so their batch-dependence and latency caveats are partly my reading, not the authors' statements.
- I found no confirmed NeurIPS 2026 routing papers through search and nothing dated November-December 2026 on routing; coverage of the last quarter of 2026 is thin and may be incomplete.
- An ICLR 2026 paper titled "Coupling Experts and Routers in Mixture-of-Experts via an Auxiliary Loss" surfaced in a search snippet only; I did not verify it.

## How is load balancing done, what are the failure modes, and does learned routing beat random or fixed routing?

### Takeaway
Balancing has moved from auxiliary losses toward gradient-free bias controllers (sign update, then momentum/tanh, PID, and quantile-based), yet the three labs that trained at 400B-2.8T in 2026 all report that routing-linked instability or collapse still occurred and that their fixes are not understood. Whether learned routing beats fixed or random routing is unresolved: small-scale studies repeatedly find frozen-random, hash or parameter-free routers competitive, while uniformly random assignment is clearly worse.

### Cited Findings

Balancing mechanisms
- HISTORICAL: importance and load losses (Shazeer 2017); auxiliary balance loss with expert capacity and overflow (GShard 2020); simplified auxiliary loss with capacity factor and token dropping (Switch 2021); router z-loss (ST-MoE 2022); balanced assignment (BASE 2021). — [arXiv 1701.06538](https://arxiv.org/abs/1701.06538); [arXiv 2006.16668](https://arxiv.org/abs/2006.16668); [arXiv 2101.03961](https://arxiv.org/abs/2101.03961); [arXiv 2202.08906](https://arxiv.org/abs/2202.08906); [arXiv 2103.16716](https://arxiv.org/abs/2103.16716)
- Auxiliary-loss-free balancing (Aug 2024): a per-expert bias added to routing scores is nudged up for under-used and down for over-used experts, outside the gradient path. DeepSeek-V3 adopted it with a small sequence-wise balance loss as a safeguard. — [arXiv 2408.15664](https://arxiv.org/abs/2408.15664); [arXiv 2412.19437](https://arxiv.org/abs/2412.19437)
- DeepSeek-V4 keeps this with "bias update speed" 0.001 and sequence-wise loss weight 0.0001 "to avoid extreme imbalance within single sequences". — [arXiv 2606.19348](https://arxiv.org/abs/2606.19348)
- Global-batch balance loss (Jan 2025): computing the balance loss over the global batch rather than each micro-batch; adopted by Qwen3 "to encourage expert specialization". — [arXiv 2501.11873](https://arxiv.org/abs/2501.11873); [arXiv 2505.09388](https://arxiv.org/abs/2505.09388)
- SMEBU (Arcee, Feb 2026): replaces the sign-based bias update with a tanh soft-clamped, momentum-smoothed update. — [arXiv 2602.17004](https://arxiv.org/abs/2602.17004)
- PID-controlled bias (Meituan, Sep 2025). — [arXiv 2509.01322](https://arxiv.org/abs/2509.01322)
- Quantile Balancing (Moonshot, Jul 2026): the next step's bias for each expert is set from a quantile of score margins (computed from histograms with "a few hundred bins per expert"), applied one step later so a batch is never routed with a bias derived from itself, and frozen at inference. Motivation: balancing about 10^3 experts "exceeds the regime in which existing auxiliary-loss-free bias updates remain well behaved". — [arXiv 2607.24653](https://arxiv.org/abs/2607.24653)
- Per-expert EMA thresholds give balance in expectation with no auxiliary loss and no batch dependence. — [Expert Threshold routing, arXiv 2603.11535](https://arxiv.org/abs/2603.11535)
- Balance by initialisation and optimiser (ICML 2026 workshop): routing balance at initialisation depends on hidden-state diversity; 1/√L depth scaling improves it and Muon preserves it during training through orthogonalised updates. DeepSeek-V4 trains with Muon. — [Wang, Hayou, Nalisnick, ICML 2026](https://icml.cc/virtual/2026/72451); [arXiv 2606.19348](https://arxiv.org/abs/2606.19348)
- Balance moved to the runtime: Kimi K3's MoonEP guarantees balanced device load with dynamically replicated experts regardless of routing skew. Li: "The optimal boundary between weak constraints in training and strong equilibrium at runtime remains undetermined." — [arXiv 2607.24653](https://arxiv.org/abs/2607.24653); [Li 2026](https://arxiv.org/abs/2608.08650)
- Balance-loss alternatives in the router itself: similarity-preserving routers ([arXiv 2506.14038](https://arxiv.org/abs/2506.14038)), Latent Prototype Routing ([arXiv 2506.21328](https://arxiv.org/abs/2506.21328)), and memory buffers of each expert's long-term preferences ([ACL 2026 Findings](https://aclanthology.org/2026.findings-acl.857.pdf), snippet only).

Does the balance loss hurt? (contested)
- Against the auxiliary loss: it injects input-directed gradients into every router vector whether or not the expert was selected, making router directions "nearly three times more similar" (mean off-diagonal cosine 0.57-0.63 vs 0.13-0.32 under bias-only balancing). But the perplexity difference is tiny: 15.09 (aux loss) vs 15.01 (loss-free), with load violation 0.526 vs 0.084. — [arXiv 2605.12476](https://arxiv.org/abs/2605.12476)
- Against: a "Standing Committee" of routed experts captures most routing mass across domains even in models that have shared experts; the authors suggest balance losses "may be working against the model's natural optimization path". — [arXiv 2601.03425](https://arxiv.org/abs/2601.03425)
- Nuanced (read directly): the balance loss provably pushes the router to suppress hidden-state directions shared across tokens, which preserves routing diversity; applied on small micro-batches, shared directions change batch to batch and the router cannot find informative directions, a proposed explanation for specialisation collapse under small-batch balancing. — [Myth of Expert Specialization, arXiv 2604.09780](https://arxiv.org/abs/2604.09780)
- Scope matters most: Amazon's MoE Routing Testbed identifies "balancing scope" as "the crucial factor" for specialisation with high utilisation, and says this generalises to models 35x larger. — [arXiv 2604.07030](https://arxiv.org/abs/2604.07030)
- Small-scale null result: token-choice with and without auxiliary loss reach the same loss (2.892 vs 2.893), but the auxiliary-loss model scores lower on the downstream CORE metric (15.89 vs 17.98). — [arXiv 2603.11535](https://arxiv.org/abs/2603.11535)
- OLMoE: without the balance loss, tokens collapsed onto one expert early and others became "dead weights"; yet dropping it during later adaptation scored slightly better. — [arXiv 2409.02060](https://arxiv.org/abs/2409.02060)
- PathMoE and Self-Routing both train without any balance loss and report no collapse at their scales. — [arXiv 2603.18297](https://arxiv.org/abs/2603.18297); [arXiv 2604.00421](https://arxiv.org/abs/2604.00421)
- The 2025 Zhang et al. survey calls the choice of balance coefficient "an open trade-off in large-scale MoE design" and warns "enforcing balance may degrade expert specialization or routing accuracy". — [arXiv 2507.11181](https://arxiv.org/abs/2507.11181)

Failure modes
- Expert collapse despite loss-free balancing (Trinity Large, 400B): usage was balanced early, then drifted; "MaxVio would remain stable and then experience a sudden climb as the experts collapsed". Lowering the learning rate, removing weight decay on norms and raising the norm epsilon each helped only briefly. Six changes were then applied at once, and "we did not have time to run controlled ablations to attribute stabilization to any individual change". A z-loss weight of 1e-4 destabilised training; 1e-6 was used. — [arXiv 2602.17004](https://arxiv.org/abs/2602.17004)
- Routing-driven loss spikes (DeepSeek-V4, read directly): "the occurrence of spikes is consistently tied to outliers in the MoE layers, and the routing mechanism itself appears to exacerbate the emergence of these outliers". Fixes were Anticipatory Routing and SwiGLU clamping (linear part clamped to [-10, 10], gate capped at 10); "their underlying principles remain insufficiently understood". — [arXiv 2606.19348](https://arxiv.org/abs/2606.19348)
- Exploding activations in the routed branch (Kimi K3, 2.8T): the latent routed path chains nearly four matrix multiplications and "produces exploding internal activations in the routed branch"; fixed with an RMSNorm after expert aggregation and a soft-capped activation (SiTU-GLU). — [arXiv 2607.24653](https://arxiv.org/abs/2607.24653)
- HISTORICAL: routing fluctuation, where a token's target expert keeps changing during training (StableMoE, 2022); representation collapse toward expert centroids (X-MoE, 2022). — [arXiv 2204.08396](https://arxiv.org/abs/2204.08396); [arXiv 2204.09179](https://arxiv.org/abs/2204.09179)
- Router saturation (OLMoE): about 60% of top-8 choices match the final checkpoint after 1% of pretraining and about 80% by 40%, with layer 0 saturating more slowly. — [arXiv 2409.02060](https://arxiv.org/abs/2409.02060)
- Redundant experts: the Zhang survey cites experts that "converge to nearly identical representations, with similarity scores exceeding 99%". — [arXiv 2507.11181](https://arxiv.org/abs/2507.11181)
- Hidden-state collapse causes router collapse: "When hidden states collapse, the router collapses with them" (pre-norm depth effect). — [ICML 2026 workshop](https://icml.cc/virtual/2026/72451)
- Inference-time "router collapse" in a shipped model (read directly): in later layers of gpt-oss-20b, unrelated prompts activate identical expert sets during prefilling; keeping only the top-12 experts in the last two layers changes prompt-only NLL by under 10%, though the pruned experts matter once generation starts. Not observed in ERNIE-4.5-21B-A3B. — [arXiv 2604.09780](https://arxiv.org/abs/2604.09780)
- Load imbalance in existing MoE models: a baseline Gini coefficient of expert load of 0.70 on average is reported for experiments on DeepSeek-V3, Qwen3-MoE and Mixtral (abstract only; I did not check whether this was measured on the released checkpoints or on retrained variants). — [arXiv 2506.21328](https://arxiv.org/abs/2506.21328)

Learned vs random or fixed routing

| Study | Date | Scale | Finding | Source |
|---|---|---|---|---|
| Hash Layers | HISTORICAL 2021 | small LMs | fixed hash on tokens is a competitive routing scheme | [arXiv 2106.04426](https://arxiv.org/abs/2106.04426) |
| THOR | HISTORICAL 2021 | translation | gating "does not work better than randomly routing inputs to experts" | [arXiv 2110.04260](https://arxiv.org/abs/2110.04260) |
| V-MoE | HISTORICAL 2021 | vision | replacing learned routers with random ones hurt | [arXiv 2106.05974](https://arxiv.org/abs/2106.05974) |
| Dikkala et al. | HISTORICAL 2023 | theory + small | learned routers recover cluster structure and help | [EMNLP 2023](https://aclanthology.org/2023.emnlp-main.583.pdf) |
| Fan et al. | Feb 2024 | small LMs | frozen random-init router comparable to learned | [arXiv 2402.13089](https://arxiv.org/abs/2402.13089) |
| Self-Routing | Apr 2026 | GPT-2 small, 8 experts, top-2 | learned 38.5 / fixed random projection 38.9 / parameter-free 39.0 / uniformly random 32.8 (HellaSwag); dense baseline 33.3 | [arXiv 2604.00421](https://arxiv.org/abs/2604.00421) |
| Routers Learn Geometry | May 2026 | 64 experts, top-6, about 50B tokens | parameter-free K-Means router costs 2.6% perplexity, so "learned routers use degrees of freedom beyond centroid position" | [arXiv 2605.12476](https://arxiv.org/abs/2605.12476) |
| Counterfactual routing | May 2026 | Qwen3-30B-A3B, gpt-oss-20b and others | learned route is near-optimal on confident tokens, almost never best on fragile ones | [arXiv 2605.07260](https://arxiv.org/abs/2605.07260) |
| DeepSeek-V4 | Jun 2026 | 284B and 1.6T | ships hash routing in first 3 MoE layers, learned elsewhere, no ablation | [arXiv 2606.19348](https://arxiv.org/abs/2606.19348) |

- The Zhang survey lists as an open question whether adaptive routing is needed at all, and adds that in LibMoE's benchmark different MoE algorithms reached similar averages, so "the choice of the MoE algorithm may be less critical than previously assumed". — [arXiv 2507.11181](https://arxiv.org/abs/2507.11181); [LibMoE, arXiv 2411.00918](https://arxiv.org/abs/2411.00918)
- The Amazon testbed paper notes routing methods "often perform similarly at small scale", which may not predict large-scale behaviour. — [arXiv 2604.07030](https://arxiv.org/abs/2604.07030)

### Inferences
- The consistent pattern across studies is: content-dependent but unlearned routing (frozen projection, hash, hidden-state slice, centroids) is roughly as good as a learned linear router at small scale, while content-independent random routing is clearly worse. What is missing is the same comparison at 256+ experts, top-8+, and trillions of tokens.
- The balance-controller progression (sign, momentum/tanh, PID, quantile) is engineering iteration without a shared theory. Each lab invented its own controller after hitting instability, and none compared against the others.
- Three independent frontier reports now tie training instability to the routing/expert feedback loop itself (outliers amplified by routing, sudden MaxVio climbs, exploding routed-branch activations). This is the clearest instance of an acknowledged, unexplained, high-stakes problem in the area.
- The auxiliary-loss debate may be mis-framed: measured loss differences between aux-loss and loss-free balancing are small, while scope (micro-batch vs global) and downstream behaviour differ more. "Which statistic is balanced over which population" looks more important than "loss vs bias".
- The gpt-oss prefill collapse (and, if the Latent Prototype Routing baseline figures do refer to released checkpoints, those too) suggests balance achieved during pretraining does not carry over to deployment distributions, an under-studied gap.

### Gaps
- No controlled comparison of sign-based, SMEBU, PID and quantile bias controllers was found.
- No study was found that tests learned vs frozen/hash routing at production expert counts and token budgets.
- The body of the MoE Routing Testbed paper (which four balancing approaches, exact scales) could not be fetched; only the abstract is reflected.
- Details of the global-batch balance loss paper (2501.11873) are taken from how Qwen3 and the "Myth" paper describe it, not from a direct read.
- Kimi K3's later sections (appendix on Quantile Balancing error bounds, any ablations) were truncated; no numeric ablation of Quantile Balancing was seen.

## What expert design variations exist?

### Takeaway
Expert design in shipped models has changed along three axes only: finer granularity, an always-on shared expert, and (in 2026) a compressed latent space for the routed path; zero-computation experts are the single shipped form of heterogeneity. Attention-level MoE, heterogeneous expert sizes, cross-layer shared experts, low-rank or factorised experts and dynamic depth all remain research-scale, with the largest tests around 14-16B total parameters.

### Cited Findings

Fine-grained experts
- DeepSeekMoE (Jan 2024) splits experts into many narrower ones; a Feb 2024 scaling-law study treats granularity as a tunable hyperparameter. — [arXiv 2401.06066](https://arxiv.org/abs/2401.06066); [arXiv 2402.07871](https://arxiv.org/abs/2402.07871)
- OLMoE: going from 8 to 32 experts gave roughly 10% gains on HellaSwag and MMLU at about 130B tokens; 32 to 64 gave only 1-2%, i.e. diminishing returns. — [arXiv 2409.02060](https://arxiv.org/abs/2409.02060)
- Shipped expert-width to d_model ratios in 2025-2026 range from 0.19 (Qwen3-30B: 768/2048) and 0.25 (Qwen3-Next, Qwen3.6, Qwen4: 512/2048) up to 1.0 (gpt-oss, Trinity Large, Mistral Large 4) and 2.0 (Grok 2). — [Qwen3-30B cfg](https://huggingface.co/Qwen/Qwen3-30B-A3B/raw/main/config.json); [Mistral Large 4 cfg](https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B/raw/main/config.json); [Grok 2 cfg](https://huggingface.co/xai-org/grok-2/raw/main/config.json)
- Extreme granularity: "Mixture of A Million Experts" (Jul 2024) retrieves from over a million single-neuron experts. Li says for million-expert designs weight I/O, small matrix multiplies and retrieval overhead "still limit industrial deployment". — [arXiv 2407.04153](https://arxiv.org/abs/2407.04153); [Li 2026](https://arxiv.org/abs/2608.08650)

Latent-space experts
- LatentMoE (NVIDIA, Jan 2026): tokens are down-projected from d to a latent width ℓ; routed experts work in the latent space while the router and shared expert stay at full width; expert count and top-k are both scaled by α = d/ℓ. At 95B total / about 8.4B active and 300B tokens: MMLU 62.23 vs 58.95 and MMLU-Pro 34.91 vs 29.26 against a standard MoE. Quality held only for α ≤ 4; shrinking d without adding experts caused "significant quality degradation". Hyperparameters were those tuned for the baseline; no seeds or error bars; trillion-scale results are simulator projections. Throughput was reported as "only up to 6%" lower, but the table shows about 12% lower at concurrency 1 (181.6 vs 206.6 tokens/s/GPU). — [arXiv 2601.18089](https://arxiv.org/abs/2601.18089)
- Kimi K3's "Stable LatentMoE" adds RMSNorm between expert aggregation and up-projection, a soft-capped activation, and Quantile Balancing; it uses latent width 3584 for d = 7168 (0.5x). — [arXiv 2607.24653](https://arxiv.org/abs/2607.24653)
- Multi-Head LatentMoE with Head Parallel (ICML 2026) splits each MoE layer into independent smaller MoE modules so all-to-all communication happens before routing, giving O(1) communication in k; tested on 10B tokens only, with speedups reported as 1.61x (v1) and 1.08-1.11x (later versions, different configurations). Li: it "should be treated as a research frontier, not as a mainstream replacement". — [arXiv 2602.04870](https://arxiv.org/abs/2602.04870); [Li 2026](https://arxiv.org/abs/2608.08650)
- Apr 2024: Multi-Head MoE split each token into sub-tokens routed to different experts. — [arXiv 2404.15045](https://arxiv.org/abs/2404.15045)

Shared / always-on experts
- OLMoE tested a shared expert and found it "slightly worse" than two routed experts, noting it cuts expert combinations per layer from 35,960 to 4,495; it shipped without one. — [arXiv 2409.02060](https://arxiv.org/abs/2409.02060)
- Qwen3 dropped shared experts; Qwen3-Next and later restored one. Most 2026 models ship exactly one; Kimi K3 ships two; Cohere Command A+ ships four combined by averaging; Grok 2 uses a residual dense FFN. — [arXiv 2505.09388](https://arxiv.org/abs/2505.09388); [Kimi K3 cfg](https://huggingface.co/moonshotai/Kimi-K3/raw/main/config.json); [Command A+ cfg](https://huggingface.co/CohereLabs/command-a-plus-05-2026-bf16/raw/main/config.json); [Grok 2 cfg](https://huggingface.co/xai-org/grok-2/raw/main/config.json)
- A 2025 attribution study reports shared experts handle general tasks while routed experts specialise, and that a deep model with shared experts tolerates expert failures better than shallow OLMoE (search snippet only). — [arXiv 2505.24593](https://arxiv.org/abs/2505.24593)
- A committee of always-used routed experts emerges even when shared experts exist. — [arXiv 2601.03425](https://arxiv.org/abs/2601.03425)
- Li lists "shared vs emergent" (shared expert; no shared with global loss; no shared with loss-free balancing) as a needed equal-budget ablation that has not been run. — [Li 2026](https://arxiv.org/abs/2608.08650)

Heterogeneous experts
- HMoE (Aug 2024; EMNLP 2025) uses experts of different sizes with a penalty favouring small ones; the naive version did not beat standard MoE without that guidance. — [arXiv 2408.10681](https://arxiv.org/abs/2408.10681)
- Grove MoE (Aug 2025) introduces "adjugate experts" of varying sizes. — [arXiv 2508.07785](https://arxiv.org/abs/2508.07785)
- MoHGE (Apr 2026): same-size experts within a group, different sizes across groups, placed so each GPU holds similar total parameters. Pretrained at 1B, 3B and 14B on about 0.58T tokens; at 14B it uses 14.12B vs 16.76B total parameters and scores slightly higher on all seven benchmarks (MMLU 31.62 vs 31.18). The abstract's "roughly 20% fewer parameters" is about 16% by the paper's own table; inference was slightly slower on GSM8K; the reproduced HMoE was close to MoHGE at 3B. — [arXiv 2604.23108](https://arxiv.org/abs/2604.23108)
- Zero-computation experts are the shipped form of heterogeneity (LongCat-Flash: 256 identity experts beside 512 FFN experts; LongCat-2.0/2.5: 128 beside 768). — [LongCat-Flash cfg](https://huggingface.co/meituan-longcat/LongCat-Flash-Chat/raw/main/config.json); [LongCat-2.5 cfg](https://huggingface.co/meituan-longcat/LongCat-2.5/raw/main/config.json)
- Li: heterogeneous experts make "heterogeneous GEMMs, capacity planning, and load metrics" harder and are "not yet converged". — [Li 2026](https://arxiv.org/abs/2608.08650)

MoE in attention
- HISTORICAL: SwitchHead (Dec 2023) applies MoE to attention projections and computes up to 8x fewer attention matrices. — [arXiv 2312.07987](https://arxiv.org/abs/2312.07987)
- MoH (Oct 2024) treats attention heads as experts; BAM (Aug 2024) upcycles attention parameters into MoE as well as FFNs; MoEUT (May 2024) combines MoE with shared-layer Universal Transformers. — [arXiv 2410.11842](https://arxiv.org/abs/2410.11842); [arXiv 2408.08274](https://arxiv.org/abs/2408.08274); [arXiv 2405.16039](https://arxiv.org/abs/2405.16039)
- UMoE (May 2025, NeurIPS 2025 spotlight) states that existing attention-MoE layers need specialised implementations and underperform FFN-MoE, reformulates attention to expose an FFN-like structure, and shares experts between attention and FFN. — [arXiv 2505.07260](https://arxiv.org/abs/2505.07260)
- Li lists MoE attention among branches that have "not yet converged", citing KV-cache complexity and tail latency. No shipped 2025-2026 config inspected shows attention-level experts. — [Li 2026](https://arxiv.org/abs/2608.08650)

Cross-layer shared, factorised and communicating experts
- GMoE (ACL 2026): global experts reused across all layers. — [GMoE](https://aclanthology.org/2026.acl-long.2065.pdf)
- CartesianMoE (Oct 2024): experts formed by Cartesian-product routing over sub-experts to share knowledge. — [arXiv 2410.16077](https://arxiv.org/abs/2410.16077)
- Chain-of-Experts (Jun 2025): sequential expert communication within a layer. — [arXiv 2506.18945](https://arxiv.org/abs/2506.18945)
- Li on cross-layer global experts: scheduling, caching and inter-layer interference need verification and there is "still a lack of evidence for very large-scale training". — [Li 2026](https://arxiv.org/abs/2608.08650)

MoE with non-attention or hybrid backbones
- Jan-Feb 2024: MoE-Mamba and BlackMamba combined MoE with state-space models. — [arXiv 2401.04081](https://arxiv.org/abs/2401.04081); [arXiv 2402.01771](https://arxiv.org/abs/2402.01771)
- Shipped hybrids by 2026: Mamba-2 + attention + MoE (Nemotron 3 family), Gated DeltaNet + attention + MoE (Qwen3-Next, Qwen3.5, Qwen3.6, Qwen4), Kimi Delta Attention + MoE (Kimi Linear, Kimi K3), convolution blocks + MoE (LFM2). — [gallery](https://www.sebastianraschka.com/llm-architecture-gallery/active-parameter-ratio/); [Nemotron 3, arXiv 2512.20856](https://arxiv.org/abs/2512.20856); [Nemotron-H, arXiv 2504.03624](https://arxiv.org/abs/2504.03624)
- LatentMoE reports the same relative gains on a hybrid Mamba-attention MoE trained on 1T tokens (MMLU 72.11 vs 70.10). — [arXiv 2601.18089](https://arxiv.org/abs/2601.18089)

Where MoE layers are placed, and expert precision
- Placement varies: Llama 4 Maverick alternates dense and MoE layers; DeepSeek-V3, GLM-5 and MiniMax M3 keep the first 3 layers dense; Trinity Large keeps 6 dense (raised from 3 during troubleshooting); DeepSeek-V4 makes every layer MoE but hash-routes the first 3. — [Meta blog](https://ai.meta.com/blog/llama-4-multimodal-intelligence/); [arXiv 2602.17004](https://arxiv.org/abs/2602.17004); [arXiv 2606.19348](https://arxiv.org/abs/2606.19348)
- DeepSeek-V4 trains routed expert weights with FP4 quantisation-aware training; ERNIE 5.5's config lists MXFP4 experts. — [arXiv 2606.19348](https://arxiv.org/abs/2606.19348); [ERNIE 5.5 cfg](https://huggingface.co/baidu/ERNIE-5.5-Flash-Preview/raw/main/config.json)

### Inferences
- "How many experts, how wide, how many active" is the central unsettled expert-design question. LatentMoE offers the only published argument (keep bandwidth and communication fixed, maximise the number of expert combinations), and shipped models contradict each other on it.
- The shared expert's role may be partly substitutable: evidence that a "standing committee" forms among routed experts anyway, plus OLMoE's negative result and Qwen's reversal, suggest the benefit depends on scale, depth or balancing method. Nobody has published the equal-budget test.
- Early layers are treated as special by almost everyone (dense, or hash-routed), consistent with OLMoE's observation that layer 0 routing saturates differently, but there is no published study of why or of what the best treatment is.
- Heterogeneity has only succeeded in its degenerate form (identity experts). Size-heterogeneous experts show small gains at 14B and unresolved systems costs.
- Experts are becoming a quantisation target of their own (FP4 routed experts), which couples expert design to numeric-precision robustness; no paper found studies how granularity or latent width interacts with low-precision experts.

### Gaps
- MoE built from LoRA-like low-rank experts: I did not research this (the Li survey explicitly excludes MoE-LoRA, and fine-tuning is out of scope); no sourced findings are offered.
- Dynamic-depth experts (experts of different depths, or looped/recurrent-depth MoE): no primary source found. Hints only: the gallery notes Inkling 2 Mini repeats its middle layers, and GLM-5.4's config type is `glm_loop`; neither was verified as an MoE-depth mechanism.
- UMoE's numeric results and limitations were not read (abstract only).
- Grove MoE's design was seen only through its title and a search snippet.
- No equal-budget public ablation of latent ratio α above 4, or of shared-expert count (0/1/2/4), was found.

## Which architecture and routing questions do recent authors name as open, and where do papers and production disagree?

### Takeaway
Authors of 2025-2026 surveys and frontier technical reports converge on a short list of open problems: routing/training stability at high sparsity, the balance-versus-specialisation trade-off and its proper scope, whether learned routing is needed, dynamic compute with latency guarantees, router behaviour after pretraining, and the absence of equal-budget ablations. Production practice diverges from academic recommendations on almost every routing innovation: labs ship simple linear top-k routers with bias controllers, while most proposed routers are validated at a scale two to three orders of magnitude smaller.

### Cited Findings

Open problems named by surveys
- Li (Aug 2026) lists: (1) the unit of specialisation may be cross-layer expert groups or co-activation patterns, not single experts; (2) "The optimal sparsity is not a pure model constant, but the model-hardware joint scaling law"; (3) where to draw the line between training-time balance constraints and runtime balancing; (4) dynamic compute with tail-latency control; (5) post-training router stability: whether to keep balance updates, replay routing, or freeze routers during SFT and RL, with routing drift measured per stage; (6) structured-communication MoE unvalidated at trillion scale; (7) "there is no unique" next-generation structure. — [Li 2026](https://arxiv.org/abs/2608.08650)
- Li also states "cross-model benchmark cannot identify architectural contributions" and proposes, without running, an equal-budget ablation matrix over expert granularity, shared vs emergent, balance scope, execution topology, dynamic compute (fixed top-k vs threshold vs zero experts) and upcycling. — [Li 2026](https://arxiv.org/abs/2608.08650)
- Zhang et al. (Jul 2025, v2 Dec 2025): "Designing robust, general-purpose routing remains one of the most technically challenging aspects of MoE development"; open question whether adaptive routing is needed given frozen random routers; hierarchical MoE degrades when contextual hierarchies are weak; theory "remain[s] underdeveloped"; calls for "a quantitative framework linking expert diversity to generalization". — [arXiv 2507.11181](https://arxiv.org/abs/2507.11181)
- Cai et al. (Jun 2024 survey): "the issue of load imbalance persists as a prevalent challenge within MoE architectures", and discrete gating "can lead to convergence and statistical performance issues". — [arXiv 2407.06204](https://arxiv.org/abs/2407.06204)

Open problems named by frontier technical reports
- DeepSeek-V4 (Jun 2026, read directly): "a comprehensive theoretical understanding of their underlying mechanisms remains an open question"; the team retained "many preliminarily validated components and tricks, which ... made the architecture relatively complex" and plans "more comprehensive and principled investigations to distill the architecture down to its most essential designs". — [arXiv 2606.19348](https://arxiv.org/abs/2606.19348)
- Arcee Trinity (Feb 2026): greater sparsity will need better load balancing and routing to stay stable; no attribution of which fix stopped the collapse. — [arXiv 2602.17004](https://arxiv.org/abs/2602.17004)
- Kimi K3 (Jul 2026): existing loss-free bias updates are not well behaved at about 10^3 experts; "Imbalanced routing slows expert-parallel training and may leave some experts poorly trained". — [arXiv 2607.24653](https://arxiv.org/abs/2607.24653)
- LatentMoE (Jan 2026): how far the compression ratio can go, whether tuning changes the gaps, and stacking with other architectural changes are "left to future work". — [arXiv 2601.18089](https://arxiv.org/abs/2601.18089)

Open problems named by 2026 research papers
- Self-Routing: "What remains to be seen is whether our observations will hold for different numbers of experts", and the source of the benefit is not isolated. — [arXiv 2604.00421](https://arxiv.org/abs/2604.00421)
- Routers Learn Geometry: whether the perplexity/balance trade-offs "persist at larger scales" is open; the routing-method comparison used a single configuration. — [arXiv 2605.12476](https://arxiv.org/abs/2605.12476)
- Counterfactual routing: whether a counterfactual-aware pretraining objective can work at scale without losing sparse efficiency; how routing errors compound across layers. — [arXiv 2605.07260](https://arxiv.org/abs/2605.07260)
- PathMoE: learning expert-path predictors jointly with the model; using path structure for compression. — [arXiv 2603.18297](https://arxiv.org/abs/2603.18297)
- GMoE: whether cross-layer global experts hold up beyond 1.9B parameters and with non-contiguous MoE layers. — [GMoE](https://aclanthology.org/2026.acl-long.2065.pdf)
- Myth of Expert Specialization: "understanding expert specialization is at least as hard as understanding LLM hidden state geometry"; without an explicit objective, router logit space should not be expected to align with human categories. — [arXiv 2604.09780](https://arxiv.org/abs/2604.09780)
- MoE Routing Testbed: established metrics for specialisation are lacking. — [arXiv 2604.07030](https://arxiv.org/abs/2604.07030)

Discrepancies between papers and production

| Topic | What papers recommend or find | What ships (2025-2026) | Sources |
|---|---|---|---|
| Router type | cosine/low-rank/subspace/recurrent/differentiable routers each claim gains | single linear projection, top-k, plus bias | [L2R](https://arxiv.org/abs/2601.21349), [STAR](https://arxiv.org/abs/2606.08814), [ReMoE](https://arxiv.org/abs/2412.14711); [Kimi K3 cfg](https://huggingface.co/moonshotai/Kimi-K3/raw/main/config.json) |
| Learned vs fixed routing | frozen-random / parameter-free competitive at small scale | learned routers everywhere, except hash routing in DeepSeek-V4's first 3 layers | [arXiv 2402.13089](https://arxiv.org/abs/2402.13089), [arXiv 2604.00421](https://arxiv.org/abs/2604.00421); [arXiv 2606.19348](https://arxiv.org/abs/2606.19348) |
| Shared experts | OLMoE: slightly worse; Qwen3: removed | one shared expert in most 2026 models; Qwen restored it | [arXiv 2409.02060](https://arxiv.org/abs/2409.02060), [arXiv 2505.09388](https://arxiv.org/abs/2505.09388); [Qwen4 cfg](https://huggingface.co/Qwen/Qwen4-35B-A3B/raw/main/config.json) |
| Balancing | new router geometries and losses | gradient-free bias controllers, each lab's own variant | [arXiv 2506.14038](https://arxiv.org/abs/2506.14038), [arXiv 2506.21328](https://arxiv.org/abs/2506.21328); [arXiv 2602.17004](https://arxiv.org/abs/2602.17004), [arXiv 2607.24653](https://arxiv.org/abs/2607.24653) |
| Dynamic k | many proposals since 2024 | only LongCat; all others fixed k | [arXiv 2406.13233](https://arxiv.org/abs/2406.13233), [arXiv 2511.06494](https://arxiv.org/abs/2511.06494); [arXiv 2509.01322](https://arxiv.org/abs/2509.01322) |
| Expert choice | Expert Threshold paper: beats token choice at up to 2.4B | not shipped; OLMoE found token choice better | [arXiv 2603.11535](https://arxiv.org/abs/2603.11535); [arXiv 2409.02060](https://arxiv.org/abs/2409.02060) |
| Cross-layer routing | PathMoE, GMoE, RMoE claim gains | every layer has an independent router | [arXiv 2603.18297](https://arxiv.org/abs/2603.18297), [GMoE](https://aclanthology.org/2026.acl-long.2065.pdf) |
| Attention MoE | UMoE, MoH, SwitchHead | FFN-only MoE | [arXiv 2505.07260](https://arxiv.org/abs/2505.07260); [Li 2026](https://arxiv.org/abs/2608.08650) |
| Evaluation scale | typically 8-64 experts, top-1 to top-6, under 2.5B active, 10-50B tokens | 128-896 experts, top-4 to top-22, 32-33T tokens (DeepSeek-V4) | [arXiv 2606.08814](https://arxiv.org/abs/2606.08814), [arXiv 2603.11535](https://arxiv.org/abs/2603.11535); [arXiv 2606.19348](https://arxiv.org/abs/2606.19348) |

Published results that disagree with each other
- Token choice vs expert choice: OLMoE (token choice better) vs Expert Threshold paper (expert choice at 512k-token batches better; at 2k batches worse) vs STAR's table (expert choice slightly worse than top-1). — [arXiv 2409.02060](https://arxiv.org/abs/2409.02060); [arXiv 2603.11535](https://arxiv.org/abs/2603.11535); [arXiv 2606.08814](https://arxiv.org/abs/2606.08814)
- ReMoE: its own paper claims consistent gains over top-k; STAR's reproduction shows it below standard MoE on average at 182M active. — [arXiv 2412.14711](https://arxiv.org/abs/2412.14711); [arXiv 2606.08814](https://arxiv.org/abs/2606.08814)
- Recurrent routers: RMoE claims improved selection and diversity; PathMoE's reproduction finds a near-zero gain over independent routers. — [arXiv 2408.06793](https://arxiv.org/abs/2408.06793); [arXiv 2603.18297](https://arxiv.org/abs/2603.18297)
- Auxiliary balance loss: harmful to router geometry and "natural optimization" ([arXiv 2605.12476](https://arxiv.org/abs/2605.12476), [arXiv 2601.03425](https://arxiv.org/abs/2601.03425)) vs necessary to prevent dead experts ([arXiv 2409.02060](https://arxiv.org/abs/2409.02060)) vs beneficial for specialisation when computed over a global batch ([arXiv 2505.09388](https://arxiv.org/abs/2505.09388)).
- Does specialisation exist? Domain-invariant "standing committee" and "myth of specialization" findings vs OLMoE's report of "high specialization". — [arXiv 2601.03425](https://arxiv.org/abs/2601.03425); [arXiv 2604.09780](https://arxiv.org/abs/2604.09780); [arXiv 2409.02060](https://arxiv.org/abs/2409.02060)
- Internal inconsistencies flagged while reading: Routers Learn Geometry describes its routing comparison as both a "1B" and an 11B configuration; PathMoE gives two different cross-layer consistency figures (85.6% vs 62% and about 79% vs 48%); MoHGE's "20% fewer parameters" is about 16% in its table; LatentMoE's "up to 6%" throughput loss omits a 12% loss at concurrency 1. — [arXiv 2605.12476](https://arxiv.org/abs/2605.12476); [arXiv 2603.18297](https://arxiv.org/abs/2603.18297); [arXiv 2604.23108](https://arxiv.org/abs/2604.23108); [arXiv 2601.18089](https://arxiv.org/abs/2601.18089)

### Inferences
These are my synthesis of where open, tractable research problems sit. None is a claim made by a single source.
- Mechanism of routing-driven instability at high sparsity. Three frontier labs report it, each patched it differently (stale routing indices, activation clamps, extra norms, new bias controllers), and DeepSeek explicitly calls the theory open. A reproducible small-scale model of the router/expert feedback loop that predicts the "sudden MaxVio climb" would be directly useful and is unclaimed.
- A principled balance controller. Sign, momentum/tanh, PID and quantile controllers have never been compared; control-theoretic analysis (stability margins as expert count and batch size change) is absent. Kimi's statement that existing updates break near 10^3 experts defines the regime to target.
- Balance scope rather than balance mechanism. Evidence from four independent papers points to "over what population is load equalised" (micro-batch, global batch, sequence, EMA over training) as the decisive variable. A systematic scope study, including deployment-distribution imbalance, is missing.
- Score-function choice. Softmax, sigmoid and sqrt-softplus are all shipped with zero published ablation. A clean study of how the score nonlinearity interacts with top-k renormalisation, bias balancing and gradient scale is cheap and absent.
- Learned vs content-dependent-unlearned routing at production expert counts, and per layer. DeepSeek-V4's hash-routed early layers imply routing need is depth-dependent; nobody has mapped which layers benefit from learned routing.
- The expert-count / width / top-k frontier at fixed active and total budget, including latent ratio. Shipped models disagree by more than 5x on top-k; Li's proposed equal-budget matrix has not been run publicly.
- When is a shared expert worth it? Test 0/1/2/4 shared experts against balance method and depth, and against the "emergent committee" alternative.
- Counterfactual-aware router training. Routers are near-useless on hard tokens; a training signal that scores non-executed routes without paying dense compute is an explicitly named open question.
- Dynamic k with latency guarantees. Only one production family uses it; the unsolved piece named by Li is joint control of mean, variance and P99 of per-token compute.
- Cross-layer path structure at scale. PathMoE-style router sharing is nearly free, removes the balance loss, and has not been tested above 16B total or combined with bias balancing, latent experts or expert-choice.
- Router behaviour after pretraining. Whether to freeze routers or keep balance updates during SFT/RL is named as unresolved, and the gpt-oss prefill-collapse observation suggests post-training reshapes routing in ways pretraining balance does not anticipate.
- Reproducibility infrastructure. Several headline router results do not reproduce in later baselines, and the Amazon testbed paper says small-scale comparisons often tie. A shared benchmark with high expert counts and a reference "ideal" router is a contribution in itself.

### Gaps
- The Li survey's Section 9 contains a proposed ablation design but, per the fetch, no results; its abstract mentions "equal-budget pretraining experiments", so results may exist in parts of the paper I did not see. Treat "has not been run" as "no results were visible to me".
- The challenge sections of the Cai et al. (2024), Mu and Lin (Mar 2025, [arXiv 2503.07137](https://arxiv.org/abs/2503.07137)) and Pan et al. (Feb 2026, [arXiv 2602.08019](https://arxiv.org/abs/2602.08019)) surveys were not reached (page truncation or abstract-only); their specific open-problem lists are not reflected.
- No OpenReview review threads were retrieved, so "contested claims" here come from cross-paper disagreement, not from reviewer discussion.
- Quotes attributed to the Li and Zhang surveys, Kimi K3, Trinity, LatentMoE and the 2026 routing papers were extracted by a summarising fetch tool; wording should be re-checked against the PDFs before being quoted verbatim in a publication.
- Literature from October-December 2026 is under-sampled: searches returned almost nothing after September 2026 apart from model releases.
