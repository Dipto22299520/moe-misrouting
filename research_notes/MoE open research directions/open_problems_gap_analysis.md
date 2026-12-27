# MoE open problems, contested claims and under-explored gaps (state of the field as of 27 December 2026)

Reading notes for the report writer. All searches were run on 27 December 2026; the newest items seen are arXiv preprints dated 17-18 December 2026. Provenance tags used throughout:

- **[A]** = I opened the primary page (arXiv abstract, proceedings page or venue page) and read the abstract/metadata. I did not read full paper bodies, so numbers are abstract-level.
- **[S]** = known only from a search-result summary; the page was not opened. Treat numbers as leads.
- **"Verified by search"** = one or two targeted searches on 27 Dec 2026 returned no work that closes the gap. This is weaker than an exhaustive review: it lowers, but does not remove, the chance that closing work exists.
- **"Asserted only"** = a source says it is open and I did not look for closing work.

Crowdedness counts are lower bounds: the number of distinct 2025-2026 papers my searches surfaced, not a census.

## 1. What do the "future directions" sections of 2024-2026 MoE surveys and major papers list, and which items have since been addressed versus remaining open?

### Takeaway
Survey wish-lists are generic (better load balancing, more theory, more specialisation, co-design, benchmarks), and almost every item has attracted 2026 papers, but none is settled: the 2026 work mostly converted vague wishes into sharper, still-unresolved disputes (is learned routing needed, what do experts specialise on, what should the load distribution be). The items with the least follow-up are evaluation/reporting standards and decentralised MoE.

### Cited Findings

#### What the surveys list
- Zhang et al., "Mixture of Experts in Large Language Models" (v2 dated 22 Dec 2025) [A] lists as open: (i) no standardised MoE evaluation, since common LLM benchmarks are poorly suited to MoE; (ii) accuracy-only evaluation is insufficient and system-level cost/accuracy/performance trade-offs are needed; (iii) miscalibration when fusing expert outputs; (iv) experts converging to near-identical representations (it cites reported similarity above 99%); (v) shared layers sometimes degrading performance; (vi) whether learned routing is needed at all, given frozen random routers matching learned ones; (vii) underdeveloped theory, with most designs heuristic; (viii) the balancing-loss strength trade-off; (ix) deployment problems from sparse activation: irregular memory access, cross-device communication, unstable batching and poor reproducibility — [Zhang et al. 2507.11181v2](https://arxiv.org/html/2507.11181v2)
- The same survey reports that LibMoE's zero-shot study of five MoE algorithms across three LLMs and eleven datasets found similar average performance, "suggesting the choice of algorithm may matter less than assumed" [A] — [Zhang et al. 2507.11181v2](https://arxiv.org/html/2507.11181v2)
- The same survey suggests, without a citation, that RLHF-style reward signals could guide expert selection, and names "sparse mixture fusion", "expert replay" and "lifelong modularity" as future directions without elaboration [A] — [Zhang et al. 2507.11181v2](https://arxiv.org/html/2507.11181v2)
- Mu & Lin, "A Comprehensive Survey of Mixture-of-Experts" (v4, 24 Jan 2026), Section VI [A] lists: how load-balancing strategies affect convergence and what theory says; hardware-software co-design, memory management and communication overhead; how to determine the number of experts and their specialisation (current choices are "heuristic or static"); integration with attention or GNNs; why routing decisions and clustering behave as they do in deep networks ("not fully understood"); combination with contrastive/transfer/self-supervised and federated learning; and applications outside NLP — [Mu & Lin 2503.07137v4](https://arxiv.org/html/2503.07137v4)
- Pan et al., "The Rise of Sparse Mixture-of-Experts" (8 Feb 2026) [A] lists: load balancing as a "double-edged sword" (strict balancing limits specialisation, neglect causes instability); decentralised MoE (heterogeneous hardware, fault tolerance, communication latency, privacy, incentive mechanisms); and weak expert specialisation, stating that experts specialise in token-level or grammar-like patterns and that multilingual training did not produce language-specific experts — [Pan et al. 2602.08019](https://arxiv.org/html/2602.08019v1)
- A multimodal MoE survey (arXiv 2605.27431, May 2026) argues future multimodal MoE work should focus on more interpretable and adaptive routing, expert lifecycle management and tracking changing modality relevance [S] — [2605.27431](https://arxiv.org/pdf/2605.27431)

#### Evidence on whether each item has been addressed (through Dec 2026)
- Standard evaluation: LibMoE was revised to v4 on 10 Feb 2026 and retitled as a "library for comprehensive benchmarking"; it integrates seven sparse-MoE algorithms with hooks for routing decisions, utilisation and load balance. MoE-CAP (v5, Nov 2025) benchmarks cost, accuracy and performance of MoE systems [S] — [LibMoE 2411.00918](https://arxiv.org/abs/2411.00918); [MoE-CAP 2412.07067](https://arxiv.org/pdf/2412.07067v5)
- Routing necessity: new 2026 evidence on both sides (see Question 3). A NeurIPS 2026 poster gives theory that under standard parameterisation router updates "freeze after one step of training" in both soft and top-K MoEs [A] — [Dhir, Cevher, Vankadara, NeurIPS 2026](https://neurips.cc/virtual/2026/loc/sydney/poster/152363)
- Theory: ICML 2026 paper derives generalisation bounds and scaling laws where metric entropy scales with the active parameter budget plus a routing overhead; the author states the bounds are worst-case and show "which behaviors ... must arise from data-dependent routing structure or optimization dynamics" [A] — [Zoubeirou a Mayaki 2604.09175](https://arxiv.org/abs/2604.09175)
- Theory: an Oct 2026 preprint proves oracle inequalities in which sparse top-k/top-p routing pays an additive routing cost beyond the dense rate, with a matching minimax lower bound for linear experts up to logs [A] — [Ghosh, Nguyen, Rinaldo 2610.15039](https://arxiv.org/abs/2610.15039)
- Expert-count selection: empirical scaling studies report granularity of 4 to 8 minimises loss with diminishing returns beyond, and that a larger total number of experts slightly penalises performance under memory constraints (Jan 2026); another reports the optimal number of activated experts is around 7 over 446 controlled experiments (2025) [S] — [Liew et al. 2601.08215](https://arxiv.org/html/2601.08215v1); [Zhao et al. 2509.23678](https://arxiv.org/html/2509.23678v1)
- Expert diversity: an Alibaba ICLR 2026 paper uses domain labels in an auxiliary loss to push apart routing distributions of different domains, motivated by "expert homogenization" [S] — [Expert Divergence Learning 2603.00054](https://arxiv.org/html/2603.00054v1)
- Calibration: a 2026 preprint (VMoER) places a Bayesian treatment on router logits and reports up to 94% lower calibration error at under 1% extra FLOPs; a June 2026 preprint shows expert-level calibration does not guarantee whole-model calibration under some soft-routing shifts [S] — [VMoER 2603.09453](https://arxiv.org/html/2603.09453v1); [2606.20544](https://arxiv.org/pdf/2606.20544)
- Lifelong modularity / expert expansion: LEGO (ICML 2026) adds experts for continual learning of MoE LMs; GoD-MoE (AAAI 2026), CP-MoE (May 2026), LLaVA-DyMoE (CVPR 2026) and StaR-MoE (May 2026) address router drift when experts are added [S] — [LEGO](https://icml.cc/virtual/2026/67405); [GoD-MoE](https://ojs.aaai.org/index.php/AAAI/article/view/40077/44038); [CP-MoE 2605.20247](https://arxiv.org/pdf/2605.20247); [LLaVA-DyMoE 2603.27481](https://arxiv.org/abs/2603.27481); [StaR-MoE 2605.17571](https://arxiv.org/html/2605.17571)
- RL-style feedback: an ACL 2026 paper identifies "router shift" across policy updates as a cause of instability in RL training of MoE models and reweights updates with a per-token router-shift ratio [S] — [RSPO, ACL 2026](https://aclanthology.org/2026.acl-long.1165/)
- Multilingual specialisation: contrary to Pan et al.'s statement, a Jan 2026 preprint reports routing aligns with linguistic families and that high-resource languages rely on shared experts; an ICLR 2026 paper studies multilingual routing and flags a small subset of experts called for all languages in layer 1 [S] — [Chen et al. 2601.14050](https://arxiv.org/abs/2601.14050); [Bandarkar et al. 2510.04694](https://arxiv.org/abs/2510.04694)
- Hardware co-design: at least six academic architecture papers (GO-cache PIM, Stratum, ELMoE-3D, TriMoE, ThAME, HD-MoE) propose MoE-specific accelerators; results are simulated or prototype-level and self-reported [S] — [2602.10254](https://arxiv.org/abs/2602.10254); [Stratum 2510.05245](https://arxiv.org/html/2510.05245v1); [ELMoE-3D 2604.14626](https://arxiv.org/pdf/2604.14626); [TriMoE 2603.01058](https://arxiv.org/html/2603.01058); [ThAME 2607.17074](https://www.alphaxiv.org/abs/2607.17074v1); [HD-MoE 2509.09420](https://arxiv.org/html/2509.09420v1)

### Inferences
Status of survey items as of Dec 2026 (my assessment from the findings above):

| Survey item | Source | Status Dec 2026 | Why |
|---|---|---|---|
| Standardised MoE evaluation | Zhang et al. | **Open** | LibMoE and MoE-CAP exist but no adopted standard, and no routing-statistics reporting norm (Question 4) |
| Is learned routing necessary | Zhang et al. | **Open, sharper** | More small-scale evidence both ways; no large-scale test found |
| Expert redundancy / diversity | Zhang et al., Pan et al. | **Partly addressed, contested** | Many diversity losses; interpretability papers disagree on what experts do |
| Load-balance trade-off | all three | **Open, crowded** | Many methods; no principled target distribution |
| Theory of routing/specialisation | Mu & Lin, Zhang et al. | **Partly addressed** | Generalisation and sample-complexity bounds, infinite-width dynamics; no theory of emergent specialisation in deep top-k models |
| How many experts | Mu & Lin | **Partly addressed empirically** | Scaling-law fits exist; no principled per-layer selection |
| Calibration | Zhang et al. | **Partly addressed** | Bayesian routers and calibration-under-shift theory, mostly preprints |
| Lifelong modularity / expert replay | Zhang et al. | **Heavily addressed** | At least 6 expert-expansion papers in 2026 |
| RLHF-style signal for routing | Zhang et al. | **Barely addressed** | RSPO stabilises RL for MoE; using outcome reward to train routing itself is only touched by router-only updates (Question 5, C2) |
| Hardware-software co-design | Mu & Lin | **Addressed in simulation only** | No commercial MoE-specific silicon surfaced |
| Decentralised MoE | Pan et al. | **Asserted only** | I did not search for closing work |
| Reproducibility / unstable batching | Zhang et al. | **Asserted only** | I found no study of MoE output non-determinism under batching |

### Gaps
- I could not read Mu & Lin's Section VI verbatim beyond a model-generated extraction, and did not open the multimodal survey (2605.27431) or the earlier Cai et al. survey (2407.06204), so their open-problem lists are incomplete here.
- "Integration with attention mechanisms" (Mu & Lin VI-C) and "decentralised MoE" (Pan et al.) were not checked for closing work.
- I did not check limitations sections of production model reports (DeepSeek-V3/V4, Qwen3/4, Kimi K2/K3, gpt-oss) directly; no primary model report was opened.

## 2. What are the most recent MoE papers (through December 2026) at the major venues and on arXiv, and what themes are heating up, saturating or newly emerging?

### Takeaway
MoE had three top-venue orals in 2026 (two at ICLR on dense-vs-MoE resource accounting and sparsity-vs-reasoning, one at NeurIPS on converting MoE to dense), and the centre of gravity moved from "new router/loss" papers to analysis of open-weight checkpoints: interpretability of routing, routing fragility under compression/quantisation/merging, safety attacks via routing, and routing as a test-time-compute lever. Expert compression, PEFT placement, continual expert expansion, serving-side expert caching and routing-based jailbreaks look saturated; emerging and thin are counterfactual/"misrouting" analysis, cross-layer path structure, MoE-to-dense conversion, and routing-privacy.

### Cited Findings

#### Orals and notable accepted papers
- ICLR 2026 oral: "Mixture-of-Experts Can Surpass Dense LLMs Under Strictly Equal Resource" (Li et al.; arXiv v1 13 Jun 2025, v2 17 May 2026). Claims an MoE with activation rate in an "optimal region" beats dense at equal total parameters, compute and data; trained nearly 200 models at 2B and over 50 at 7B, 50 trillion tokens cumulatively; all checkpoints public; extra data is a trade-off "resolved via reusing data" [A] — [2506.12119](https://arxiv.org/abs/2506.12119); [ICLR oral page](https://iclr.cc/virtual/2026/oral/10007429)
- ICLR 2026 oral: "Optimal Sparsity of Mixture-of-Experts Language Models for Reasoning Tasks" (Nakamura et al.). Models with the same training loss but more active compute reach higher reasoning accuracy; memorisation benefits from more parameters while reasoning benefits from an optimal tokens-per-parameter; neither GRPO post-training nor more test-time compute changes the trend; code, data sources and logs released [A] — [ICLR oral page](https://iclr.cc/virtual/2026/oral/10008991)
- NeurIPS 2026 oral: "Pruning and Distilling Mixture-of-Experts into Dense Language Models" (Kim et al., Krafton). Converts a trained MoE into a dense model; 350 configurations on Qwen3-30B-A3B plus DeepSeek-V2-Lite and GPT-OSS-20B; at matched parameter count beats dense-to-dense pruning by +6.3 pp average downstream accuracy after about 4B tokens of distillation [A] — [NeurIPS oral page](https://neurips.cc/virtual/2026/oral/150473)
- NeurIPS 2026 received 30,709 submissions, accepted 7,900, with 112 orals, per a news report [S] — [Herald Business](https://mbiz.heraldcorp.com/article/10960944)
- Other NeurIPS 2026 MoE titles on the schedule: "Why Routers Freeze" (poster) [A]; "Load Balancing Mixture of Experts with Similarity Preserving Routers", "MoEZip: Routing-Aware KV Cache Compression for Sparse Mixture-of-Experts LLMs", "How to Scale Mixture-of-Experts: From muP to the Maximally Scale-Stable Parameterization", and "AlphaQ: Calibration-Free Bit Allocation for Mixture-of-Experts Quantization" (formats unconfirmed) [S] — [NeurIPS poster 152363](https://neurips.cc/virtual/2026/loc/sydney/poster/152363); [NeurIPS Sydney calendar](https://neurips.cc/virtual/2026/loc/sydney/calendar?filter_events=Affinity+Event%2CAffinity+Poster+Session&filter_rooms=); [NeurIPS Paris day page](https://neurips.cc/virtual/2026/loc/paris/day/12/11); [ELLIS Tübingen at NeurIPS 2026](https://institute-tue.ellis.eu/en/news/ellis-institute-tubingen-at-neurips-2026)
- ICML 2026 (PMLR 306): "The Expert Strikes Back" (Herbst, Wermter, Lee) [A]; "RouterInterp" (Lasy, Cai, Ayonrinde) [A]; "Generalization and Scaling Laws for MoE Transformers" [A]; LEGO (continual expert expansion) [S]; RRD (routing-and-residual distillation for dense-to-MoE conversion) [S]; "Sparse Models, Sparse Safety" (F-SOUR, poster) [S]; "Breaking the MoE LLM Trilemma" (placement inferred from a PMLR copyright line only) [S] — [Herbst et al.](https://proceedings.mlr.press/v306/herbst26a.html); [RouterInterp](https://proceedings.mlr.press/v306/lasy26a.html); [2604.09175](https://arxiv.org/abs/2604.09175); [LEGO](https://icml.cc/virtual/2026/67405); [RRD](https://icml.cc/virtual/2026/72334); [F-SOUR](https://icml.cc/virtual/2026/poster/62563); [Trilemma 2510.02345](https://arxiv.org/pdf/2510.02345v2)
- ACL 2026: RSPO (router shift in RL) [S]; DeltaMoE (sparse upcycling to add languages) [S]; Alloc-MoE (allocating activations across layers and tokens) [S]; router entropy as aleatoric uncertainty (long.1801) [S]; LightMoE (Findings; temporal locality of expert activation for edge) [S]; MoHGE (Industry; heterogeneous expert sizes) [S] — [RSPO](https://aclanthology.org/2026.acl-long.1165/); [DeltaMoE](https://aclanthology.org/2026.acl-long.1238.pdf); [Alloc-MoE](https://aclanthology.org/2026.acl-long.437.pdf); [long.1801](https://aclanthology.org/2026.acl-long.1801.pdf); [LightMoE](https://aclanthology.org/2026.findings-acl.1062.pdf); [MoHGE](https://aclanthology.org/2026.acl-industry.20.pdf)
- EMNLP 2026: RASET (main; safety-critical expert tuning) [A]; expert-aware causal tracing (main.1422) [S]; "Router Prior Bias" (Findings, Naver; code at github.com/naver-ai/rpb) [S, PDF could not be parsed] — [RASET 2605.29708](https://arxiv.org/abs/2605.29708); [EMNLP main.1422](https://aclanthology.org/2026.emnlp-main.1422.pdf); [Router Prior Bias](https://aclanthology.org/2026.findings-emnlp.2339.pdf)
- No 2026 best/outstanding-paper award for an MoE paper surfaced in one search; the nearest hits were NeurIPS 2025 best papers that only use 15B MoE models as test subjects [S] — [NeurIPS 2025 awards](https://blog.neurips.cc/2025/11/26/announcing-the-neurips-2025-best-paper-awards/)

#### December 2026 arXiv (newest items seen)
- "How Flexible Is Mixture-of-Experts Routing?" (Buljić, 17-18 Dec 2026): on OLMoE-1B-7B with 7.42M offline evaluations, enforcing an output tolerance jointly over four layers leaves roughly 6.5 to 7.1 of the 8 active experts mandatory; an idealised simulator shows little load-balancing benefit and a random-swap control performs as well as the filter at loose tolerances; the author makes "no production-speedup or deployment claim" [A] — [2612.28906](https://arxiv.org/abs/2612.28906)
- "Do Mixture-of-Experts Transformers Repair Routing Errors?" (Haj Ahmed & Bandarkar, 8 Dec 2026): over 1M interventions on three MoE families; misroutes end with slightly more damage than same-size noise ("no evidence of repair"); dense models shrink similar-size noise more; the shared expert cuts output damage by 26-61%; freezing later routers removes 31-44% of amplification damage; late-layer misroutes are worst [A] — [2612.12529](https://arxiv.org/abs/2612.12529)
- "What to Protect When You Quantize a Mixture of Experts" (Wei & Liu): across nine MoE families, protecting the router during quantisation "fails across the board"; routing flips predict less damage (risk ratios 0.71-0.84); replaying full-precision routing recovers 8-17% of damage; an oracle picking the better routing per token removes 98.6-99.9% of damage at 4-bit [A; the page shows a 16 Aug 2026 submission date against a 2612 identifier, which is inconsistent and unresolved] — [2612.13752](https://arxiv.org/abs/2612.13752)
- "How Many Adapters Does a Mixture-of-Experts Model Need?" (ShLoRA, 17 Dec 2026): one adapter shared per expert-parallel device matches or beats per-expert LoRA with 16-32x fewer adapter parameters and up to 5.5x higher decode throughput than vLLM's MoE-LoRA path [A] — [2612.29764](https://arxiv.org/abs/2612.29764)
- M²-Merge (14 Dec 2026): modality-compatible expert merging for multimodal MoE [S] — [2612.21671](https://arxiv.org/abs/2612.21671v1)

#### Workshops and tutorials
- AdaptFM @ ICML 2026 (workshop 11 Jul 2026; submission deadline 8 May 2026) lists "MoEs and conditional computation, cascade and routing systems" as one item under "Dynamic Networks & Routing", alongside adaptive test-time compute, elastic architectures, compression and hardware co-design; MoE gets no special emphasis [A] — [AdaptFM CFP](https://adaptfm.gitlab.io/call-for-papers.html)
- NeurIPS 2026 workshop "AXIOM: Foundations of Efficient Deep Learning" lists scaling laws, sparsity and compression, "modularity and adaptive computation", efficient foundation models, hardware-aware learning and theoretical limits, and runs a community "Grand Challenges" initiative leading to a position paper; "LIGHT: Deployable Small Foundation Models" covers distillation, compression and quantisation [S] — [AXIOM](https://neurips.cc/virtual/2026/workshop/137620); [LIGHT](https://neurips.cc/virtual/2026/workshop/137612)
- Systems venues: SPICE (2nd Workshop on Sparsity, MICRO 2026, 1 Nov 2026) and EMC2 (ASPLOS 2026) [S] — [SPICE](https://spice.cs.umd.edu/); [EMC2](https://www.sigarch.org/call-contributions/emc2-asplos-26/)
- No 2026 tutorial on MoE at NeurIPS, ICML, ACL or KDD surfaced; course slides in 2026 still adapt an ICML 2024 tutorial [S] — [CS639 slides](https://junjiehu.github.io/cs639-spring26/assets/pdf/21-moe.pdf)

#### Industrial context (secondary sources only)
- A blog post (published 6 Oct 2026, updated 15 Dec 2026) states that 2026 open-weight MoE models activate about 1.4% to 8.6% of their weights, listing Kimi K3 at about 2.8T total / 104B active with 16 of 896 experts and DeepSeek V4.1-Flash at about 552B with 1 shared + 384 routed experts, 6 routed active; it says figures are vendor- and tracker-reported and not independently re-measured [A, low-reliability source] — [dev.to "The great sparsification"](https://dev.to/ai_maya_063fc568e157562fd/the-great-sparsification-2026-open-weight-moe-models-now-activate-1-to-9-percent-of-their-weights-mg4)
- Raschka's architecture gallery lists Qwen4-35B-A3B with 8 of 256 routed experts plus one shared expert per token; a news item citing the model card gives 40 layers. The gallery lists DeepSeek V4-Flash at 284B total / 13B active and V4-Pro at 1.6T / 49B, which does not match the blog's V4.1-Flash figures (possibly different models) [S] — [Raschka gallery, Qwen4-35B-A3B](https://sebastianraschka.com/llm-architecture-gallery/models/qwen4-35b-a3b/); [Raschka active-parameter ratio](https://www.sebastianraschka.com/llm-architecture-gallery/active-parameter-ratio/); [letsdatascience](https://letsdatascience.com/news/alibaba-qwen-releases-open-weight-qwen4-35b-a3b-under-apache-dfa38350)

### Inferences
Theme map (lower-bound counts of 2025-2026 papers my searches surfaced; sources are cited in Questions 3-6):

| Theme | Papers seen | Trajectory | Comment |
|---|---|---|---|
| Expert pruning / merging / quantisation of open checkpoints | 12+ | **Saturating** | REAP, REAM, SlimQwen, TENP, AlphaQ, RAZOR, MoEZip; the new angle is negative results about heuristics |
| Routing-based jailbreaks and safety-expert localisation | 9+ | **Saturating on attacks** | Disagreement about mechanism remains (Question 3) |
| Serving-side expert caching, offloading, placement | 12+ | **Saturating** | Incremental predictors and placement heuristics |
| PEFT placement for MoE (which experts get LoRA) | 7+ | **Saturating** | MoE-Sieve, MoE²-LoRA, ACE, ShLoRA |
| Continual learning by expert expansion | 7+ | **Saturating** | LEGO and many VLM variants |
| New routers / balancing losses | 12+ | **Crowded, low marginal value** | LibMoE and equivalence tests suggest small differences |
| Interpretability of experts and routing | 12+ | **Hot, unresolved** | Four incompatible accounts of what experts are |
| Routing as test-time-compute lever | 6+ | **Heating up** | RoE, Expert-Sample, HyPER, Routes of Reasoning |
| Counterfactual routing / misrouting / repair | 4 | **Emerging** | All from May-Dec 2026 |
| Cross-layer path structure | 4-5 | **Emerging** | PathMoE, monosemantic paths |
| MoE-to-dense and dense-to-MoE conversion | 6+ | **Heating up** | NeurIPS oral legitimises the direction |
| Theory (generalisation, dynamics, parameterisation) | 8+ | **Steady** | Worst-case bounds; specialisation emergence unexplained |
| Routing privacy / side channels | 3-4 | **Emerging, thin** | |
| Uncertainty from routers | 4-5 | **Emerging** | Mostly preprints |

- The shift toward analysis of four small open checkpoints (OLMoE-1B-7B, DeepSeek-V2-Lite, GPT-OSS-20B, Qwen3-30B-A3B) means many 2026 conclusions rest on the same handful of models with 8-32-of-N routing, while production models have moved to far sparser regimes (per the secondary sources above). Whether findings transfer to 16-of-896-style routing is untested in anything I found.

### Gaps
- I did not obtain any OpenReview reviewer comments or rejected-paper threads; one search returned only published papers. Reviewer-level criticism is therefore missing from these notes.
- I did not run Semantic Scholar/Google Scholar citation trails.
- The NeurIPS 2026 and EMNLP 2026 lists are samples from search, not complete; the format (oral/poster) of several NeurIPS items is unconfirmed.
- Specifications of late-2026 open-weight models come only from blogs and a third-party gallery; no Hugging Face model card or config was opened. Release dates in those sources conflict.
- Apple's RoE page gives "January 2026" and "EMNLP" as venue; which EMNLP edition is unclear — [Apple RoE page](https://machinelearning.apple.com/research/roe)
- RouterInterp's headline gain is reported as 57% on the ICML page and 77% in an ICLR-workshop listing; unresolved — [ICML page](https://proceedings.mlr.press/v306/lasy26a.html); [ICLR listing](https://iclr.cc/virtual/2026/10016067)

## 3. Which widely repeated MoE claims are contested or weakly evidenced?

### Takeaway
Every one of the listed folk claims has credible 2026 counter-evidence, and in most cases the two sides were established at different scales or with different accounting, so they have not actually been tested against each other. The strongest fault lines are: (a) what experts specialise on, (b) whether the router's choices are good, (c) whether MoE is cheaper to serve at matched quality, and (d) whether sparsity is free for reasoning.

### Cited Findings

#### Claim: "Experts specialise semantically / by domain"
- For: expert neurons are less polysemantic than dense FFN neurons and the gap widens as routing gets sparser; experts act as "fine-grained task experts" (example: closing brackets in LaTeX), "neither broad domain specialists nor simple token-level processors"; the authors call MoEs "inherently interpretable at the expert level" (ICML 2026) [A] — [Herbst et al.](https://proceedings.mlr.press/v306/herbst26a.html)
- Qualified: the "Superposed Specialisation Hypothesis" says each expert covers "a disjoint union of fine-grained features", and that interpretability work assuming one coherent domain per expert "has generally failed" (ICML 2026, gpt-oss-20b) [A] — [RouterInterp](https://proceedings.mlr.press/v306/lasy26a.html)
- Against: "The Myth of Expert Specialization in MoEs" (10 Apr 2026) argues routing reflects hidden-state geometry because routers are linear maps; across five pre-trained models, expert overlap between different models answering the same question is about 60%, no higher than between entirely different questions; prompt-level routing does not predict rollout-level routing; deeper layers show near-identical expert activation across unrelated inputs, especially in reasoning models [A] — [Wang, Hayou, Nalisnick 2604.09780](https://arxiv.org/abs/2604.09780)
- Against the unit of analysis: an ICLR 2026 workshop paper (Representational Alignment workshop, not main track) finds across six MoE architectures that individual experts remain polysemantic while expert paths across layers are monosemantic, and concludes "the natural unit of interpretability in MoEs is the trajectory rather than the expert" [A] — [Ye, Yuan, Sharkey](https://iclr.cc/virtual/2026/10022305)
- A crosscoder comparison of 5-layer dense and MoE models (equal active parameters, 1B tokens; a 5-page paper) finds the MoE learns significantly fewer unique features than the dense model [A] — [2603.05805](https://arxiv.org/abs/2603.05805)
- An Amazon testbed paper says assessing specialisation is hard owing to a "lack of established metrics" [S] — [2604.07030](https://arxiv.org/pdf/2604.07030)
- Safety variant of the same dispute: several papers localise refusal to a few experts (for example L3 raises average attack success from 7.3% to 70.4% on eight open MoE models by silencing them) [S], while RASET (EMNLP 2026) finds routing in aligned MoE models "largely driven by topic" and that safety behaviour can be changed with little change to the routing path, challenging "dedicated refusal experts" [A] — [L3 2602.08741](https://arxiv.org/html/2602.08741v1); [RASET 2605.29708](https://arxiv.org/abs/2605.29708)

#### Claim: "Learned routing beats random or fixed routing"
- Against: frozen randomly initialised routers perform comparably to learned ones in GPT-2-scale ablations (ICLR 2024) [S] — [Fan, Messmer, Jaggi 2402.13089](https://arxiv.org/pdf/2402.13089)
- Against: five cosine-routing variants are statistically equivalent within 1 PPL on WikiText-103 (TOST, 15 runs, 3 seeds); hash, random-fixed and top-1 routing degrade by only 1.1-2.2 PPL (single seed); the authors estimate the "true mechanism advantage" of a standard linear router at about 1.2%. Models are 76-84M parameters [A] — [Equifinality 2604.14419](https://arxiv.org/abs/2604.14419)
- Against: removing the learned router and reading expert logits from a hidden-state subspace is "competitive with the learned-router baseline" [A] — [Self-Routing 2604.00421](https://arxiv.org/abs/2604.00421)
- Against: router updates freeze after one step under standard parameterisation in the infinite-width limit (NeurIPS 2026) [A] — [Why Routers Freeze](https://neurips.cc/virtual/2026/loc/sydney/poster/152363)
- For: the Self-Routing paper reports random routing does worse than both learned and self-routing [S] — [Self-Routing 2604.00421](https://arxiv.org/pdf/2604.00421)
- For, but showing the learned router is far from optimal: with the model frozen, the router agrees with route utility on confident tokens but is "uninformative" on fragile tokens that matter for hard reasoning; lower-loss equal-compute routes exist but are not selected; a router-only update of the final-layer router shifts pass@K on AIME 2024+2025 and HMMT 2025 for Qwen3-30B-A3B and GPT-OSS-20B [A] — [When Are Experts Misrouted? 2605.07260](https://arxiv.org/abs/2605.07260)
- For routing mattering after training: an oracle that picks the better routing per token removes 98.6-99.9% of 4-bit quantisation damage [A]; model merging causes 50.11% of expert selections to deviate from source models [S] — [2612.13752](https://arxiv.org/abs/2612.13752); [HARC 2606.03391](https://arxiv.org/html/2606.03391)
- Fixed but non-random routing works at scale: Grouter distils a routing structure from a trained MoE and uses it as a fixed router, with Qwen3-30B-A3B as teacher [S] — [Grouter 2603.06626](https://arxiv.org/abs/2603.06626)
- LibMoE's benchmark covers 0.15B and 0.68B language models and a 5.67B vision-language model, and found algorithm choice mattered little [S] — [LibMoE 2411.00918](https://arxiv.org/pdf/2411.00918v3)

#### Claim: "MoE is cheaper to serve at matched quality"
- Against: the "qs inequality" paper (AMD authors, 9 Mar 2026) argues MoE loses its training advantage at inference through "reuse fragmentation" (routing fragments microbatches) and expert pools displacing KV-cache memory; it reports a 4.5x throughput advantage for a quality-matched dense baseline versus DeepSeek-V3 at 128k context and concludes MoE "may be best treated as a training-time optimization" with distillation into dense for deployment. This is an analytical model evaluated on DeepSeek-V3, Qwen3-235B, Grok-1 and Switch-C [A] — [2603.08960](https://arxiv.org/abs/2603.08960)
- Supporting evidence for the mechanism: a NeurIPS 2026 oral shows converting MoE to dense is a better starting point than pruning a dense model at matched parameters [A]; practitioner-facing material notes that if tokens in a batch route to disjoint experts more experts activate than the per-token count implies, and that at 1M-token context the KV cache can be the binding constraint [A, low-reliability blog] — [Kim et al.](https://neurips.cc/virtual/2026/oral/150473); [dev.to](https://dev.to/ai_maya_063fc568e157562fd/the-great-sparsification-2026-open-weight-moe-models-now-activate-1-to-9-percent-of-their-weights-mg4)
- For: the industry trend is toward sparser MoE at trillion-parameter totals (secondary sources) [A, low-reliability] — [dev.to](https://dev.to/ai_maya_063fc568e157562fd/the-great-sparsification-2026-open-weight-moe-models-now-activate-1-to-9-percent-of-their-weights-mg4)
- Systems evidence that the cost is real: cross-node all-to-all often outweighs gains from wider parallelism, and expert popularity shifts across task types, in a profiling study with over 100k activation traces from Llama 4 Maverick, DeepSeek V3 and Qwen3-230B-A22B [S] — [2604.23150](https://arxiv.org/html/2604.23150v1)

#### Claim: "More, or finer, experts are always better"
- Against: granularity of 4 to 8 minimises loss with diminishing returns beyond, and more total experts slightly penalises performance under memory constraints (Jan 2026) [S] — [Liew et al. 2601.08215](https://arxiv.org/html/2601.08215v1)
- Against: with N experts and L layers there are N^L possible paths (about 10^29 for 24 layers and 16 experts), "far exceed[ing] typical training set sizes, leading to statistical inefficiency" (Apple, 18 Mar 2026) [S] — [PathMoE 2603.18297](https://arxiv.org/abs/2603.18297)
- Against: sufficient tokens per expert at local scope is needed to benefit from specialisation (Amazon testbed) [S] — [2604.07030](https://arxiv.org/pdf/2604.07030)
- Against, in theory: sparse routing adds a statistical routing cost of roughly k·log(eK/k)/n; the title's summary is "Sparsity Saves Compute, Not Samples" [S for the formula, A for the abstract] — [2610.15039](https://arxiv.org/abs/2610.15039)
- Against, for dense-equivalence: MoE beats dense under equal total parameters only in an optimal activation-rate region; authors' slides put it at about 20%, and a search summary of the paper states average performance at other activation rates is "consistently inferior to that of dense models" [A for the region claim, S for 20% and the quote] — [2506.12119](https://arxiv.org/abs/2506.12119); [authors' slides](https://houyili.github.io/slides/moe-equal-resources-slides.pdf)
- For: Krajewski et al. (ICLR 2024) found setting expert size equal to the FFN is "not optimal at almost any computational budget", favouring higher granularity [S] — [2402.07871](https://arxiv.org/pdf/2402.07871)

#### Claim: "Load should be balanced uniformly"
- Against: the standard auxiliary loss causes expert overlap and overly uniform routing; orthogonality plus variance losses report up to 23.79% gains (2025) [S] — [2505.22323](https://arxiv.org/html/2505.22323v5)
- Against: pretraining already produces non-uniform specialisation, so re-imposing a uniform objective in post-training works against it (EMNLP 2026 Findings) [S] — [Router Prior Bias](https://aclanthology.org/2026.findings-emnlp.2339.pdf)
- Against, in theory: load-balancing loss provably suppresses shared hidden-state directions to maintain routing diversity [A] — [2604.09780](https://arxiv.org/abs/2604.09780)
- Against, empirically in fine-tuning: routing on downstream data is highly skewed, and tuning the top 25% most-routed experts per layer is roughly on par with LoRA on all experts [S] — [MoE-Sieve 2603.24044](https://arxiv.org/html/2603.24044v1)
- For: without balancing, routers collapse onto a few experts; a similarity-preserving balancing loss reports 36% faster convergence [S] — [2506.14038](https://arxiv.org/pdf/2506.14038v2)
- For, from systems: each layer's latency is set by its slowest GPU, so imbalance costs wall-clock time [A] — [2612.28906](https://arxiv.org/abs/2612.28906)
- Nuance: global-batch rather than micro-batch balancing greatly improves domain specialisation; "balancing scope" is the key factor and the finding holds for models 35x larger than the small-scale testbed [S for the first, A for the second] — [2501.11873](https://arxiv.org/pdf/2501.11873); [2604.07030](https://arxiv.org/abs/2604.07030)
- Post-hoc rebalancing has little room: about 6.5-7.1 of 8 active experts are mandatory under a joint tolerance on OLMoE [A] — [2612.28906](https://arxiv.org/abs/2612.28906)

#### Claim: "MoE is as good as dense for reasoning"
- Against: at equal training loss, less active compute gives lower reasoning accuracy, and neither GRPO nor test-time compute closes the gap (ICLR 2026 oral) [A] — [Nakamura et al.](https://iclr.cc/virtual/2026/oral/10008991)
- Against: a search summary of the ICLR 2026 equal-resource paper states pretrained MoEs perform better on knowledge but worse on reasoning [S] — [2506.12119](https://arxiv.org/html/2506.12119v1)
- Against (mechanism candidate): the router is uninformative on fragile reasoning tokens [A]; MoE models do not repair misroutes and dense models damp same-size noise more [A] — [2605.07260](https://arxiv.org/abs/2605.07260); [2612.12529](https://arxiv.org/abs/2612.12529)
- For: routing randomness can be exploited at test time: a 7B MoE with RoE matches a 10.5B MoE with 30% less inference compute [A]; editing router scores cuts reasoning tokens by a median 30.4% with at most 0.5 pp accuracy loss across four models [A] — [RoE](https://machinelearning.apple.com/research/roe); [Routes of Reasoning 2611.05919](https://arxiv.org/abs/2611.05919)

#### Claim: "MoE fine-tunes as well as dense"
- Mixed: a search summary of the ICLR 2026 equal-resource paper says MoEs "usually slightly underperform after SFT" except at the optimal activation rate [S] — [2506.12119](https://arxiv.org/html/2506.12119v1)
- Fine-tuning-specific failure modes reported: router gradients are imprecise under top-K (DenseMixer adds a forward pass on inactive experts for post-training) [S]; per-expert adapters receive too few tokens to train reliably [A]; router shift destabilises RL [S]; naive safety fine-tuning can lower attack success through routing effects "without actually repairing" safety-critical experts [S]; router shifts can make unlearning appear successful [S] — [DenseMixer](https://openreview.net/pdf/8e0f963e9ac617ea12089c96b60be5d830ca21a8.pdf); [ShLoRA 2612.29764](https://arxiv.org/abs/2612.29764); [RSPO](https://aclanthology.org/2026.acl-long.1165/); [RASA 2602.04448](https://arxiv.org/abs/2602.04448); [GRIP 2601.16905](https://arxiv.org/pdf/2601.16905.pdf)
- A search for a 2026 head-to-head study of MoE versus matched dense fine-tuning difficulty returned none; the nearest are a 2021 study with mixed per-task results and a 2024 study favouring MoE [S] — [2112.10684](https://arxiv.org/pdf/2112.10684); [2405.15052](https://arxiv.org/pdf/2405.15052)

#### Other contested heuristics that surfaced
- "Protect the router when quantising": fails across nine families [A] — [2612.13752](https://arxiv.org/abs/2612.13752)
- "Merge experts to compress": REAP argues pruning beats merging on generative tasks because merging loses the router's fine-grained control; tested from 20B to 1T parameters, near-lossless code generation after pruning 50% of experts in Qwen3-Coder-480B and Kimi-K2 [A]; REAM (Apr 2026) responds that merging improves pruning [S] — [REAP 2510.13999](https://arxiv.org/abs/2510.13999); [REAM 2604.04356](https://arxiv.org/pdf/2604.04356)
- "Utilisation statistics tell you which experts matter": a 2026 preprint reports a three-model null result for predicting removable experts from population-level routing statistics [S; the arXiv ID was not confirmed, the candidates in the result list were 2605.20982 and 2606.10703] — [2605.20982](https://arxiv.org/html/2605.20982)
- "Forgetting in MoE continual learning is a routing problem": a Feb 2026 preprint attributes it mainly to multi-head attention upstream of routing [S] — [2602.12587](https://arxiv.org/html/2602.12587v1)
- "MoE is more data-hungry": the ICLR 2026 oral concedes extra data is the trade-off and proposes data reuse [A]; the Oct 2026 theory paper says sparsity saves compute, not samples [A] — [2506.12119](https://arxiv.org/abs/2506.12119); [2610.15039](https://arxiv.org/abs/2610.15039)

### Inferences
- The "routing does not matter" evidence is all at or below about 100M parameters (Fan et al., Equifinality) or is theory in the infinite-width limit, whereas the "routing matters" evidence comes from frozen 7B-30B checkpoints after training (Misrouted, quantisation oracle, merging). These are compatible if routing is unimportant on average but decisive on a minority of hard tokens. Nobody has tested that reconciliation directly.
- The four interpretability accounts (task experts, superposed features, geometry-only, monosemantic paths) each used different models, layers and metrics. Without a shared protocol none refutes another. This is a methodology gap more than an empirical one.
- The serving-cost dispute hinges on q, the dense-size multiplier needed to match MoE quality. The qs paper treats q analytically; the ICLR 2026 equal-resource checkpoints and the NeurIPS 2026 MoE-to-dense pipeline could supply measured values of q, but I found no paper that does so.
- The sparsity-versus-reasoning result (Nakamura) is in direct tension with the industry move to roughly 1-9% activation. Either the result does not hold at frontier scale and with shared experts, or labs are trading reasoning quality for cost. I found no public study that decides this.

### Gaps
- Replication failures as such: I found no paper explicitly titled or framed as a failed replication of an MoE result. The negative results above are new experiments, not replications.
- For several [S] items (ICLR equal-resource paper's reasoning/SFT statements, the 20% figure) I have only search summaries and non-peer-reviewed slides; the quantitative claims should be checked against the PDF before being quoted.
- I did not find direct evidence on whether production labs ablate learned versus fixed routing; nothing public surfaced.

## 4. Where are the evaluation and methodology gaps?

### Takeaway
There is no agreed protocol for comparing MoE with dense or with other MoEs: conclusions flip depending on whether total parameters, active parameters, FLOPs, tokens or wall-clock are matched, and pretraining loss does not predict downstream reasoning. Routing statistics have no reporting standard, the routing-mechanism papers I saw are mostly small-scale with few seeds, and explicit tests of whether small-scale routing conclusions transfer to larger models are rare (the Amazon testbed's 35x scale-up claim is the only one I found).

### Cited Findings
- No published routing-statistics checklist or disclosure standard for MoE model cards surfaced in a targeted search; what exists is tool documentation, for example NVIDIA NeMo AutoModel's per-layer load-balance metrics (entropy-based diversity score and utilisation ratio) [S] — [NVIDIA NeMo AutoModel docs](https://docs.nvidia.com/nemo/automodel/v0.5/nemo-automodel/nemo_automodel/components/moe/load_balance_metrics)
- The quantisation study explicitly prescribes that papers "report the routing-change rate" yet shows that the rate alone is misleading (flips predict less damage) [A] — [2612.13752](https://arxiv.org/abs/2612.13752)
- The routing-repair study recommends comparing router changes "against same-size noise rather than counting them alone" [A] — [2612.12529](https://arxiv.org/abs/2612.12529)
- Matched-what problem: the ICLR 2026 oral says prior work leaves total parameters uncontrolled and fixes total parameters, compute and data [A, slides S]; the ICLR 2026 reasoning oral shows identical training loss with different active compute gives different reasoning accuracy [A]; the qs paper says "training FLOP efficiency is an incomplete proxy for inference performance" [A]; a 2024 paper already argued speed-accuracy comparisons need wall-clock accounting [S] — [2506.12119](https://arxiv.org/abs/2506.12119); [Nakamura et al.](https://iclr.cc/virtual/2026/oral/10008991); [2603.08960](https://arxiv.org/abs/2603.08960); [2405.15052](https://arxiv.org/pdf/2405.15052)
- Active parameters are themselves ambiguous: a blog reports DeepSeek V4.1-Flash at about 8B active in prefill and 16B in decode, and Qwen4-35B-A3B's "35B" excludes embeddings (about 56B stored) [A/S, secondary sources] — [dev.to](https://dev.to/ai_maya_063fc568e157562fd/the-great-sparsification-2026-open-weight-moe-models-now-activate-1-to-9-percent-of-their-weights-mg4); [Raschka gallery](https://sebastianraschka.com/llm-architecture-gallery/models/qwen4-35b-a3b/)
- Small scale and seeds: Equifinality (76-84M parameters) used equivalence testing over 3 seeds for its main comparison but single-seed runs for hash/random/top-1 baselines [A]; the crosscoder MoE-vs-dense comparison uses 5-layer models [A]; LibMoE covers 0.15B-0.68B language models [S] — [2604.14419](https://arxiv.org/abs/2604.14419); [2603.05805](https://arxiv.org/abs/2603.05805); [LibMoE](https://arxiv.org/pdf/2411.00918v3)
- Transfer claims: the Amazon testbed states its balancing-scope finding "holds for models 35x larger"; the abstract gives no sizes [A] — [2604.07030](https://arxiv.org/abs/2604.07030)
- Benchmarks that exist: LibMoE (algorithm benchmarking, v4 Feb 2026) and MoE-CAP (cost-accuracy-performance of MoE systems with sparsity-aware metrics) [S]; neither compares MoE with quality-matched dense serving — [LibMoE](https://arxiv.org/abs/2411.00918); [MoE-CAP](https://arxiv.org/pdf/2412.07067v5)
- Safety evaluation caveat: a pruning paper warns that agreement with the original model on safety inputs "measures predictive fidelity, but does not establish safety or preservation of alignment" [S] — [RAZOR 2609.30465](https://arxiv.org/pdf/2609.30465)
- Unlearning/editing evaluation caveat: routing shifts can make edits and unlearning look successful without removing knowledge; GRIP reports over 95% routing stability as a control [S] — [GRIP 2601.16905](https://arxiv.org/pdf/2601.16905.pdf); [MoEEdit 2602.10965](https://arxiv.org/abs/2602.10965)
- Publishing raw routing traces has a privacy cost: expert selections alone allow token reconstruction, and the authors say they should be treated as sensitive as the text [S] — [2602.04105](https://arxiv.org/abs/2602.04105)
- Hardware/system results are mostly simulated and self-reported [S] — [ELMoE-3D 2604.14626](https://arxiv.org/pdf/2604.14626)

### Inferences
- A minimal reporting set that the 2026 literature implies but nobody has codified: per-layer load distribution and entropy at stated batch scope; routing-change rate versus a same-norm noise control after any intervention; total, stored and active parameters separately for prefill and decode; activation rate; number of distinct experts touched per batch; data and compute matched explicitly; and at least three seeds with equivalence tests. A paper that proposes this and re-scores a sample of 2025-2026 routing papers against it appears to be open (verified by search for a reporting standard; latest item checked 18 Dec 2026).
- Because pretraining loss and reasoning accuracy decouple under sparsity, any routing paper that reports only perplexity (common at small scale, for example Equifinality) cannot support claims about reasoning-heavy use.
- Production reports' missing ablations cannot be assessed from what I gathered; this is an inference from absence, not a finding.

### Gaps
- I did not open any production model technical report, so the statement that they under-report routing statistics and ablations is unverified by me.
- I found no study quantifying run-to-run or batch-composition non-determinism of MoE outputs, which the Zhang et al. survey lists as a deployment issue; not searched in depth.
- I found no energy-measurement study specific to MoE versus dense; not searched in depth.

## 5. Which directions are feasible for an academic group or individual with modest compute, and which are effectively closed?

### Takeaway
The feasible frontier is post-hoc science on open checkpoints (OLMoE-1B-7B, DeepSeek-V2-Lite, GPT-OSS-20B, Qwen3-30B-A3B and now Qwen4-35B-A3B) plus small-scale pretraining at up to roughly 2-3B parameters; controlled pretraining-scale comparisons, trillion-parameter serving work and frontier-sparsity regimes are closed without industrial compute, although the ICLR 2026 equal-resource checkpoints and the Nakamura logs are public and re-analysable. The best-looking open candidates combine low crowding with single-GPU feasibility: practical correction of misrouting on hard tokens, an adjudication benchmark for specialisation claims, measured dense-vs-MoE serving cost, and router-level circuit analysis.

### Cited Findings

#### Resources that exist
- De facto academic testbeds in 2026 papers: Qwen3-30B-A3B, GPT-OSS-20B, DeepSeek-V2-Lite and OLMoE-1B-7B (used together in the misrouting study); Qwen3-30B-A3B, DeepSeek-V2-Lite and GPT-OSS-20B (NeurIPS oral); OLMoE-1B-7B (routing-flexibility study); gpt-oss-20b (RouterInterp) [A] — [2605.07260](https://arxiv.org/abs/2605.07260); [Kim et al.](https://neurips.cc/virtual/2026/oral/150473); [2612.28906](https://arxiv.org/abs/2612.28906); [RouterInterp](https://proceedings.mlr.press/v306/lasy26a.html)
- Very large open checkpoints are usable for one-shot methods: REAP ran on models from 20B to 1T parameters including Qwen3-Coder-480B and Kimi-K2 [A]. The hardware used is not stated in the abstract — [REAP 2510.13999](https://arxiv.org/abs/2510.13999)
- Public pretraining artefacts: all checkpoints from the ICLR 2026 equal-resource study (about 250 models at 2B and 7B) [A]; code, data sources and logs from the ICLR 2026 sparsity-reasoning study [A] — [2506.12119](https://arxiv.org/abs/2506.12119); [Nakamura et al.](https://iclr.cc/virtual/2026/oral/10008991)
- Small-scale training: nanoMoE (nanoGPT fork; 6 layers, 8 experts, 2 active, OpenWebText; README estimates about 5 days on commodity RTX 3090-class hardware) [S]; a Hugging Face blog describes training a 2.7B MoE from scratch for about $200 [S, title only]; a March 2026 paper pretrains a 2.4B (0.56B active) model on FineWeb-Edu [S]; a 55M-parameter nanoMoE trained on about 25B tokens with two H100s [S]; LibMoE provides standardised pipelines [S] — [nanoMoE](https://cameronrwolfe.substack.com/p/nano-moe); [HF blog](https://huggingface.co/blog/vovaRL/hybernation-models-blog); [Expert Threshold Routing 2603.11535](https://arxiv.org/html/2603.11535); [2506.21551](https://arxiv.org/pdf/2506.21551); [LibMoE](https://arxiv.org/abs/2411.00918)
- Newer small open-weight MoE: Qwen4-35B-A3B (256 experts, 8 routed + 1 shared, per secondary sources) [S] — [Raschka gallery](https://sebastianraschka.com/llm-architecture-gallery/models/qwen4-35b-a3b/)
- Open circuit-tracing tooling exists for open-weights models, with a Neuronpedia front end [S] — [Anthropic open-source circuit tracing](https://anthropic.com/research/open-source-circuit-tracing)

#### What industrial-scale work looks like
- Equal-resource dense-vs-MoE comparison: 50 trillion tokens cumulatively [A] — [2506.12119](https://arxiv.org/abs/2506.12119)
- Pretraining-scale compression (SlimQwen, May 2026): pruning a pretrained MoE beats training the target architecture from scratch at the same budget [S; arXiv ID inferred as 2605.08738, not confirmed] — [2605.08738](https://arxiv.org/html/2605.08738v1)
- Wide expert-parallel serving: profiling with 100k+ traces on Llama 4 Maverick, DeepSeek V3 and Qwen3-230B-A22B; fault handling at the scale "where EP is needed" [S] — [2604.23150](https://arxiv.org/html/2604.23150v1); [2605.10670](https://arxiv.org/html/2605.10670v1)

#### Closest prior work for the candidates below (not already cited above)
- kNN-MoE (Jan 2026, v2 May 2026): builds an offline memory of router inputs paired with likelihood-maximising expert assignments and blends retrieved assignments with the frozen router; tested on OLMoE, GPT-OSS and Qwen3 on GPQA, MMLU, USMLE, MedMCQA; adds inference latency [S] — [2601.02144](https://arxiv.org/abs/2601.02144)
- A preliminary section in an Oct 2026 transcoder paper inspected "a handful" of attribution graphs on routed-MoE models by hand and found over half of a layer's influence concentrated in the top two experts, noting this may reflect a flaw in the attribution-graph formulation [S] — [2610.24521](https://arxiv.org/pdf/2610.24521)
- Expert-level editing and localisation: MoEEdit (per-expert null-space projection), XICI (cross-lingual contrast localisation), expert-aware causal tracing (EMNLP 2026) reporting that two MoE models show different expert-level structure [S] — [MoEEdit](https://arxiv.org/abs/2602.10965); [XICI 2603.17102](https://arxiv.org/abs/2603.17102); [EMNLP main.1422](https://aclanthology.org/2026.emnlp-main.1422.pdf)
- Routing privacy: token reconstruction from expert selections, where noise reduces but does not eliminate leakage; MoEcho hardware side channels; RepetitionCurse (routing latency as side channel, out-of-distribution prompts manipulating routing) [S] — [2602.04105](https://arxiv.org/abs/2602.04105); [MoEcho 2508.15036](https://arxiv.org/html/2508.15036v1); [RepetitionCurse 2512.23995](https://arxiv.org/html/2512.23995v1)
- Compression-safety interaction: SafeStart (Nov 2026) addresses "the overlooked safety cost of active expert reduction in MoE LLM serving" and cites work finding static MoE compression degrades safety [S] — [SafeStart 2611.06147](https://arxiv.org/pdf/2611.06147)
- Serving locality: per-expert prefill and decode activations correlate at 0.70-0.92 across three MoE models (ELDR, Jul 2026); cache sizes about twice the active experts work well across 20 MoE LLMs [S] — [ELDR 2607.00466](https://www.alphaxiv.org/abs/2607.00466); [2505.16056](https://arxiv.org/html/2505.16056v3)
- Cross-layer structure: PathMoE shares router parameters across blocks of layers and reports 31% higher Jaccard path consistency; a Feb 2026 preprint uses a cross-layer loss instead [S] — [PathMoE 2603.18297](https://arxiv.org/abs/2603.18297); [2602.14159](https://arxiv.org/html/2602.14159)
- Test-time routing: Expert-Sample (v2 May 2026), HyPER (Feb 2026), Dynamic Experts Search (2025), on-the-fly rewiring (2025) [S] — [2602.02443](https://arxiv.org/html/2602.02443v1); [2602.06527](https://arxiv.org/html/2602.06527); [2509.22572](https://arxiv.org/html/2509.22572v1); [2510.14853](https://arxiv.org/html/2510.14853v1)
- Hallucination and routing: a 2026 preprint argues top-k routing with balancing losses leaves factual experts under-selected and reactivates dormant experts at inference (Qwen3-30B-A3B, DeepSeek) [S] — [2604.14246](https://arxiv.org/pdf/2604.14246)

### Inferences

Candidate inventory. Each entry gives gap, why it matters, closest work and what it does not do, crowding, resources, and verification status. "Latest checked" is the date of the newest relevant item I saw.

#### Tier A: open, thinly populated, single-GPU or small-cluster feasible

**C1. Practical correction of misrouting on hard tokens (router-only post-training with outcome-level signal).**
- Gap: the router is uninformative exactly on the fragile tokens that decide hard reasoning, and better equal-compute routes exist but are not chosen; no practical, non-oracle selector exists.
- Why it matters: a per-token oracle removes about 99% of 4-bit quantisation damage, and a final-layer router-only update already moves AIME/HMMT pass@K, so the upside is large and the trainable parameter count tiny.
- Closest work and what it lacks: "When Are Experts Misrouted?" (8 May 2026) updates only the final-layer router and reports no effect sizes in the abstract; kNN-MoE (Jan 2026) retrieves assignments at latency cost and tests multiple-choice QA only; the quantisation paper's oracle is not realisable; DenseMixer improves router gradients in post-training but is not targeted at fragile tokens. Nobody trains all routers with a reasoning-outcome objective, tests transfer across task families, or checks interaction with compression.
- Crowding: 4 papers, all May-Dec 2026; emerging fast, so speed matters.
- Resources: frozen experts, router parameters only; OLMoE on one GPU, Qwen3-30B-A3B or GPT-OSS-20B on one to two 48-80GB GPUs.
- Status: verified by search; latest checked 8 Dec 2026 (2612.12529). The quantisation paper (2612.13752) is also relevant but its date is inconsistent on the arXiv page.

**C2. Does the "sparsity hurts reasoning at equal loss" effect come from misrouting, missing redundancy, or lost active capacity?**
- Gap: the ICLR 2026 oral documents the effect and shows RL and test-time compute do not fix it, but offers no mechanism; the Dec 2026 "no repair" result and the misrouting result are candidate mechanisms never connected to it.
- Why it matters: industry is moving to roughly 1-9% activation (secondary sources); if the effect is router-reachable it is cheap to fix, if it is capacity it is a hard limit.
- Closest work and what it lacks: Nakamura et al. vary sparsity but do not intervene on routing; Misrouted studies fixed checkpoints without a sparsity sweep; the repair study does not relate damage to task type.
- Crowding: 3 papers touching it, none joining them.
- Resources: re-analysis of released logs and code from Nakamura et al. and public equal-resource checkpoints at 2B/7B; interventions are inference-time. Single GPU to small cluster.
- Status: verified by search (no mechanism paper found); latest checked 8 Dec 2026.

**C3. An adjudication benchmark for expert-specialisation claims.**
- Gap: four incompatible accounts (task experts; superposed features; geometry-only; monosemantic paths) were each shown on different models with different metrics, and a source states there are no established specialisation metrics.
- Why it matters: pruning, safety localisation, editing and serving-placement papers all assume one of these accounts.
- Closest work and what it lacks: Herbst et al., RouterInterp (gpt-oss-20b only), Myth (five models, correlational), Ye et al. (workshop). None runs competing units of analysis (neuron, expert, path, SAE feature, hidden-state cluster) on the same models with shared causal tests (ablation, steering, prediction of routing on held-out rollouts), and none tests whether accounts change with layer depth or in reasoning models, where Myth reports deep-layer uniformity.
- Crowding: 12+ papers in the area, but zero comparative benchmarks found.
- Resources: single GPU for OLMoE and DeepSeek-V2-Lite; SAE availability is the constraint for larger models.
- Status: verified by search; latest checked 4 Nov 2026 (2611.05919).

**C4. Router-inclusive circuit analysis (transcoders/attribution graphs where the routing decision is a node).**
- Gap: no paper builds transcoders for MoE layers with the router as an explicit circuit component; the only attempt is a hand inspection of a few graphs that itself suspects the formulation is wrong for MoE.
- Why it matters: top-k selection is a discrete, input-dependent non-linearity that the standard linearised replacement model does not represent; all other MoE interpretability is correlational or ablation-based.
- Closest work and what it lacks: arXiv 2610.24521 (preliminary section); RouterInterp (SAE features that predict routing, no circuits).
- Crowding: 1 preliminary.
- Resources: training per-expert or cross-expert transcoders on OLMoE-1B-7B is feasible on a few GPUs; GPT-OSS-20B is heavier but done for SAEs already.
- Status: verified by search; latest checked Oct 2026.

**C5. Measured, not modelled, serving cost of MoE versus quality-matched dense.**
- Gap: the 4.5x dense advantage claim rests on an analytical inequality; q is assumed, not measured, and no independent benchmark exists.
- Why it matters: it challenges the core economic argument for MoE and proposes "train MoE, serve dense".
- Closest work and what it lacks: qs inequality (analytical, hardware-vendor authors); MoE-CAP (benchmarks MoE systems, not against matched dense); Kim et al. (shows MoE-to-dense quality, not serving economics); equal-resource ICLR study (training-side matching only).
- Crowding: 1 analytical paper on the comparison; 12+ on MoE serving itself.
- Resources: inference only. Matched pairs can come from the public equal-resource checkpoints (2B/7B) or by reproducing MoE-to-dense on DeepSeek-V2-Lite/Qwen3-30B-A3B (about 4B tokens of distillation, which is a multi-GPU-week job). Throughput measurement across batch size and context length needs one multi-GPU node.
- Status: verified by search; latest checked Dec 2026 (NeurIPS oral).

**C6. MoE reporting standard plus re-scoring of recent routing papers.**
- Gap: no reporting checklist for routing statistics or matching protocol exists; individual papers now recommend ad hoc controls (same-norm noise, routing-change rate).
- Why it matters: Question 4.
- Closest work and what it lacks: LibMoE, MoE-CAP, NeMo metrics; none is a protocol or audits the literature.
- Crowding: 0 found. Risk: low novelty perception unless paired with experiments showing conclusions flip under the protocol.
- Resources: minimal; small-scale reproductions on one GPU.
- Status: verified by search; latest checked 18 Dec 2026.

**C7. Controlled study of whether MoE is harder to fine-tune than matched dense.**
- Gap: no 2026 head-to-head study found; evidence is anecdotal and method papers each fix one symptom.
- Why it matters: PEFT, RL post-training, safety tuning and unlearning papers each report a routing-specific failure.
- Closest work and what it lacks: ICLR equal-resource paper (SFT as a side result); 2021 and 2024 studies (old recipes).
- Crowding: 7+ method papers, 0 controlled comparisons.
- Resources: public matched dense/MoE checkpoints at 2B and 7B make this a single-to-few-GPU project.
- Status: verified by search; latest checked 17 Dec 2026 (ShLoRA).

**C8. Routing behaviour as context grows (long-context routing).**
- Gap: no study isolates context length or position-in-rollout as a driver of routing change or collapse.
- Why it matters: serving penalties are claimed to be worst at long context; Myth reports prompt-level routing does not predict rollout-level routing and deep-layer uniformity in reasoning models; MoEZip (NeurIPS 2026) ties KV-cache compression to routing.
- Closest work and what it lacks: 2505.16056 measures local routing consistency by domain, not length; Ye et al. report position is carried in content and does not drive selection, which is not the same as stability over long rollouts.
- Crowding: 0 direct.
- Resources: inference traces on open models; memory for long contexts is the constraint (one 48-80GB GPU for OLMoE/GPT-OSS-20B).
- Status: verified by search (two searches); latest checked Dec 2026.

**C9. Making models robust to misroutes (training for "repair").**
- Gap: MoE transformers do not repair routing errors and are less noise-damping than dense models; nobody has tried training-time route noise or dropout to induce repair, nor asked whether shared-expert size controls robustness.
- Why it matters: quantisation, pruning, merging, routing attacks and load-shedding all inject misroutes.
- Closest work and what it lacks: 2612.12529 (diagnosis only); RoE (inference-time routing noise as an ensemble, no training); HARC (post-hoc calibration after merging).
- Crowding: 2-3, all very recent.
- Resources: small-scale pretraining (nanoMoE or 0.5-2.5B) plus fine-tuning open checkpoints.
- Status: verified only indirectly (the Dec 2026 paper is the first I found on repair); latest checked 8 Dec 2026.

#### Tier B: open but either contested ground, moderately crowded, or needing pretraining at small scale

**C10. Learned versus fixed/random routing tested at ≥1B scale with downstream and reasoning metrics.** Gap: all "routing does not matter" evidence is ≤100M parameters or theory; a search for a billion-scale frozen-random-router study found none. Closest: Fan et al. 2024, Equifinality, Self-Routing, Grouter (fixed but distilled, not random), Why Routers Freeze. Missing: scale, reasoning evaluation, multi-seed. Crowding: 12+ routing-mechanism papers, but none at scale. Resources: several pretraining runs at 1-2.5B; feasible for a well-resourced academic lab, not an individual. Status: verified by search; latest checked Dec 2026.

**C11. Principled non-uniform load targets and the quality-latency frontier.** Gap: uniform balance is contested but no one derives or sweeps target load distributions jointly with serving cost; post-hoc rebalancing has little slack. Closest: Router Prior Bias, 2505.22323, similarity-preserving routers (NeurIPS 2026), Hierarchical MoE (2605.08292), Amazon testbed. Missing: joint systems-quality optimisation and theory for the optimal distribution. Crowding: 10+. Resources: small-scale pretraining plus a serving simulator. Status: asserted by surveys and partly verified; latest checked 18 Dec 2026. Source for Hierarchical MoE: [2605.08292](https://arxiv.org/html/2605.08292v1).

**C12. Fair, compute-matched evaluation of routing-based test-time methods.** Gap: RoE, Expert-Sample, HyPER, DES and Routes of Reasoning are not compared with each other or with plain self-consistency at matched compute, and Nakamura reports test-time compute does not fix sparsity's reasoning gap. Crowding: 6+ and rising; high scoop risk. Resources: single GPU. Status: not verified for a comparison paper; latest checked 4 Nov 2026.

**C13. Defences for routing-trace privacy.** Gap: token reconstruction from expert selections survives noise; no principled defence found, and the issue interacts with decentralised/disaggregated serving and with any routing-statistics disclosure. Crowding: 3-4. Resources: single GPU. Status: partially verified (search targeted leaks, not defences); latest checked Mar 2026 revision of 2602.04105.

**C14. Path-level methods.** Gap: if paths, not experts, are the meaningful unit, then pruning, caching, prediction and safety localisation should be re-done at path level; only PathMoE (training-time) and descriptive work exist. Crowding: 4-5. Resources: single GPU for analysis; pretraining for architectural variants. Status: not verified for path-level compression/caching; latest checked Sep 2026 (2609.02404, title only).

**C15. Scaling up MoE-vs-dense model diffing.** Gap: the only crosscoder comparison is 5 layers and 5 pages; public matched 2B/7B dense and MoE checkpoints now exist. Crowding: 1. Resources: crosscoder training on 2B models, a few GPUs. Status: verified by search; latest checked Mar 2026.

**C16. Unlearning/editing verification under routing shift.** Gap: routing shift can fake success; 4 method papers but no benchmark that separates genuine removal from rerouting. Crowding: 4. Resources: single GPU. Status: not verified for a benchmark; latest checked EMNLP 2026.

#### Tier C: effectively closed, saturated, or industrial-only
- New one-shot expert pruning/merging/quantisation scores: saturated (12+), with a NeurIPS 2026 oral and REAP setting strong baselines, and negative results undermining common heuristics. (REAP's venue is unconfirmed: a search summary says ICLR 2026, but the arXiv page I opened names no venue.)
- New LoRA-placement schemes for MoE: saturated (7+), latest 17 Dec 2026.
- Continual learning by adding experts: saturated (7+), with an ICML 2026 paper.
- New routing-based jailbreaks: saturated (9+); the compression-safety interaction I suspected was open is at least partly taken (SafeStart, Nov 2026).
- Expert-activation predictors and cache policies for offloading: saturated (10+).
- Controlled scaling-law or equal-resource studies beyond 7B, pretraining-scale compression, wide expert-parallel serving and fault tolerance, and anything requiring 300+ expert or trillion-parameter checkpoints at full precision: industrial compute only.
- MoE-specific accelerators: open to architecture groups with simulators; closed to others.

### Gaps
- Hardware requirements per candidate are my estimates from model sizes, not sourced figures.
- I did not confirm whether the Amazon routing testbed or the Qwen4-35B-A3B weights and configuration are publicly downloadable; the latter rests on secondary sources.
- For C9, C12, C14 and C16 I did not run a dedicated closing-work search; treat them as plausible rather than verified.
- SAE/transcoder availability for each open MoE checkpoint was not checked.

## 6. Are there promising cross-pollination opportunities that almost nobody has tried?

### Takeaway
Yes, but unevenly: classical mixture-model statistics, agentic-workload analysis and recommender-style multi-gate designs have essentially no presence in LLM-MoE work that I could find, whereas SAEs, test-time compute and hardware co-design are already active. Neuroscience-inspired and retrieval-augmented routing each have one or two papers and no independent follow-up.

### Cited Findings
- Classical statistics: dendrograms of mixing measures give a consistent, sweep-free selector of the number of experts from a single over-fitted fit, for Gaussian-gated (2025), softmax-gated Gaussian (2025) and multinomial-logistic MoE (2026); a search found no application to LLM experts. The nearest LLM method, HC-SMoE, merges experts by hierarchical clustering without a statistical selection criterion [S; HC-SMoE's arXiv ID inferred as 2410.08589] — [2505.13052](https://arxiv.org/pdf/2505.13052); [2510.12744](https://arxiv.org/pdf/2510.12744); [2602.07997](https://arxiv.org/pdf/2602.07997); [HC-SMoE](https://www.arxiv.org/pdf/2410.08589)
- Classical statistics: sigmoid gating is argued to be more sample-efficient than softmax gating, extended in a 2025 paper (revised Feb 2026) to the normalised sigmoid gating used in DeepSeek-V3 [S] — [2505.10860](https://www.arxiv.org/pdf/2505.10860)
- Recommender multi-gate MoE: task-specific gates over shared experts appear in LLM work as task-aware gating in sparse MoE (2022, task ID supplied), a two-stage gate-then-expert design in a vision-language-action model (2025), and LoRA-expert variants (T-REX, AT-MoE) [S] — [MT-TaG 2204.07689](https://arxiv.org/pdf/2204.07689); [2508.05186](https://arxiv.org/pdf/2508.05186); [T-REX 2404.08985](https://arxiv.org/pdf/2404.08985); [AT-MoE 2410.10896](https://arxiv.org/pdf/2410.10896)
- Neuroscience: MiCRo (ICLR 2026 poster) partitions a pretrained LM's layers into four expert modules aligned with human cognitive networks; ablating a module degrades the corresponding benchmarks and routing can be steered; BrainMoE (AACL 2026) extends to six experts for multimodal reasoning. No independent replication surfaced [S] — [MiCRo](https://iclr.cc/virtual/2026/poster/10007619); [BrainMoE](https://aclanthology.org/2026.aacl-long.271.pdf)
- SAEs: RouterInterp uses SAE features to explain routing (ICML 2026) [A]; crosscoders diff MoE and dense (toy scale) [A]; MoE-X builds interpretability into experts (2025) [S]; Scale SAE is a multi-expert SAE (late 2025) [S] — [RouterInterp](https://proceedings.mlr.press/v306/lasy26a.html); [2603.05805](https://arxiv.org/abs/2603.05805); [MoE-X 2503.07639](https://arxiv.org/html/2503.07639v1); [Scale SAE 2511.05745](https://www.arxiv.org/pdf/2511.05745)
- Retrieval: kNN-MoE is the only retrieval-augmented routing paper surfaced [S] — [2601.02144](https://arxiv.org/abs/2601.02144)
- Test-time compute and reasoning: linear probes on router logits predict six reasoning behaviours nearly as well as residual-stream probes with about half the features, and router edits cut reasoning tokens by a median 30.4% [A] — [Routes of Reasoning 2611.05919](https://arxiv.org/abs/2611.05919)
- Agentic systems: a search for MoE routing or serving analysis on agentic or tool-use workloads found none; the nearest are task-aware co-activation placement (June 2026), a profiling study showing expert popularity shifts across task families, and LightMoE's observation that edge requests arrive in semantically correlated streams [S] — [2606.01007](https://arxiv.org/pdf/2606.01007); [2604.23150](https://arxiv.org/html/2604.23150v1); [LightMoE](https://aclanthology.org/2026.findings-acl.1062.pdf)
- Hardware co-design: at least six architecture papers; ADCs account for more than 60% of chip area in one PIM design; no commercial MoE-specific chip found [S] — [2602.10254](https://arxiv.org/html/2602.10254)
- Uncertainty: router entropy as aleatoric uncertainty with a noted failure mode where out-of-distribution tokens give small logits yet low entropy (ACL 2026) [S]; a search found no direct study of routing entropy as a hallucination detector for large LLMs [S] — [ACL 2026 long.1801](https://aclanthology.org/2026.acl-long.1801.pdf)
- Multi-tenant serving meets adaptation: ShLoRA shares one adapter per expert-parallel device so all of a tenant's tokens on a device use the same adapter weights [A] — [2612.29764](https://arxiv.org/abs/2612.29764)

### Inferences

**X1. Statistical model selection for expert count and merging in LLM MoEs (mixture-model theory to compression).** Nobody has tested whether a dendrogram-style criterion on router/expert parameters predicts how many experts per layer are really needed, or allows non-uniform expert counts by layer. It would give compression a principled stopping rule in a saturated area whose heuristics are failing (utilisation statistics do not predict removable experts; pruning versus merging is disputed). Risk: the theory assumes Gaussian or multinomial-logistic experts and an MLE fit, so transfer to deep top-k transformers is speculative. Crowding: 0 found. Resources: single GPU on open checkpoints. Verified by search; latest checked Feb 2026 (2602.07997).

**X2. Per-task or per-tenant gates over a frozen expert pool (recommender MMoE to LLM MoE).** The MMoE idea maps onto "swap the router, keep the experts": a new gate per task or tenant costs a few megabytes, composes with multi-tenant serving, and connects directly to the misrouting result that router-only updates move reasoning scores. Existing LLM work either supplies task IDs in 2022-era small models or adds LoRA experts; I found none that learns multiple gates over a pretrained LLM MoE's native experts. The recommender literature's known pathologies (gate polarisation, expert collapse, negative transfer) and remedies are unused. Crowding: 0-1. Resources: single GPU. Partially verified (one search); latest checked Dec 2026.

**X3. Agentic and tool-use workloads as an MoE routing regime.** Agent traces are long, repetitive, structured (tool schemas, JSON) and multi-turn; RepetitionCurse shows repetition skews routing, Myth reports structured reasoning output collapses deep-layer routing, and serving papers show expert popularity is task-dependent. Nobody has characterised routing, load skew, cache behaviour or misrouting on agent traces, despite agents being a dominant deployment. Crowding: 0 found. Resources: trace collection on open models, single GPU; a serving angle needs a multi-GPU node. Verified by search; latest checked Jul 2026 (ELDR).

**X4. Router signals for uncertainty and hallucination in LLMs.** Router logits are a cheap, low-dimensional readout that already predicts reasoning behaviours; whether they detect hallucination or support abstention at LLM scale is untested per one search, and the ACL 2026 paper flags a concrete failure mode to design around. Crowding: 4-5 adjacent, mostly preprints. Resources: single GPU. Partially verified; latest checked Jun 2026.

**X5. Do native MoE experts or paths align with brain functional networks?** MiCRo and BrainMoE impose 4-6 coarse modules by curriculum; no one has asked whether experts or paths that emerge in production MoEs (hundreds per layer) align with fMRI language/multiple-demand/theory-of-mind localisers, which would bear on the specialisation dispute from an independent angle. Crowding: 2 (imposed modules), 0 (emergent). Resources: single GPU plus public neuroimaging benchmarks. Not verified by a dedicated search for the emergent variant.

**X6. Non-parametric or retrieved experts.** kNN-MoE retrieves routing decisions; nobody retrieves experts themselves (an external expert bank addressed by retrieval) or uses a routing memory for continual adaptation instead of adding trained experts. Crowding: 1. Resources: single GPU. Verified by one search; latest checked May 2026 (v2).

**X7. Training for hardware-friendly routing.** Accelerator papers adapt hardware to irregular routing; the reverse (regularising routing for locality, temporal reuse or path constraints so that caching and placement work) appears only incidentally in PathMoE and in Buljić's negative result that post-hoc rerouting has little slack. Crowding: low on the training side. Resources: small-scale pretraining plus a simulator. Not verified by a dedicated search.

- Already active, so not "untried": SAE-based routing analysis, routing as test-time compute, hardware accelerators.

### Gaps
- For X2, X5 and X7 I ran at most one loosely targeted search; closing work may exist under different terminology.
- I found no sources on MoE combined with classical EM-style router training at LLM scale, or on information-theoretic routing beyond one unreviewed Jan 2026 preprint — [2601.03577](https://arxiv.org/html/2601.03577v1). Not searched in depth.
- Practitioner threads, talks and lab engineering blogs were barely covered: one search returned mostly arXiv papers plus an AMD vLLM guide and a community post noting tensor parallelism alone adds unnecessary all-reduce traffic for large MoE models. Unpublished pain points are therefore under-sampled — [AMD vLLM MoE Playbook](https://rocm.blogs.amd.com/software-tools-optimization/vllm-moe-guide/README.html); [DEV Community vLLM guide](https://dev.to/jangwook_kim_e31e7291ad98/vllm-08-native-llama-4-moe-routing-explained-2c2p)
