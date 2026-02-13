# Presentation Topic Guide: Post-Training of Foundation Models

Target: 25-minute presentation (15-20 slides) + open discussion to fill 45 minutes total.

---

## Topic 1: RLHF -- From Theory to Practice

### Slide-by-Slide Outline

**Slide 1 -- Title Slide**
- "RLHF: From Theory to Practice -- Aligning Language Models with Human Preferences"
- Your name, date

**Slide 2 -- Why Alignment Matters**
- Pre-trained LLMs are capable but not steerable
- The gap between "can do" and "should do"
- Concrete examples: helpful vs harmful completions from the same base model

**Slide 3 -- Historical Context**
- Christiano et al. (2017): learning from human preferences in Atari/MuJoCo
- Stiennon et al. (2020): summarization from human feedback
- Ouyang et al. (2022): InstructGPT -- the breakthrough moment
- Timeline showing how RLHF moved from robotics to NLP

**Slide 4 -- The Three-Stage Pipeline**
- Stage 1: Supervised Fine-Tuning (SFT)
- Stage 2: Reward Model (RM) training
- Stage 3: RL optimization (PPO)
- Diagram showing data flow across stages

**Slide 5 -- Reward Modeling: Data Collection**
- Human preference data: pairwise comparisons (chosen vs rejected)
- Annotation guidelines and inter-annotator agreement
- Bradley-Terry model: P(y_w > y_l | x) = sigma(r(x, y_w) - r(x, y_l))
- Practical issues: annotator fatigue, ambiguous pairs, label noise

**Slide 6 -- Reward Modeling: Training**
- Architecture choices: same architecture as policy, or separate
- Loss function: negative log-likelihood of Bradley-Terry
- Calibration and generalization of reward models
- Reward model as a learned proxy for human judgment

**Slide 7 -- PPO for Language Models**
- Standard PPO recap: clipped surrogate objective, value function baseline
- Adaptation to LLM setting: token-level actions, episode = full generation
- The objective: maximize E[r(x, y)] - beta * KL(pi || pi_ref)
- Why KL penalty is essential: prevents reward hacking and mode collapse

**Slide 8 -- KL Penalty Deep Dive**
- Role of the KL term: regularization toward the SFT policy
- Per-token KL vs sequence-level KL
- Choosing beta: too small => reward hacking, too large => no learning
- Adaptive KL controllers (target KL approaches)

**Slide 9 -- Practical Challenge: Reward Hacking**
- Definition: policy exploits reward model imperfections
- Examples: verbose responses, sycophancy, format gaming
- Detection: reward model score goes up, but human preference goes down
- Mitigations: KL penalty, reward model ensembles, iterative retraining

**Slide 10 -- Practical Challenge: Training Instability**
- PPO is notoriously unstable for LLMs
- Large action spaces (vocabulary size ~32k-128k)
- Credit assignment over long sequences
- Hyperparameter sensitivity: learning rate, clip range, number of epochs
- Value function estimation challenges

**Slide 11 -- Infrastructure and Scale**
- Simultaneous inference (rollouts) and training (gradient updates)
- Memory: 4 models in memory (policy, ref policy, reward model, value head)
- Distributed training: tensor parallel, pipeline parallel for each model
- Latency: rollout generation is the bottleneck

**Slide 12 -- Results and Impact**
- InstructGPT: 1.3B RLHF model preferred over 175B SFT model
- ChatGPT and the impact on the field
- Llama 2 (Touvron et al., 2023): open-source RLHF at scale
- Key metrics: win rate vs SFT, safety benchmarks, helpfulness

**Slide 13 -- The DPO Revolution**
- Rafailov et al. (2023): bypass reward modeling entirely
- Closed-form solution relating optimal policy to reward
- DPO loss: directly optimize policy on preference data
- Advantages: simpler, more stable, less compute

**Slide 14 -- Beyond DPO: The Variant Landscape**
- IPO (Azar et al., 2023): avoids overfitting to deterministic preferences
- KTO (Ethayarajh et al., 2024): works with binary (good/bad) feedback, no pairs needed
- ORPO (Hong et al., 2024): combines SFT and alignment in one stage
- SimPO (Meng et al., 2024): reference-free, uses length-normalized log-prob

**Slide 15 -- Empirical Landscape**
- When does RLHF beat DPO? (iterative settings, on-policy data)
- When does DPO suffice? (static datasets, smaller models)
- The on-policy vs off-policy debate
- Recent results: online DPO, iterative DPO bridging the gap

**Slide 16 -- Open Problems**
- Scalable oversight: aligning on tasks humans cannot evaluate
- Multi-objective alignment: helpfulness vs safety tradeoffs
- Personalization: whose preferences?
- Reward model generalization across domains and capabilities
- Process supervision vs outcome supervision

**Slide 17 -- My Perspective / Key Takeaways**
- RLHF works but is expensive and fragile
- DPO family democratized alignment research
- The field is moving toward online/iterative methods that combine the best of both
- Evaluation remains the bottleneck
- Future: RL for reasoning (GRPO, DeepSeek-R1) may bring PPO-style methods back

**Slide 18 -- Summary and Discussion Prompt**
- Recap the three-stage pipeline
- Key open question: "What is the right level of RL for post-training?"
- Invite discussion

---

### Discussion Preparation for Topic 1

#### 10 Likely Follow-Up Questions

1. "Why not just do more supervised fine-tuning with high-quality data instead of RLHF?"
2. "How do you handle the tradeoff between helpfulness and safety in the reward model?"
3. "What are the failure modes of reward models, and how do you detect them in practice?"
4. "Can you walk through the PPO objective for LLMs in more detail? How does credit assignment work at the token level?"
5. "How do you decide between RLHF and DPO for a new project?"
6. "What is your view on the on-policy vs off-policy debate for preference optimization?"
7. "How do you scale RLHF training -- what are the main engineering bottlenecks?"
8. "How would you approach alignment for a domain where human evaluation is unreliable or expensive?"
9. "What do you think about Constitutional AI / RLAIF as an alternative to human annotation?"
10. "How do recent advances like GRPO and DeepSeek-R1's RL training change the RLHF landscape?"

#### Key Papers to Reference

- **Christiano et al. (2017)** -- "Deep RL from Human Preferences": foundational work applying preference learning to RL agents
- **Stiennon et al. (2020)** -- "Learning to Summarize from Human Feedback": first large-scale NLP application
- **Ouyang et al. (2022)** -- "Training Language Models to Follow Instructions with Human Feedback" (InstructGPT): the paper that launched the ChatGPT era
- **Bai et al. (2022)** -- "Training a Helpful and Harmless Assistant with RLHF" (Anthropic): HH-RLHF dataset and multi-objective framing
- **Touvron et al. (2023)** -- "Llama 2": open-source RLHF at scale, detailed ablations
- **Rafailov et al. (2023)** -- "Direct Preference Optimization": the DPO paper
- **Ziegler et al. (2019)** -- "Fine-Tuning Language Models from Human Preferences": early reward model work
- **Schulman et al. (2017)** -- "Proximal Policy Optimization Algorithms": the PPO algorithm

#### Controversial / Open Questions to Have Opinions On

- Is RLHF fundamentally necessary, or will SFT + careful data curation suffice at scale?
- Does DPO actually optimize the same objective as RLHF, or does the off-policy nature change things?
- Is reward hacking a fundamental problem, or an artifact of weak reward models?
- Should alignment be a separate stage, or integrated into pre-training?
- Will RL-based training (PPO/GRPO style) make a comeback for reasoning tasks?

#### Connections to Practical System Design

- Choice of RLHF vs DPO affects your infrastructure requirements (4 models vs 2)
- Reward model quality is the ceiling for RLHF performance -- invest in data quality
- KL penalty tuning requires extensive ablation and monitoring infrastructure
- Online/iterative methods require inference-training co-design

---

## Topic 2: Direct Preference Optimization and Beyond

### Slide-by-Slide Outline

**Slide 1 -- Title Slide**
- "Direct Preference Optimization and Beyond: Simplifying LLM Alignment"

**Slide 2 -- The RLHF Bottleneck**
- PPO is complex: 4 models, unstable training, many hyperparameters
- Reward model is a learned proxy -- introduces approximation error
- Question: can we skip the reward model and RL entirely?

**Slide 3 -- The Key Insight of DPO**
- The Reward-Policy Mapping: for a given reward function, the optimal policy under KL-constrained RL has a closed-form solution
- r(x, y) = beta * log(pi(y|x) / pi_ref(y|x)) + beta * log Z(x)
- We can reparameterize the Bradley-Terry preference model in terms of the policy directly

**Slide 4 -- DPO Derivation (Intuitive)**
- Start from the RLHF objective: max E[r(x,y)] - beta * KL(pi || pi_ref)
- Optimal policy: pi*(y|x) proportional to pi_ref(y|x) * exp(r(x,y) / beta)
- Invert to express reward in terms of policy
- Substitute into Bradley-Terry model to get DPO loss
- Loss: -log sigma(beta * log(pi(y_w|x)/pi_ref(y_w|x)) - beta * log(pi(y_l|x)/pi_ref(y_l|x)))

**Slide 5 -- DPO in Practice**
- Data: same preference pairs as RLHF reward model training
- Training: standard cross-entropy-like loss, single model + frozen reference
- Gradient analysis: increases probability of preferred, decreases probability of dispreferred
- Implicit reward: beta * log(pi/pi_ref) serves as the learned reward

**Slide 6 -- DPO Advantages**
- Simplicity: no reward model, no RL loop, no value function
- Stability: standard supervised learning-like optimization
- Compute: 2 models instead of 4, no rollout generation
- Accessibility: enabled alignment research at smaller labs and in academia

**Slide 7 -- DPO Limitations**
- Off-policy: trains on data generated by a different (SFT) policy
- Distribution mismatch accumulates: the policy moves away from the data-generating distribution
- Can overfit to the preference dataset
- Does not benefit from exploration or on-policy generation
- Empirically weaker than well-tuned RLHF in some settings (Xu et al., 2024)

**Slide 8 -- IPO: Identity Preference Optimization**
- Azar et al. (2023): DPO overfits when preferences are non-deterministic
- Problem: DPO implicitly assumes the preference data is perfectly separable
- IPO loss: regularizes directly in policy space, not reward space
- Result: more robust to noisy or ambiguous preference labels

**Slide 9 -- KTO: Kahneman-Tversky Optimization**
- Ethayarajh et al. (2024): what if you only have thumbs-up / thumbs-down, not pairs?
- Inspired by prospect theory: losses loom larger than gains
- Loss function treats desirable and undesirable outputs separately
- Practical advantage: much easier to collect binary feedback than pairwise comparisons

**Slide 10 -- ORPO: Odds Ratio Preference Optimization**
- Hong et al. (2024): combine SFT and alignment in a single stage
- Adds an odds-ratio-based penalty to the SFT loss
- No need for a separate reference model
- Reduces total training time and pipeline complexity

**Slide 11 -- SimPO: Simple Preference Optimization**
- Meng et al. (2024): reference-free DPO variant
- Uses average log-probability (length-normalized) as implicit reward
- Adds a target margin gamma to the preference optimization
- Competitive or superior to DPO on benchmarks without needing pi_ref

**Slide 12 -- Other Notable Variants**
- SPIN (Chen et al., 2024): self-play fine-tuning
- DNO (Rosset et al., 2024): direct Nash optimization
- RSO (Liu et al., 2024): rejection sampling optimization
- SPPO (Wu et al., 2024): self-play preference optimization
- The variant landscape is vast -- need principled ways to compare

**Slide 13 -- Empirical Comparisons**
- AlpacaEval, MT-Bench, Arena-Hard as standard benchmarks
- Results are sensitive to: base model, data quality, hyperparameters
- General trends: SimPO and iterative DPO are strong; KTO useful when pairs unavailable
- On-policy variants (online DPO, iterative DPO) consistently improve over offline DPO
- No single method dominates across all settings

**Slide 14 -- The On-Policy / Off-Policy Spectrum**
- Pure offline: DPO, IPO, KTO on static data
- Rejection sampling: generate, filter, then optimize (RSO, RAFT)
- Iterative/online: regenerate data with current policy, repeat (online DPO)
- Full RL: PPO, GRPO with on-policy rollouts and learned reward
- More on-policy generally helps but costs more compute

**Slide 15 -- When to Use What: A Decision Framework**
- Limited compute, static preference dataset => DPO or SimPO
- Noisy preference labels => IPO
- Only binary feedback available => KTO
- Want to combine SFT and alignment => ORPO
- Maximum performance, have compute => Iterative DPO or online RLHF
- Reasoning / verifiable tasks => GRPO or outcome RL

**Slide 16 -- Open Questions and Future Directions**
- How far can offline methods go? Is there a fundamental gap vs on-policy?
- Multi-turn alignment: preference optimization beyond single-turn
- Compositional alignment: combining objectives (helpful, harmless, honest)
- Length bias and verbosity in preference optimization
- Connections to RL for reasoning (GRPO, DeepSeek-R1)

**Slide 17 -- My Perspective**
- DPO was a watershed moment for alignment research
- But the field is converging on hybrid approaches: offline + iterative refinement
- The most impactful open question is how to do preference optimization for multi-step reasoning
- Evaluation methodology matters as much as the method itself

**Slide 18 -- Summary and Discussion Prompt**
- Key question: "Is preference optimization enough, or do we need explicit reward models for the next frontier?"

---

### Discussion Preparation for Topic 2

#### 10 Likely Follow-Up Questions

1. "Can you derive the DPO loss from scratch on the whiteboard?"
2. "What exactly causes the distribution mismatch problem in offline DPO?"
3. "How does the choice of reference model affect DPO training?"
4. "In your decision framework, where would you place GRPO?"
5. "How do you handle length bias in DPO and its variants?"
6. "What is the theoretical relationship between DPO and RLHF -- do they optimize the same thing?"
7. "How do you evaluate whether DPO is overfitting vs. genuinely improving alignment?"
8. "Can DPO-family methods handle safety alignment, or do you need RLHF for that?"
9. "What's your take on the Nash learning / self-play approaches to alignment?"
10. "If you had to bet on one alignment method being standard in 2 years, which would it be?"

#### Key Papers to Reference

- **Rafailov et al. (2023)** -- DPO: the foundational paper
- **Azar et al. (2023)** -- IPO: a general framework for preference optimization
- **Ethayarajh et al. (2024)** -- KTO: alignment from binary feedback
- **Hong et al. (2024)** -- ORPO: combined SFT + alignment
- **Meng et al. (2024)** -- SimPO: reference-free preference optimization
- **Xu et al. (2024)** -- "Is DPO Superior to PPO for LLM Alignment?": head-to-head comparison
- **Tajwar et al. (2024)** -- "Preference Fine-Tuning of LLMs Should Leverage Suboptimally-Rated Responses": data composition matters
- **Guo et al. (2024)** -- "Direct Language Model Alignment from Online AI Feedback" (online RLHF/DPO)
- **Munos et al. (2024)** -- "Nash Learning from Human Feedback": game-theoretic framing
- **Rosset et al. (2024)** -- DNO: direct Nash optimization at scale

#### Controversial / Open Questions

- Is the simplicity of DPO worth the performance gap vs online RL?
- Are we overfitting to AlpacaEval/MT-Bench leaderboards?
- Will offline preference optimization scale to superhuman tasks?
- Is the "variant explosion" productive or are the differences mostly noise?

#### Connections to Practical System Design

- DPO simplifies the training pipeline dramatically (no RL infrastructure needed)
- Iterative DPO requires inference infrastructure for on-policy generation
- Data pipeline design: how to collect, filter, and refresh preference data
- Monitoring: implicit reward (log-ratio) can substitute for explicit reward model scores

---

## Topic 3: Synthetic Data for Post-Training

### Slide-by-Slide Outline

**Slide 1 -- Title Slide**
- "Synthetic Data for Post-Training: Self-Improvement and Beyond"

**Slide 2 -- The Data Bottleneck**
- High-quality human-labeled data is expensive and slow to collect
- Post-training needs diverse, high-quality instruction-response pairs
- Human preferences are inconsistent and hard to scale
- Can models generate their own training data?

**Slide 3 -- Taxonomy of Synthetic Data Approaches**
- Self-distillation: strong model generates data for itself or weaker models
- Self-play: model debates or critiques itself
- RLAIF: AI feedback replaces human feedback
- Evol-Instruct: LLM-based instruction evolution
- Diagram showing the design space

**Slide 4 -- Self-Instruct and Alpaca**
- Wang et al. (2023): bootstrap instructions from a small seed set
- Stanford Alpaca: 52k instructions generated by GPT-3.5 for $500
- Demonstrated that synthetic SFT data can be surprisingly effective
- Limitations: ceiling effect from teacher model quality

**Slide 5 -- Evol-Instruct and WizardLM**
- Xu et al. (2023): evolve instructions via in-depth, in-breadth, and constraint mutations
- Progressively harder and more diverse training data
- WizardLM showed that evolved data beats raw self-instruct data
- Key insight: data difficulty and diversity matter more than quantity

**Slide 6 -- Constitutional AI and RLAIF**
- Bai et al. (2022): replace human preference labels with AI feedback
- Write a "constitution" of principles
- Model critiques and revises its own outputs
- Then train a preference model on AI-generated comparisons
- Scalability: can generate millions of comparisons cheaply

**Slide 7 -- RLAIF at Scale**
- Lee et al. (2023): RLAIF matches or exceeds RLHF performance
- Key finding: AI labels are surprisingly good proxies for human preferences
- Chain-of-thought prompting improves AI judge quality
- Position bias and other AI judge failure modes

**Slide 8 -- Self-Play and Debate**
- SPIN (Chen et al., 2024): model generates "losing" responses, human responses are "winning"
- Self-play trains the model to distinguish its own outputs from human outputs
- Debate (Irving et al., 2018): two copies argue opposing positions
- Theoretical appeal: verification is easier than generation

**Slide 9 -- Synthetic Data for Reasoning**
- STaR (Zelikman et al., 2022): self-taught reasoner -- generate rationales, filter by correctness
- ReST (Gulcehre et al., 2023): reinforced self-training -- sample, filter, fine-tune, repeat
- Synthetic chain-of-thought data for math and code
- Key principle: verifiable domains enable self-improvement

**Slide 10 -- Data Quality Filtering**
- Not all synthetic data is equal -- filtering is essential
- Reward model scoring to rank synthetic outputs
- Execution-based filtering for code (unit tests)
- Consistency filtering: multiple samples, keep consensus
- Perplexity-based and deduplication filtering

**Slide 11 -- Decontamination and Integrity**
- Risk: synthetic data can memorize or regurgitate benchmarks
- N-gram overlap detection with test sets
- Embedding-based similarity checks
- Canary strings and held-out evaluation
- The broader question: are we teaching or just memorizing?

**Slide 12 -- Scaling Laws for Synthetic Data**
- Does more synthetic data always help? Diminishing returns?
- Quality vs quantity tradeoffs
- Diversity is key: 10k diverse examples > 100k similar examples
- Model collapse: iterative self-training can degenerate (Shumailov et al., 2024)
- Need external signal (verification, human data) to maintain quality

**Slide 13 -- Model Collapse**
- Shumailov et al. (2024): models trained on model-generated data lose tails of the distribution
- Progressive narrowing of capability
- Especially problematic for iterative self-training without correction
- Mitigations: mix in human data, use verification, maintain diversity

**Slide 14 -- Case Studies: Successful Synthetic Data Pipelines**
- Phi series (Microsoft): textbook-quality synthetic data for pre-training and post-training
- Nemotron (NVIDIA): synthetic data pipeline for alignment
- Llama 3 (Meta): extensive synthetic data in post-training
- Common pattern: strong teacher + quality filtering + diverse prompts

**Slide 15 -- Risks and Limitations**
- Synthetic data inherits biases of the generating model
- "Homogenization": reducing diversity of model outputs
- Sycophancy amplification through self-reinforcing feedback loops
- Intellectual property and attribution concerns
- Potential for benchmark contamination

**Slide 16 -- Open Questions**
- Can a model improve beyond its own capabilities through self-play? (The "weak-to-strong" question)
- What is the optimal ratio of human to synthetic data?
- How do we detect and prevent model collapse at scale?
- Can synthetic data generation be made more principled (formal guarantees)?

**Slide 17 -- My Perspective**
- Synthetic data is not optional -- it is the dominant paradigm for post-training
- The key challenge is maintaining diversity and avoiding feedback loops
- Verification (for code, math) unlocks the most reliable self-improvement
- For open-ended tasks, human data remains essential as an anchor

**Slide 18 -- Summary and Discussion Prompt**
- Key question: "What are the fundamental limits of self-improvement?"

---

### Discussion Preparation for Topic 3

#### 10 Likely Follow-Up Questions

1. "How do you prevent model collapse when doing iterative self-training?"
2. "What is the right balance between human and synthetic data in a post-training pipeline?"
3. "Can weak models generate useful synthetic data for training strong models?"
4. "How do you measure the quality of synthetic data at scale?"
5. "What is your view on using GPT-4 generated data to train open-source models -- legal and ethical?"
6. "How does synthetic data quality degrade as you iterate?"
7. "Can you give a specific example of a synthetic data pipeline you would design for a new task?"
8. "How do you ensure synthetic data does not contaminate evaluation benchmarks?"
9. "What is the relationship between synthetic data and data augmentation in classical ML?"
10. "Do you think self-play can lead to genuine capability improvement, or just better formatting?"

#### Key Papers to Reference

- **Wang et al. (2023)** -- Self-Instruct
- **Bai et al. (2022)** -- Constitutional AI
- **Lee et al. (2023)** -- RLAIF
- **Xu et al. (2023)** -- Evol-Instruct / WizardLM
- **Chen et al. (2024)** -- SPIN: self-play fine-tuning
- **Zelikman et al. (2022)** -- STaR: self-taught reasoner
- **Gulcehre et al. (2023)** -- ReST: reinforced self-training
- **Shumailov et al. (2024)** -- Model collapse
- **Burns et al. (2023)** -- Weak-to-strong generalization
- **Li et al. (2024)** -- Phi series technical reports

#### Controversial / Open Questions

- Can self-improvement break through capability ceilings, or is human/environmental feedback always needed?
- Is training on AI-generated data "distillation with extra steps" or genuinely novel?
- Should we be concerned about an "AI data monoculture" as synthetic data dominates?
- Is model collapse a practical concern or a theoretical curiosity?

#### Connections to Practical System Design

- Need robust filtering infrastructure (reward models, verifiers, dedup)
- Prompt diversity is a first-order concern -- invest in prompt engineering
- Iterative pipelines need versioning and monitoring for quality drift
- Data mixing ratios require extensive experimentation

---

## Topic 4: Evaluation of Aligned LLMs

### Slide-by-Slide Outline

**Slide 1 -- Title Slide**
- "Evaluation of Aligned LLMs: Are We Measuring the Right Things?"

**Slide 2 -- The Evaluation Crisis**
- We are building systems faster than we can evaluate them
- Goodhart's law: once a measure becomes a target, it ceases to be a good measure
- The gap between benchmark performance and real-world utility
- Evaluation is arguably the most important unsolved problem in LLM alignment

**Slide 3 -- What Are We Measuring?**
- Capabilities: knowledge, reasoning, coding, math
- Alignment: helpfulness, harmlessness, honesty
- Safety: refusal of harmful requests, robustness to adversarial prompts
- Style: fluency, conciseness, formatting
- These dimensions can conflict -- evaluation must handle tradeoffs

**Slide 4 -- Static Benchmarks: The Standard Suite**
- MMLU (Hendrycks et al., 2021): 57 subjects, multiple choice, knowledge breadth
- HumanEval / MBPP: code generation, execution-based evaluation
- GSM8K / MATH: mathematical reasoning
- TruthfulQA: resistance to common misconceptions
- BBH (BIG-Bench Hard): challenging multi-step reasoning

**Slide 5 -- Limitations of Static Benchmarks**
- Contamination: training data may include benchmark questions
- Saturation: top models score 90%+ on MMLU, losing discriminative power
- Format sensitivity: small prompt changes cause large score swings
- Gaming: models can be optimized for specific benchmark formats
- Static benchmarks do not capture open-ended generation quality

**Slide 6 -- LLM-as-Judge: The New Paradigm**
- Use a strong LLM (GPT-4, Claude) to evaluate outputs
- Zheng et al. (2023): MT-Bench and Chatbot Arena framework
- Pairwise comparison: "Which response is better?"
- Pointwise scoring: "Rate this response 1-10"
- Agreement with humans is surprisingly high (80%+ on many tasks)

**Slide 7 -- LLM-as-Judge: Biases and Failure Modes**
- Position bias: preference for the first/second response
- Length bias: longer responses rated higher regardless of quality
- Self-preference: models prefer their own outputs
- Style over substance: fluent but wrong > awkward but correct
- Mitigation: swap positions, control length, use multiple judges, structured rubrics

**Slide 8 -- Chatbot Arena and Elo Ratings**
- Zheng et al. (2023): crowdsourced human evaluation via pairwise battles
- Elo rating system borrowed from chess
- Advantages: organic, adversarial (users try to find weaknesses), continually updated
- Limitations: population bias, prompt distribution skew, non-transitive preferences

**Slide 9 -- AlpacaEval and Arena-Hard**
- AlpacaEval (Li et al., 2023): automated benchmark using GPT-4 as judge
- Length-controlled (LC) variant to mitigate verbosity bias
- Arena-Hard (Li et al., 2024): harder subset of Arena questions, automated evaluation
- High correlation with Chatbot Arena rankings, much cheaper

**Slide 10 -- Human Evaluation Methodology**
- Gold standard but expensive and slow
- Study design: sample size, annotator selection, calibration
- Inter-annotator agreement (Cohen's kappa, Krippendorff's alpha)
- Likert scales vs pairwise comparisons vs ranking
- Cognitive biases: anchoring, order effects, fatigue

**Slide 11 -- Safety Evaluation**
- Red teaming: human adversaries try to elicit harmful outputs
- Automated red teaming: use LLMs to generate adversarial prompts (Perez et al., 2022)
- Jailbreak benchmarks: GCG attacks, prompt injection
- Refusal rate analysis: false positive refusals vs actual harm prevention
- Multi-dimensional: toxicity, bias, privacy, deception

**Slide 12 -- Safety Evaluation Challenges**
- Arms race: new jailbreaks found faster than they are patched
- Defining "harm" is culturally and contextually dependent
- Over-refusal can be as problematic as under-refusal
- Dual-use content: chemistry knowledge, cybersecurity information
- Need both automated and human evaluation for safety

**Slide 13 -- Multi-Turn and Agentic Evaluation**
- Most benchmarks test single-turn interactions
- Multi-turn: MT-Bench, but still limited (2 turns)
- Agentic evaluation: tool use, planning, execution (SWE-bench, WebArena)
- Long-context evaluation: RULER, Needle-in-a-Haystack
- The shift toward task completion rather than response quality

**Slide 14 -- Evaluation for Specific Capabilities**
- Instruction following: IFEval (Zhou et al., 2023) -- verifiable constraints
- Reasoning: chain-of-thought evaluation, process reward models
- Calibration: is the model's confidence appropriate?
- Multilingual evaluation and cross-cultural alignment

**Slide 15 -- Goodhart's Law in Practice**
- Models optimized for AlpacaEval produce verbose, sycophantic responses
- Models optimized for MMLU memorize patterns rather than learn reasoning
- "Teaching to the test" problem
- The case for dynamic, evolving benchmarks

**Slide 16 -- Toward Better Evaluation**
- Capabilities-focused evaluation with held-out test sets and process checking
- Task-based evaluation: can the model actually accomplish real goals?
- Adversarial evaluation: continually updated adversarial benchmarks
- Human-in-the-loop evaluation: combine automated screening with targeted human review
- Evaluation as a first-class research problem

**Slide 17 -- My Perspective**
- Evaluation is the bottleneck for alignment progress
- We need a portfolio approach: no single benchmark is sufficient
- Automated evaluation (LLM-as-judge) is underrated but needs calibration
- The community should invest more in evaluation infrastructure
- Process-based evaluation (checking reasoning steps) is a promising direction

**Slide 18 -- Summary and Discussion Prompt**
- Key question: "How do we evaluate alignment for tasks that exceed human ability?"

---

### Discussion Preparation for Topic 4

#### 10 Likely Follow-Up Questions

1. "How would you design an evaluation pipeline for a new LLM product?"
2. "What do you do when different evaluation methods give contradictory results?"
3. "How do you address benchmark contamination in practice?"
4. "Is Chatbot Arena the best evaluation we have? What are its blind spots?"
5. "How would you evaluate alignment for superhuman capabilities (e.g., advanced code, research)?"
6. "What is your view on LLM-as-judge reliability -- when does it break down?"
7. "How do you evaluate safety without being overly restrictive?"
8. "What is the role of calibration in LLM evaluation?"
9. "How would you measure whether an alignment method actually improved the model vs just improved benchmark scores?"
10. "What evaluation would you prioritize for a reasoning-focused model?"

#### Key Papers to Reference

- **Zheng et al. (2023)** -- MT-Bench and Chatbot Arena
- **Li et al. (2023)** -- AlpacaEval
- **Hendrycks et al. (2021)** -- MMLU
- **Chen et al. (2021)** -- Evaluating Large Language Models Trained on Code (HumanEval)
- **Perez et al. (2022)** -- Red Teaming Language Models with Language Models
- **Zhou et al. (2023)** -- IFEval: Instruction Following Eval
- **Li et al. (2024)** -- Arena-Hard
- **Dubois et al. (2024)** -- Length-Controlled AlpacaEval
- **Jimenez et al. (2024)** -- SWE-bench
- **Srivastava et al. (2023)** -- BIG-Bench

#### Controversial / Open Questions

- Are leaderboards helping or hurting the field?
- Can automated evaluation ever replace human evaluation entirely?
- Is Chatbot Arena's user population representative?
- Should evaluations be public or held out to prevent gaming?

#### Connections to Practical System Design

- Evaluation pipeline must be automated and run continuously (CI/CD for models)
- Need separate evaluation for safety vs capabilities (different stakeholders)
- A/B testing in production is the ultimate evaluation but requires deployment
- Invest in evaluation before investing in training methods

---

## Topic 5: Scaling Post-Training -- From SFT to RLHF to RL

### Slide-by-Slide Outline

**Slide 1 -- Title Slide**
- "Scaling Post-Training: From SFT to RLHF to RL"

**Slide 2 -- The Post-Training Revolution**
- Pre-training gives capabilities; post-training unlocks them
- The cost of post-training is a small fraction of pre-training
- But post-training impact on usability is enormous
- The post-training stack has grown in complexity and importance

**Slide 3 -- The Modern Post-Training Stack**
- Layer 1: Supervised Fine-Tuning (SFT) -- teach format and instruction following
- Layer 2: Preference Optimization (RLHF/DPO) -- align with human preferences
- Layer 3: Task-Specific RL -- optimize for specific objectives (reasoning, coding)
- Layer 4: Safety training -- red teaming, refusal training, safety RLHF
- Diagram showing the pipeline with data flows

**Slide 4 -- SFT Best Practices: Data Quality**
- "Data quality over quantity" is the key lesson of 2023-2024
- LIMA (Zhou et al., 2023): 1000 high-quality examples suffice for strong SFT
- Data quality dimensions: correctness, diversity, complexity, formatting
- Human curation vs automated filtering vs hybrid approaches

**Slide 5 -- SFT Best Practices: Data Mixing and Curricula**
- Mixing ratios: instruction following, conversation, coding, math, creative writing
- Curriculum learning: easy-to-hard ordering can help (or not -- depends on setting)
- Domain proportions: overfitting to one domain hurts others
- Deduplication and diversity sampling

**Slide 6 -- SFT Best Practices: Training Details**
- Learning rate: typically 1e-5 to 5e-5, lower than pre-training
- Epochs: 1-3 epochs (overfitting risk is high with small datasets)
- Packing vs padding: efficient batching of variable-length sequences
- Loss masking: only compute loss on assistant tokens
- Regularization: dropout, weight decay, or just early stopping

**Slide 7 -- RLHF at Scale**
- Lessons from Llama 2, Claude, GPT-4
- Iterative RLHF: multiple rounds of human labeling and RL training
- Rejection sampling as a simpler alternative to PPO
- Data freshness: reward models need retraining as the policy improves
- Infrastructure: co-locating inference and training

**Slide 8 -- Rejection Sampling and Best-of-N**
- Sample N responses, score with reward model, keep the best
- Simple, embarrassingly parallel, no RL infrastructure needed
- Equivalent to a policy improvement step under certain assumptions
- Compute-optimal: diminishing returns beyond N=64 or so
- Used extensively at Meta (Llama 2, 3) and Google (Gemini)

**Slide 9 -- GRPO: Group Relative Policy Optimization**
- DeepSeek (Shao et al., 2024): simplify PPO by removing the value function
- Sample a group of outputs, compute relative advantages within the group
- Advantage = (reward_i - mean_reward) / std_reward
- Dramatically simpler than PPO while maintaining performance
- Key enabler for DeepSeek-R1's reasoning training

**Slide 10 -- Online RL for Reasoning**
- DeepSeek-R1 (DeepSeek, 2025): RL-trained reasoning from scratch
- GRPO with outcome reward models (correctness on math/code)
- Emergent behaviors: chain-of-thought, self-correction, reflection
- Represents a return to RL-heavy post-training for specific capabilities
- Implications: RL is not dead, it just needed the right objective

**Slide 11 -- Process Reward Models**
- Outcome reward: score the final answer (sparse signal)
- Process reward: score each reasoning step (dense signal)
- Lightman et al. (2024): "Let's Verify Step by Step"
- Process RM enables better credit assignment and search
- Training: human annotations of step correctness, or automated methods

**Slide 12 -- Compute-Optimal Post-Training**
- How to allocate compute between pre-training and post-training?
- How to allocate within post-training (SFT vs RLHF vs RL)?
- Scaling laws for post-training are less well established
- General finding: post-training ROI is very high relative to pre-training
- The optimal split is shifting toward more post-training compute

**Slide 13 -- Multi-Stage vs End-to-End**
- Current practice: sequential stages (SFT -> RLHF -> safety)
- Problems: catastrophic forgetting, stage interaction effects
- Alternative: combined objectives (ORPO, joint SFT+RL)
- Alternative: interleaved stages with checkpointing
- No clear winner yet -- pipeline design is empirical

**Slide 14 -- Safety Training at Scale**
- Safety as a separate post-training stage vs integrated throughout
- Red teaming data: human + automated generation
- Safety RLHF: separate reward model for harmlessness
- Constitutional AI: principle-based safety training
- Tension: safety training can reduce helpfulness (alignment tax)

**Slide 15 -- The Frontier: What is Next**
- More RL, less SFT: learning from outcomes rather than demonstrations
- Longer-horizon RL: multi-turn, tool use, agentic optimization
- Personalization: adapting post-training to individual users or use cases
- Efficiency: LoRA, QLoRA, and efficient fine-tuning at scale
- Continual post-training: updating models without full retraining

**Slide 16 -- Case Study: Llama 3 Post-Training Pipeline**
- SFT with diverse, high-quality data
- Multiple rounds of RLHF with rejection sampling
- Tool use training (code interpreter, search)
- Safety training with adversarial data
- Lessons: iteration and data quality matter more than the specific algorithm

**Slide 17 -- My Perspective**
- Post-training is where the most impactful research is happening now
- The trend toward RL (GRPO, outcome RL) is real and important
- But SFT remains the foundation -- you cannot skip it
- The biggest bottleneck is evaluation, not training methods
- Compute allocation between stages is an underexplored research direction

**Slide 18 -- Summary and Discussion Prompt**
- Key question: "What is the optimal post-training recipe in 2025, and how will it change?"

---

### Discussion Preparation for Topic 5

#### 10 Likely Follow-Up Questions

1. "How do you decide the right balance of SFT vs RLHF compute for a new model?"
2. "What does your ideal post-training pipeline look like end-to-end?"
3. "How do you handle catastrophic forgetting across post-training stages?"
4. "What is your take on GRPO vs PPO for RL-based post-training?"
5. "How important is the SFT stage -- could you skip it and go straight to RL?"
6. "How do you scale rejection sampling efficiently?"
7. "What is the role of synthetic data in your post-training pipeline?"
8. "How do you think about the safety-helpfulness tradeoff in practice?"
9. "What are the most promising directions for compute-efficient post-training?"
10. "How does the post-training pipeline change for different model sizes?"

#### Key Papers to Reference

- **Ouyang et al. (2022)** -- InstructGPT: the original post-training recipe
- **Touvron et al. (2023)** -- Llama 2: open-source RLHF at scale
- **Dubey et al. (2024)** -- Llama 3: detailed post-training pipeline
- **Zhou et al. (2023)** -- LIMA: less is more for alignment
- **Shao et al. (2024)** -- GRPO (DeepSeek-Math)
- **DeepSeek (2025)** -- DeepSeek-R1: RL for reasoning
- **Gulcehre et al. (2023)** -- ReST: reinforced self-training
- **Bai et al. (2022)** -- Training a Helpful and Harmless Assistant (Anthropic)
- **Dong et al. (2024)** -- RAFT: reward ranked fine-tuning
- **Hu et al. (2022)** -- LoRA: efficient fine-tuning

#### Controversial / Open Questions

- Is the multi-stage pipeline optimal, or should we be doing joint optimization?
- How much post-training compute is optimal relative to pre-training?
- Will RL-based reasoning training (DeepSeek-R1 style) generalize beyond math/code?
- Is there a scaling law for post-training?

#### Connections to Practical System Design

- Infrastructure must support both inference (rollouts) and training (updates) efficiently
- Data pipeline is the most underappreciated component
- Checkpoint management across stages is a major engineering challenge
- Monitoring and early stopping require good evaluation infrastructure

---

## Topic 6: Process Reward Models and Reasoning

### Slide-by-Slide Outline

**Slide 1 -- Title Slide**
- "Process Reward Models and Reasoning: Teaching LLMs to Think Step by Step"

**Slide 2 -- The Reasoning Challenge**
- LLMs make impressive but unreliable reasoning leaps
- Errors in intermediate steps compound in multi-step reasoning
- The core question: can we supervise the process, not just the outcome?
- This connects to a fundamental question in learning theory

**Slide 3 -- Outcome vs Process Supervision**
- Outcome Reward Model (ORM): scores only the final answer
- Process Reward Model (PRM): scores each intermediate step
- Analogy: grading a math test by answer only vs checking each step of the work
- Uesato et al. (2022): first systematic comparison in LLM context

**Slide 4 -- Why Process Supervision Helps**
- Denser reward signal: feedback at every step, not just the end
- Better credit assignment: identify exactly where reasoning goes wrong
- Enables search: prune bad reasoning paths early
- More sample efficient: less wasted computation on doomed trajectories

**Slide 5 -- Let's Verify Step by Step**
- Lightman et al. (2024): seminal work from OpenAI
- PRM800K dataset: 800K step-level human labels on math solutions
- Key finding: process supervision substantially outperforms outcome supervision
- Best-of-N with PRM beats best-of-N with ORM on MATH benchmark
- Conclusion: how you verify matters as much as how you generate

**Slide 6 -- Training Process Reward Models**
- Human annotation: label each step as correct/incorrect/neutral
- Expensive: requires domain expertise and careful annotation guidelines
- Automated methods: Monte Carlo estimation of step correctness
  - Generate many completions from each step
  - Step is "correct" if completions from it have high success rate
- Math-Shepherd (Wang et al., 2024): automated PRM training

**Slide 7 -- Search Strategies with PRMs**
- Best-of-N: generate N complete solutions, rank by PRM score
- Step-level beam search: at each step, keep top-k candidates by PRM score
- Monte Carlo Tree Search (MCTS): explore the reasoning tree guided by PRM
- Iterative refinement: generate, score, revise low-scoring steps
- Tradeoff: more search = better answers, but more compute

**Slide 8 -- Best-of-N Sampling**
- Simple and effective: generate N solutions, pick the one with highest reward
- With ORM: score complete solutions
- With PRM: score step-by-step, aggregate (min, product, or average of step scores)
- Scaling behavior: log-linear improvement with N (diminishing returns)
- PRM-guided best-of-N consistently beats ORM-guided

**Slide 9 -- Tree Search for Reasoning**
- Reasoning as a search problem: each step is a node, solution is a path
- PRM provides the heuristic / value function for search
- MCTS: balance exploration (try new steps) and exploitation (follow promising paths)
- AlphaProof and AlphaGeometry: DeepMind's math competition systems
- Challenge: defining the step granularity for the tree

**Slide 10 -- Verification vs Generation**
- Key insight: verification is generally easier than generation
- A PRM can check a solution more reliably than a generator can produce one
- This asymmetry is what makes search productive
- Analogy to AlphaGo: weak generator + strong evaluator + search = strong play
- Implications for scaling: invest in verifier quality

**Slide 11 -- Process Supervision for Code**
- Code has a natural step structure: functions, blocks, tests
- Execution-based verification: run the code, check outputs
- CodeRM: reward models that score code solutions step by step
- Integration with unit tests: each test is a step-level signal
- Code is a best-case domain for process supervision (automated verification)

**Slide 12 -- Process Supervision for General Reasoning**
- Harder than math/code: no automated verification for most tasks
- Approaches: LLM-based step verification, consistency checking
- Decomposition: break complex tasks into verifiable subtasks
- Challenges: defining "steps" in open-ended reasoning
- Active research area with no clear solution yet

**Slide 13 -- GRPO and RL Connections**
- GRPO (Shao et al., 2024): uses outcome reward, but implicitly encourages good process
- DeepSeek-R1: RL training leads to emergent chain-of-thought and self-verification
- Process supervision can be combined with RL: PRM as advantage estimator
- The relationship between explicit process supervision and emergent reasoning via RL

**Slide 14 -- Scaling Behavior of Verification**
- Test-time compute scaling: spend more compute at inference for better results
- Snell et al. (2024): compute-optimal scaling of test-time compute
- When is it better to train a larger model vs use search with a smaller model?
- PRMs enable a new axis of scaling that is orthogonal to model size

**Slide 15 -- Challenges and Limitations**
- PRM training data is expensive (human step labels) or noisy (automated)
- Step granularity: too fine = expensive, too coarse = loses signal
- Process reward hacking: model learns to produce "PRM-friendly" steps that look correct but are not
- Generalization: PRMs trained on math may not transfer to other domains
- Inference cost: search multiplies the compute requirement

**Slide 16 -- Open Problems**
- Automated PRM training at scale: reducing reliance on human labels
- Generalist PRMs: process supervision across domains
- Integration with RL training (PRM as reward signal for GRPO/PPO)
- Theoretical understanding: when does process supervision provably help?
- Extending to multi-step agentic tasks (not just single-turn reasoning)

**Slide 17 -- My Perspective**
- Process supervision is one of the most promising directions in post-training
- The key bottleneck is PRM training data -- automated methods are essential
- The search/verification paradigm will become standard for reasoning-heavy tasks
- Test-time compute scaling via PRMs may be as important as model scaling
- Long-term: process supervision for open-ended tasks is the holy grail

**Slide 18 -- Summary and Discussion Prompt**
- Key question: "Will process supervision generalize beyond math and code?"

---

### Discussion Preparation for Topic 6

#### 10 Likely Follow-Up Questions

1. "How do you train a PRM without expensive human step-level labels?"
2. "What is the right granularity for defining 'steps' in a process reward model?"
3. "How does process supervision interact with chain-of-thought prompting?"
4. "What are the failure modes of PRMs -- how do they get hacked?"
5. "How do you decide between best-of-N and tree search in practice?"
6. "Can you compare the compute-performance tradeoff of larger model vs PRM + search?"
7. "How does DeepSeek-R1's RL approach relate to explicit process supervision?"
8. "Could process reward models be used for tasks beyond reasoning, like creative writing?"
9. "What is the relationship between process supervision and formal verification?"
10. "If you were starting a project to improve mathematical reasoning, would you invest in a PRM or in RL training?"

#### Key Papers to Reference

- **Lightman et al. (2024)** -- "Let's Verify Step by Step": PRM800K, process vs outcome supervision
- **Uesato et al. (2022)** -- "Solving Math Word Problems with Process- and Outcome-Based Feedback"
- **Wang et al. (2024)** -- Math-Shepherd: automated PRM training
- **Shao et al. (2024)** -- GRPO (DeepSeek-Math)
- **DeepSeek (2025)** -- DeepSeek-R1: RL for reasoning
- **Snell et al. (2024)** -- "Scaling LLM Test-Time Compute Optimally"
- **Cobbe et al. (2021)** -- GSM8K and training verifiers for math
- **Trinh et al. (2024)** -- AlphaGeometry
- **Silver et al. (2024)** -- AlphaProof (IMO-level mathematics)
- **Zelikman et al. (2022)** -- STaR: self-taught reasoner

#### Controversial / Open Questions

- Is explicit process supervision necessary, or will RL naturally learn good reasoning processes?
- Can process supervision scale to tasks where verification is hard?
- Is test-time compute scaling a better investment than training compute?
- Will PRMs suffer from the same reward hacking problems as ORMs?

#### Connections to Practical System Design

- PRM inference adds latency -- need efficient serving for search
- Step-level annotations require specialized labeling infrastructure
- Best-of-N is the simplest starting point and often sufficient
- PRM + search changes the cost structure: cheaper training, more expensive inference

---

## Cross-Topic Discussion Readiness

### Universal Follow-Up Questions (be ready for these regardless of topic)

1. "What would you work on if you joined our team?"
2. "What do you think is the most important open problem in post-training?"
3. "How do you think about the tradeoff between alignment and capability?"
4. "What surprised you most in the last year of LLM research?"
5. "Where do you think the field will be in 2 years?"
6. "How do you stay up to date with the pace of research?"
7. "Tell me about a paper you disagreed with and why."
8. "What is an underrated research direction in post-training?"
9. "How would you design a post-training pipeline from scratch for a new foundation model?"
10. "What is the relationship between pre-training and post-training -- where should the boundary be?"

### Topic Selection Strategy

- **If the audience is ML/RL-heavy**: Topics 1, 5, or 6 -- more technical depth on RL methods
- **If the audience is applied/product-focused**: Topics 3 or 4 -- more practical and systems-oriented
- **If you want to show breadth**: Topic 5 (Scaling Post-Training) covers the full stack
- **If you want to show depth on a specific method**: Topic 2 (DPO family) or 6 (PRMs)
- **If you want to be provocative and discussion-heavy**: Topic 4 (Evaluation) -- everyone has opinions
- **Safest general choice**: Topic 1 (RLHF) -- foundational, well-understood, plenty of depth
