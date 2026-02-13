# Key Papers in Post-Training of Foundation Models

A reference of ~30 essential papers organized by topic. For each: title, authors, year, key contribution, and brief summary.

---

## RLHF Foundations

### 1. Deep Reinforcement Learning from Human Preferences
**Christiano et al., 2017 | OpenAI / DeepMind**
- **Key contribution**: Introduced the framework for learning reward functions from human pairwise comparisons and using them to train RL agents.
- Demonstrated that humans can train RL agents in Atari and MuJoCo by expressing preferences between trajectory segments rather than designing reward functions. Established the preference-based RL loop: collect comparisons, train reward model, optimize policy with RL. Foundation for all later RLHF work.

### 2. Fine-Tuning Language Models from Human Preferences
**Ziegler et al., 2019 | OpenAI**
- **Key contribution**: First application of preference-based RL to language model fine-tuning (stylistic continuation and summarization).
- Extended Christiano et al.'s framework to the NLP domain. Demonstrated that a KL-constrained reward optimization objective can improve text quality as judged by humans. Introduced many practical considerations for RLHF in language models including the KL penalty.

### 3. Learning to Summarize from Human Feedback
**Stiennon et al., 2020 | OpenAI**
- **Key contribution**: Scaled RLHF to summarization, showing it significantly outperforms supervised fine-tuning.
- Trained a 6.7B parameter model with RLHF that produces summaries preferred by humans over the supervised baseline and over human-written reference summaries. Provided detailed analysis of reward model quality, KL penalty effects, and scaling behavior. Direct precursor to InstructGPT.

### 4. Training Language Models to Follow Instructions with Human Feedback (InstructGPT)
**Ouyang et al., 2022 | OpenAI**
- **Key contribution**: Applied RLHF to general instruction following, producing InstructGPT -- the predecessor to ChatGPT.
- Showed that a 1.3B RLHF-trained model is preferred over a 175B SFT model. Established the three-stage pipeline (SFT, reward modeling, PPO) that became standard. Detailed the data collection process, annotation guidelines, and training methodology. The most influential paper in LLM alignment.

### 5. Training a Helpful and Harmless Assistant with Reinforcement Learning from Human Feedback
**Bai et al., 2022 | Anthropic**
- **Key contribution**: Introduced the multi-objective (helpful AND harmless) framing of RLHF and released the HH-RLHF dataset.
- Demonstrated that RLHF can simultaneously improve helpfulness and reduce harmfulness. Explored tension between these objectives and the role of model size. Released a widely-used open dataset for alignment research. Also introduced early ideas around Constitutional AI.

### 6. Llama 2: Open Foundation and Fine-Tuned Chat Models
**Touvron et al., 2023 | Meta**
- **Key contribution**: Most detailed public documentation of an RLHF pipeline at scale, with extensive ablations.
- Described the full post-training pipeline including SFT data curation, reward model training, iterative RLHF with rejection sampling, and safety fine-tuning. Provided detailed analysis of reward model accuracy, PPO vs rejection sampling, and ghost attention for multi-turn consistency. Essential reading for practical RLHF.

---

## DPO Family

### 7. Direct Preference Optimization: Your Language Model Is Secretly a Reward Model (DPO)
**Rafailov et al., 2023 | Stanford**
- **Key contribution**: Derived a closed-form solution that bypasses reward modeling and RL, enabling direct policy optimization from preferences.
- Showed that the optimal policy under KL-constrained reward maximization can be expressed analytically. Reparameterized the Bradley-Terry preference model in terms of the policy to obtain a simple classification-like loss. Enabled alignment without RL infrastructure, democratizing the field.

### 8. A General Theoretical Paradigm to Understand Learning from Human Feedback (IPO)
**Azar et al., 2023 | DeepMind**
- **Key contribution**: Identified a theoretical limitation of DPO (overfitting to deterministic preferences) and proposed a more robust alternative.
- Showed that DPO's derivation assumes preferences are deterministic (one response always beats another), which causes overfitting. Proposed IPO (Identity Preference Optimization) that regularizes directly in policy space. Provided a general framework for understanding preference optimization methods.

### 9. KTO: Model Alignment as Prospect Theoretic Optimization
**Ethayarajh et al., 2024 | Stanford**
- **Key contribution**: Enabled alignment from non-paired binary (thumbs-up/down) feedback, inspired by Kahneman and Tversky's prospect theory.
- Eliminates the requirement for pairwise preference data, which is harder to collect than simple quality labels. Uses an asymmetric loss function where bad outputs are penalized more than good outputs are rewarded, reflecting loss aversion. Practical advantage: binary feedback is cheaper and more natural to collect.

### 10. ORPO: Monolithic Preference Optimization without Reference Model
**Hong et al., 2024 | KAIST**
- **Key contribution**: Combined SFT and preference optimization into a single training stage without a reference model.
- Added an odds-ratio-based preference penalty to the standard SFT loss. Eliminates the need for a separate SFT stage and a frozen reference model. Reduces pipeline complexity and total training time while maintaining competitive performance.

### 11. SimPO: Simple Preference Optimization with a Reference-Free Reward
**Meng et al., 2024 | UVA**
- **Key contribution**: Proposed a reference-free DPO variant using length-normalized log-probability as the implicit reward.
- Replaced the log-ratio reward (which requires a reference model) with average log-probability, which is more computationally efficient and correlates better with generation quality. Added a target reward margin to the Bradley-Terry objective. Achieved state-of-the-art results on AlpacaEval and Arena-Hard.

### 12. Is DPO Superior to PPO for LLM Alignment? A Comprehensive Study
**Xu et al., 2024 | CMU / Tsinghua**
- **Key contribution**: Systematic head-to-head comparison of DPO and PPO showing PPO is superior with proper implementation.
- Demonstrated that PPO outperforms DPO when both are properly tuned, primarily due to on-policy learning. Identified key factors: PPO benefits from generating its own data, while DPO is limited by the quality of its offline dataset. Important for understanding when to use which method.

---

## Synthetic Data

### 13. Self-Instruct: Aligning Language Models with Self-Generated Instructions
**Wang et al., 2023 | UW**
- **Key contribution**: Demonstrated that LLMs can generate their own instruction-following training data from a small seed set.
- Bootstrapped 52K instructions from 175 seed tasks using GPT-3. The resulting data (used for Stanford Alpaca) showed that synthetic SFT data is surprisingly effective. Launched the era of synthetic data for post-training.

### 14. Constitutional AI: Harmlessness from AI Feedback (CAI / RLAIF)
**Bai et al., 2022 | Anthropic**
- **Key contribution**: Replaced human preference labels with AI-generated feedback guided by a written "constitution" of principles.
- The model critiques and revises its own outputs according to constitutional principles, then an AI judge provides preference labels for RLHF. Dramatically reduces the need for human annotators. Showed that AI feedback (RLAIF) can match or approach human feedback quality for safety training.

### 15. RLAIF: Scaling Reinforcement Learning from Human Feedback with AI Feedback
**Lee et al., 2023 | Google**
- **Key contribution**: Systematic study showing AI-generated preference labels can match human labels for RLHF.
- Compared RLHF (human labels) to RLAIF (AI labels) on summarization and found comparable performance. Chain-of-thought prompting improved AI label quality. Important for scaling alignment -- AI labels are orders of magnitude cheaper.

### 16. WizardLM: Empowering Large Language Models to Follow Complex Instructions (Evol-Instruct)
**Xu et al., 2023 | Microsoft / Peking University**
- **Key contribution**: Introduced Evol-Instruct, a method to iteratively evolve instructions into more complex variants using LLMs.
- Used in-depth evolution (add constraints, deepen), in-breadth evolution (create related tasks), and elimination of low-quality results. Showed that evolved instructions produce better training data than raw self-instruct. Key insight: data complexity and diversity matter more than raw quantity.

### 17. Model Collapse: The Curse of Recursion
**Shumailov et al., 2024 | Oxford / Cambridge / Toronto**
- **Key contribution**: Showed that iterative training on model-generated data leads to progressive loss of distributional diversity ("model collapse").
- Demonstrated both theoretically and empirically that repeated self-training causes the model to lose the tails of the distribution. Each generation of models narrows the output distribution. Important warning for synthetic data practitioners: human data anchoring is essential.

---

## Evaluation

### 18. Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena
**Zheng et al., 2023 | UC Berkeley**
- **Key contribution**: Introduced MT-Bench (multi-turn benchmark), Chatbot Arena (crowdsourced evaluation), and the LLM-as-judge paradigm.
- MT-Bench uses GPT-4 as a judge on 80 multi-turn questions across 8 categories. Chatbot Arena uses pairwise human battles with Elo ratings. Showed LLM judges achieve 80%+ agreement with humans. Became the de facto evaluation standard for chat models.

### 19. AlpacaEval: An Automatic Evaluator of Instruction-Following Models
**Li et al., 2023 | Stanford**
- **Key contribution**: Created a fast, reproducible automated evaluation benchmark using LLM-as-judge, with length-controlled variants.
- 805 instructions evaluated by GPT-4 comparison against a baseline. Length-controlled version (AlpacaEval-LC) mitigates verbosity bias. High correlation with Chatbot Arena rankings at a fraction of the cost. Widely used for rapid model comparison.

### 20. Measuring Massive Multitask Language Understanding (MMLU)
**Hendrycks et al., 2021 | UC Berkeley**
- **Key contribution**: Introduced a comprehensive knowledge benchmark covering 57 subjects from STEM to humanities.
- Multiple-choice format with 14K questions spanning elementary to professional difficulty. Became the standard knowledge evaluation benchmark. Now approaching saturation (top models at 90%+), motivating harder successors like MMLU-Pro.

### 21. Red Teaming Language Models with Language Models
**Perez et al., 2022 | Anthropic / NYU**
- **Key contribution**: Demonstrated that LLMs can be used to automatically generate adversarial test cases for safety evaluation.
- Used an LM to generate questions likely to elicit harmful or undesired behaviors from a target model. Found diverse failure modes including offensive content, data leakage, and distributional biases. Established automated red teaming as a scalable complement to human red teaming.

---

## Scaling Post-Training

### 22. LIMA: Less Is More for Alignment
**Zhou et al., 2023 | Meta**
- **Key contribution**: Showed that just 1,000 carefully curated SFT examples can produce a strong aligned model, challenging the need for massive SFT datasets.
- Trained a 65B LLaMA model on 1,000 high-quality examples and achieved strong performance on human evaluation. Key insight: data quality dramatically outweighs quantity for SFT. The "superficial alignment hypothesis": alignment mostly teaches format, not knowledge.

### 23. The Llama 3 Herd of Models
**Dubey et al., 2024 | Meta**
- **Key contribution**: Most comprehensive documentation of a modern post-training pipeline including SFT, DPO, and extensive tool use training.
- Detailed the full pipeline: SFT with quality-filtered data, iterative DPO, rejection sampling, tool use integration (code interpreter, search), safety training. Represents the state of the art in post-training pipeline design. Essential reference for practitioners.

### 24. LoRA: Low-Rank Adaptation of Large Language Models
**Hu et al., 2022 | Microsoft**
- **Key contribution**: Introduced parameter-efficient fine-tuning by adding trainable low-rank decomposition matrices to frozen model weights.
- Reduces trainable parameters by 10,000x while matching full fine-tuning quality. Became the default method for efficient post-training and adaptation. Enables fine-tuning on consumer hardware. Widely used in both research and production.

---

## Reasoning and Process Supervision

### 25. Let's Verify Step by Step
**Lightman et al., 2024 | OpenAI**
- **Key contribution**: Showed that process supervision (rewarding each step) substantially outperforms outcome supervision (rewarding only the answer) for mathematical reasoning.
- Released PRM800K: 800K human step-level labels on math solutions. Process reward model (PRM) combined with best-of-N sampling solved significantly more MATH problems than outcome reward model (ORM). Established process supervision as a key paradigm for reasoning improvement.

### 26. Solving Math Word Problems with Process- and Outcome-Based Feedback
**Uesato et al., 2022 | DeepMind**
- **Key contribution**: First systematic comparison of process vs outcome supervision for language model reasoning.
- Compared training with step-level feedback (process) vs answer-level feedback (outcome) on math problems. Found process-based feedback leads to more reliable reasoning. Preceded and motivated the Lightman et al. work. Important for establishing the theoretical motivation.

### 27. Training Verifiers to Solve Math Word Problems
**Cobbe et al., 2021 | OpenAI**
- **Key contribution**: Introduced GSM8K (grade school math benchmark) and the idea of training a verifier to rank multiple solution attempts.
- GSM8K became the standard math reasoning benchmark. Showed that sampling many solutions and selecting the best via a trained verifier dramatically improves accuracy. Precursor to the process reward model approach.

### 28. DeepSeek-Math: Pushing the Limits of Mathematical Reasoning (GRPO)
**Shao et al., 2024 | DeepSeek**
- **Key contribution**: Introduced Group Relative Policy Optimization (GRPO), a simpler alternative to PPO that eliminates the value function.
- GRPO samples a group of outputs, computes relative advantages within the group, and uses them for policy optimization. Dramatically simpler infrastructure than PPO (no value network). Used to train DeepSeek-Math to near-frontier math performance. Became the RL method used in DeepSeek-R1.

### 29. DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning
**DeepSeek, 2025 | DeepSeek**
- **Key contribution**: Demonstrated that RL training (GRPO) with outcome reward can produce emergent chain-of-thought reasoning, self-correction, and reflection.
- Trained reasoning capabilities from scratch using GRPO with math/code correctness as the reward. The model spontaneously developed long chain-of-thought, self-verification, and exploration behaviors. Challenged the assumption that explicit process supervision is needed. Major milestone for RL-based post-training.

### 30. Scaling LLM Test-Time Compute Optimally Can be More Effective than Scaling Model Parameters
**Snell et al., 2024 | UC Berkeley**
- **Key contribution**: Provided a framework for optimally allocating compute between model scaling and test-time search.
- Showed that for a fixed compute budget, it is sometimes better to use a smaller model with more test-time search than a larger model with less search. Process reward models enable this tradeoff by guiding search effectively. Important for practical deployment decisions and compute allocation.

---

## Additional Important Papers (Brief Mentions)

### Weak-to-Strong Generalization
**Burns et al., 2023 | OpenAI** -- Can weak models supervise strong models? Explores the scalable oversight problem with empirical analogies.

### STaR: Self-Taught Reasoner
**Zelikman et al., 2022 | Stanford** -- Generate rationales, filter by answer correctness, retrain. Simple self-improvement loop for reasoning.

### ReST: Reinforced Self-Training
**Gulcehre et al., 2023 | Google DeepMind** -- Grow and Improve paradigm: sample solutions, filter by quality, fine-tune. Iterative self-improvement framework.

### Proximal Policy Optimization Algorithms (PPO)
**Schulman et al., 2017 | OpenAI** -- The RL algorithm underlying most RLHF implementations. Clipped surrogate objective for stable policy optimization.

### Nash Learning from Human Feedback
**Munos et al., 2024 | Google DeepMind** -- Game-theoretic framing of RLHF: find the Nash equilibrium of a preference game rather than maximizing a reward.
