# Chapter companions

One folder per chapter of *Agentic Finance*. Each holds short, runnable examples, every one tied
to a section or formal statement of that chapter. Most of them use the typed contracts and the
distributional shield in `agentic_spine/`; the others, such as a break-even worksheet or a belief
filter, stand alone. Find the section you are reading in the tables below and open the file next to it.

Everything is offline and deterministic: synthetic data, fixed seeds, mock LLMs, no API keys.

```bash
.venv/bin/python -m chapters.ch01_agentic_finance_framework.ex03_nvda_distributional_shield   # run one example
.venv/bin/python -m pytest chapters/ch01_agentic_finance_framework -q                        # test one chapter
make test-chapters                                                                             # test all of them
```

Each chapter folder has its own README with what every example shows, its expected output, and
notes where the code and the printed text differ. It also has a notebook named after the folder that
guides through the chapter: a map of its parts, every example with the code that decides and its
result, and what the examples establish together. The notebooks' outputs are committed, so they read
on GitHub as they are; to run them, `jupyter lab chapters/`.

| Chapter | Folder | Examples | Notebook |
|---|---|---|---|
| Chapter 1: The Agentic Finance Framework | [`ch01_agentic_finance_framework/`](ch01_agentic_finance_framework/) | 9 | [`ch01_agentic_finance_framework.ipynb`](ch01_agentic_finance_framework/ch01_agentic_finance_framework.ipynb) |
| Chapter 2: Foundations of Agentic Finance | [`ch02_foundations/`](ch02_foundations/) | 11 | [`ch02_foundations.ipynb`](ch02_foundations/ch02_foundations.ipynb) |
| Chapter 3: Mechanism Design and the Cost of Stochasticity | [`ch03_mechanism_design/`](ch03_mechanism_design/) | 8 | [`ch03_mechanism_design.ipynb`](ch03_mechanism_design/ch03_mechanism_design.ipynb) |
| Chapter 4: Substrate Allocation, Memory, and Coordination | [`ch04_substrate_memory/`](ch04_substrate_memory/) | 11 | [`ch04_substrate_memory.ipynb`](ch04_substrate_memory/ch04_substrate_memory.ipynb) |
| Chapter 5: From Prediction to Stochastic Control for Financial Agents | [`ch05_stochastic_control/`](ch05_stochastic_control/) | 8 | [`ch05_stochastic_control.ipynb`](ch05_stochastic_control/ch05_stochastic_control.ipynb) |
| Chapter 6: Reinforcement Learning for LLM Agents | [`ch06_rl_for_llm_agents/`](ch06_rl_for_llm_agents/) | 7 | [`ch06_rl_for_llm_agents.ipynb`](ch06_rl_for_llm_agents/ch06_rl_for_llm_agents.ipynb) |
| Chapter 7: Multi-Agent Architectures | [`ch07_multi_agent/`](ch07_multi_agent/) | 8 | [`ch07_multi_agent.ipynb`](ch07_multi_agent/ch07_multi_agent.ipynb) |
| Chapter 8: Tool Use and Coding Agents | [`ch08_tool_use/`](ch08_tool_use/) | 8 | [`ch08_tool_use.ipynb`](ch08_tool_use/ch08_tool_use.ipynb) |
| Chapter 9: Context Engineering for AI Agents | [`ch09_context_engineering/`](ch09_context_engineering/) | 8 | [`ch09_context_engineering.ipynb`](ch09_context_engineering/ch09_context_engineering.ipynb) |
| Chapter 10: Interpretability, Safety, and Alignment | [`ch10_interpretability_safety/`](ch10_interpretability_safety/) | 8 | [`ch10_interpretability_safety.ipynb`](ch10_interpretability_safety/ch10_interpretability_safety.ipynb) |
| Chapter 11: Benchmarks, Worked Execution Agent, and Deployment Validation | [`ch11_benchmarks_deployment/`](ch11_benchmarks_deployment/) | 11 | [`ch11_benchmarks_deployment.ipynb`](ch11_benchmarks_deployment/ch11_benchmarks_deployment.ipynb) |
| Chapter 12: Finance Applications and Reference Architectures | [`ch12_finance_applications/`](ch12_finance_applications/) | 9 | [`ch12_finance_applications.ipynb`](ch12_finance_applications/ch12_finance_applications.ipynb) |
| Chapter 13: The 2026 U.S. Model-Risk Revision and Agentic Finance | [`ch13_model_risk_sr26/`](ch13_model_risk_sr26/) | 8 | [`ch13_model_risk_sr26.ipynb`](ch13_model_risk_sr26/ch13_model_risk_sr26.ipynb) |
| Chapter 14: Limitations and Counterarguments | [`ch14_limitations/`](ch14_limitations/) | 6 | [`ch14_limitations.ipynb`](ch14_limitations/ch14_limitations.ipynb) |
| Chapter 15: From Architecture to Production: A Practitioner's Playbook | [`ch15_practitioner_playbook/`](ch15_practitioner_playbook/) | 11 | [`ch15_practitioner_playbook.ipynb`](ch15_practitioner_playbook/ch15_practitioner_playbook.ipynb) |
| Appendix A: Technical Appendices and Reference Material | [`appA_technical_appendices/`](appA_technical_appendices/) | 9 | [`appA_technical_appendices.ipynb`](appA_technical_appendices/appA_technical_appendices.ipynb) |

## Chapter 1: The Agentic Finance Framework

| Section or statement | Example |
|---|---|
| Why finance technically needs agents: Design Principle (Technical necessity test for financial agents) | [`ex01_technical_necessity_test.py`](ch01_agentic_finance_framework/ex01_technical_necessity_test.py) |
| Admissibility as a set-valued control problem: Design Principle (Separation of proposal and authority) | [`ex02_admissible_set_shield.py`](ch01_agentic_finance_framework/ex02_admissible_set_shield.py) |
| Distributional shielding: Example (Post-action rejection under a distributional shield) | [`scenario.py`](ch01_agentic_finance_framework/scenario.py) |
| Distributional shielding: Example (Post-action rejection under a distributional shield) | [`ex03_nvda_distributional_shield.py`](ch01_agentic_finance_framework/ex03_nvda_distributional_shield.py) |
| Belief formation as evidence engineering | [`ex04_belief_evidence_graph.py`](ch01_agentic_finance_framework/ex04_belief_evidence_graph.py) |
| Formal model (the architecture $\mathfrak{A}$) and Runtime sequence | [`ex05_runtime_sequence.py`](ch01_agentic_finance_framework/ex05_runtime_sequence.py) |
| The minimal production contract | [`contract.py`](ch01_agentic_finance_framework/contract.py) |
| The minimal production contract: the five validities | [`ex06_production_contract.py`](ch01_agentic_finance_framework/ex06_production_contract.py) |
| Audit invariants | [`ex07_audit_invariants.py`](ch01_agentic_finance_framework/ex07_audit_invariants.py) |
| Multi-agent committees and bounded negotiation | [`ex08_committee_negotiation.py`](ch01_agentic_finance_framework/ex08_committee_negotiation.py) |
| What must never be delegated to the language model; The deterministic core is not magic: Protocol Rule (Validation obligations of the deterministic core) | [`ex09_control_files.py`](ch01_agentic_finance_framework/ex09_control_files.py) |

## Chapter 2: Foundations of Agentic Finance

| Section or statement | Example |
|---|---|
| What Is an Agent?: Definition (Canonical agent); Definition (Behavioral kernel representation); Proposition (Interface equivalence) | [`ex01_canonical_agent.py`](ch02_foundations/ex01_canonical_agent.py) |
| Information Structures in Finance: Definition (Finance information structure); Proposition (Value of information, Blackwell order) | [`ex02_information_structure.py`](ch02_foundations/ex02_information_structure.py) |
| Natural Language as Exploration, Typed Messages as Commitment: Definition (Two-channel agent protocol); Protocol Valve (The semantic sandbox); Proposition (Flexibility without cheap-talk authority); Theorem (Gibbard-Satterthwaite), its implication for self-report | [`ex03_two_channel_protocol.py`](ch02_foundations/ex03_two_channel_protocol.py) |
| The Ontology of Financial Actions: Definition (Financial action taxonomy); Design Rule (Allocation determinism); Assumption (Certifiable deterministic task); Proposition (Deterministic-substrate dominance); the action-space budget table | [`ex04_action_ontology.py`](ch02_foundations/ex04_action_ontology.py) |
| Common Noise and Common Priors: Proposition (Common signal as a correlating device); Remark (Why common priors matter operationally) | [`ex05_common_signal.py`](ch02_foundations/ex05_common_signal.py) |
| Constraints, Shields, and Robustness: Definition (CMDP); Theorem (Lagrangian duality); Remark (Soft vs. hard) | [`ex06_soft_hard_constraints.py`](ch02_foundations/ex06_soft_hard_constraints.py) |
| Constraints, Shields, and Robustness: Proposition (Reliability decay under compounding); Corollary (Autonomy horizon bound under independent step errors); Table (autonomy horizon); Remark (Dependence-robust autonomy bound); Validation Requirement (Finite-sample certification of step reliability); Corollary (No-failure sample size) | [`ex07_autonomy_horizon.py`](ch02_foundations/ex07_autonomy_horizon.py) |
| Constraints, Shields, and Robustness: Proposition (Tail-classed capital autonomy certificate); Corollary (No exponential capital certificate without tail control) | [`ex08_capital_certificate.py`](ch02_foundations/ex08_capital_certificate.py) |
| Runtime Shields, Not Retrospective Apologies: Definition (Shield); Theorem (Relative soundness of deterministic shields); Corollary (Cumulative-budget invariance); Definition (Shield coverage) | [`ex09_runtime_shield.py`](ch02_foundations/ex09_runtime_shield.py) |
| Conformal Calibration and the Deterministic Boundary: Proposition (Adaptive conformal calibration is statistical, not juridical); the commitment rule over $\mathcal{A}(H_t)$ and the conformal set; Final note (Deployment rule) | [`ex10_adaptive_conformal.py`](ch02_foundations/ex10_adaptive_conformal.py) |
| Shield Verification: The Missing Guarantee: Proposition (Shield calibration for one constraint); Proposition (Aggregate reject-if-any shield: dependence-safe bounds); the independence and model-update remarks | [`ex11_shield_calibration.py`](ch02_foundations/ex11_shield_calibration.py) |

## Chapter 3: Mechanism Design and the Cost of Stochasticity

| Section or statement | Example |
|---|---|
| Core Implementation Concepts: Definition (Mechanism), Definition (Direct mechanism), Definition (Individual rationality), Theorem (VCG truthfulness, informal) | [`ex01_vcg_balance_sheet.py`](ch03_mechanism_design/ex01_vcg_balance_sheet.py) |
| Core Implementation Concepts: Definition (Mechanism invariance), Design Principle (Mechanism invariance is an action-bound robustness requirement) | [`ex02_mechanism_invariance.py`](ch03_mechanism_design/ex02_mechanism_invariance.py) |
| Mechanism Design Beyond Auctions ("an escalation policy that rewards early admission of uncertainty"), Thesis T12 | [`ex03_escalation_incentives.py`](ch03_mechanism_design/ex03_escalation_incentives.py) |
| Reproducibility Cost: Definition ($(\epsilon,\delta)$-reproducibility), and the remark that zero-temperature decoding does not restore it | [`ex04_reproducibility.py`](ch03_mechanism_design/ex04_reproducibility.py) |
| Audit Cost: Proposition (Audit incompleteness); Reproducibility Cost: Proposition (Evidentiary cost of non-reproducibility) | [`ex05_audit_record.py`](ch03_mechanism_design/ex05_audit_record.py) |
| Hedging Cost: Proposition (Marginal hedging cost of an output-variance unit), equation (hedging_cost) and its context-growth form | [`ex06_hedging_cost.py`](ch03_mechanism_design/ex06_hedging_cost.py) |
| The Break-Even Inequality: Proposition (Stochastic vs. deterministic break-even), Remark (Stylized liability-accounting model), Refined Break-Even with Deterministic Liability; A Worked Calibration of the Break-Even Inequality | [`ex07_breakeven_worksheet.py`](ch03_mechanism_design/ex07_breakeven_worksheet.py) |
| Life-Cycle Break-Even: The Maintenance Cost of Determinism; Definition (Specification volatility); Maintenance Principle (When hard-coded shields become too expensive) | [`ex08_lifecycle_breakeven.py`](ch03_mechanism_design/ex08_lifecycle_breakeven.py) |

## Chapter 4: Substrate Allocation, Memory, and Coordination

| Section or statement | Example |
|---|---|
| The Verification Gap: Proposition (Verification gap), its Corollary, Remark (Scope) | [`ex01_verification_gap.py`](ch04_substrate_memory/ex01_verification_gap.py) |
| The test is decidable: Definition (Acceptance predicate) and its three regimes | [`ex02_acceptance_predicate.py`](ch04_substrate_memory/ex02_acceptance_predicate.py) |
| The Gray-Zone Test: Diagnostic (Substrate assignment in the gray zone), its worked table; Definition (Autonomy levels) | [`ex03_gray_zone_assignment.py`](ch04_substrate_memory/ex03_gray_zone_assignment.py) |
| Memory, Identity, and Tool Use: Memory is a Systems Problem | [`ex04_memory_classes.py`](ch04_substrate_memory/ex04_memory_classes.py) |
| Tool Call as Transaction: Definitions (Tool-call transaction properties, Compensation action), Proposition (Idempotency requirement), LLM-managed retries; Identity and Authorization | [`ex05_tool_call_transaction.py`](ch04_substrate_memory/ex05_tool_call_transaction.py) |
| Communication Protocols: Protocol Design Principles, Protocol Observability | [`ex06_typed_protocol.py`](ch04_substrate_memory/ex06_typed_protocol.py) |
| Schema Evolution: Definition (Schema-change request), Maintenance Principle (Adaptive formalism) | [`ex07_schema_evolution.py`](ch04_substrate_memory/ex07_schema_evolution.py) |
| Shared Priors as Correlation: Proposition (LLM recommendation kernels and conditional correlated equilibrium), Theorem (Existence…), Definition (Obedience gap), Example: two execution agents | [`ex08_obedience_gap.py`](ch04_substrate_memory/ex08_obedience_gap.py) |
| Empirical Test for the Shared-Prior Hypothesis: Empirical Protocol, Protocol Rule (Correlation deployment gate); Collusion Risk Assessment Matrix | [`ex09_correlation_gate.py`](ch04_substrate_memory/ex09_correlation_gate.py) |
| Classical Pathologies: Information cascades; Example: excluding information cascades | [`ex10_information_cascade.py`](ch04_substrate_memory/ex10_information_cascade.py) |
| The Three-Game Decomposition: Proposition (Cheap talk…); When a Protocol Forbids a Class of Equilibria: Proposition (Removal-based protocol exclusion), market-maker example | [`ex11_protocol_exclusion.py`](ch04_substrate_memory/ex11_protocol_exclusion.py) |

## Chapter 5: From Prediction to Stochastic Control for Financial Agents

| Section or statement | Example |
|---|---|
| Predictors, Controllers, and Financial Agents: Definition (Predictor), Definition (Controller) | [`ex01_predictor_vs_controller.py`](ch05_stochastic_control/ex01_predictor_vs_controller.py) |
| Why Prediction Alone Fails: the five obstruction Propositions and their Examples | [`ex02_five_obstructions.py`](ch05_stochastic_control/ex02_five_obstructions.py) |
| Self-Financing Dynamics With Frictions: the cash and wealth recursions, four cost forms | [`ex03_self_financing_frictions.py`](ch05_stochastic_control/ex03_self_financing_frictions.py) |
| Belief State and Filtering: Proposition (Belief-state Markov property), Kalman and particle filters | [`ex04_belief_filtering.py`](ch05_stochastic_control/ex04_belief_filtering.py) |
| A Linear-Quadratic Instance: Explicit Constants: Proposition (Lipschitz constants in LQG), Theorems (Separation bound) and (Value loss under approximate beliefs), Proposition (Value loss with endogenous closed-loop dynamics) | [`ex05_lqg_value_loss.py`](ch05_stochastic_control/ex05_lqg_value_loss.py) |
| Reflexivity Correction: Proposition (Finite-horizon reflexive amplification bound), Risk interpretation | [`ex06_reflexivity_gate.py`](ch05_stochastic_control/ex06_reflexivity_gate.py) |
| Main Theoretical Results: Theorem (Entropy-regularized verification), one-step discrete version (extension) | [`ex07_entropy_gibbs_policy.py`](ch05_stochastic_control/ex07_entropy_gibbs_policy.py) |
| Receding-Horizon Control and the Deployment Idiom: Definition (Receding-horizon policy), Remark (Shields, MPC, and the deterministic core), Definition (Agentic financial system) | [`ex08_receding_horizon_shield.py`](ch05_stochastic_control/ex08_receding_horizon_shield.py) |

## Chapter 6: Reinforcement Learning for LLM Agents

| Section or statement | Example |
|---|---|
| Preference Modeling: The Bradley-Terry Model; RLHF reward-model phase; RLAIF limitations | [`ex01_bradley_terry_reward_model.py`](ch06_rl_for_llm_agents/ex01_bradley_terry_reward_model.py) |
| Basic RL Framework (the KL-regularized objective); Direct Preference Optimization (DPO), closed-form optimum and DPO loss | [`ex02_kl_regularized_policy_and_dpo.py`](ch06_rl_for_llm_agents/ex02_kl_regularized_policy_and_dpo.py) |
| Reinforcement Learning With Verifiable Rewards (RLVR); Group Relative Policy Optimization (GRPO), group advantage; Proximal Policy Optimization (PPO), clipped objective | [`ex03_rlvr_grpo_shield_verifier.py`](ch06_rl_for_llm_agents/ex03_rlvr_grpo_shield_verifier.py) |
| Reward Design for Financial Objectives: execution reward, Remark (Connection to Almgren-Chriss), Design Principle (Benchmark-Recovery Gate) | [`ex04_benchmark_recovery_gate.py`](ch06_rl_for_llm_agents/ex04_benchmark_recovery_gate.py) |
| Example (GRPO for execution); Design Principle (Law of Reward Hacking); Example (Simulator exploitation); Shield-Bounded GRPO: Removing Inadmissible Reward Hacking | [`ex05_shield_bounded_grpo.py`](ch06_rl_for_llm_agents/ex05_shield_bounded_grpo.py) |
| Risk-Adjusted Reward and Tail Risk; Constrained RL for Regulatory Compliance (hard projection, Lagrangian relaxation); Design Principle (Primal-Dual Training for CMDP-RL); "Why two layers of enforcement" | [`ex06_primal_dual_cmdp.py`](ch06_rl_for_llm_agents/ex06_primal_dual_cmdp.py) |
| Off-Policy Evaluation for Financial Strategies: the importance-weighted estimator, Proposition (Support condition for financial OPE); the doubly robust estimator (Chapter 11) | [`ex07_off_policy_evaluation.py`](ch06_rl_for_llm_agents/ex07_off_policy_evaluation.py) |

## Chapter 7: Multi-Agent Architectures

| Section or statement | Example |
|---|---|
| Coordination Patterns; Table (Control topologies); Principle (Minimum-autonomy selection); Shared Memory and the Blackboard Pattern | [`ex01_control_topologies.py`](ch07_multi_agent/ex01_control_topologies.py) |
| Event-Driven Architectures and Message Streaming; Design for Observability; Plan for State Management and Persistence | [`ex02_event_sourced_handoffs.py`](ch07_multi_agent/ex02_event_sourced_handoffs.py) |
| Operational Challenges: Security, Authorization, and Access Control; Figure (Zero-Trust Security Architecture) | [`ex03_zero_trust_authorization.py`](ch07_multi_agent/ex03_zero_trust_authorization.py) |
| The Trading Desk as a Multi-Agent System: Definition (Multi-agent trading desk), Principle (Separation of concerns) | [`ex04_trading_desk_separation.py`](ch07_multi_agent/ex04_trading_desk_separation.py) |
| Coordination Mechanisms for Financial Agents: Hierarchical Coordination | [`ex05_hierarchical_coordination.py`](ch07_multi_agent/ex05_hierarchical_coordination.py) |
| Specialized Role Decomposition: The TradingAgents Pattern; LLM--MAS--DRL (substrate split); Concrete Examples | [`ex06_tradingagents_debate.py`](ch07_multi_agent/ex06_tradingagents_debate.py) |
| Mean-Field Game Formulation for Market Agents: Definition (Financial mean-field game), Proposition (Crowding externality) | [`ex07_mean_field_crowding.py`](ch07_multi_agent/ex07_mean_field_crowding.py) |
| Flash Crashes and Systemic Risk From Agent Interaction: Example (Cascade liquidation), Principle (Systemic stress testing) | [`ex08_cascade_stress_test.py`](ch07_multi_agent/ex08_cascade_stress_test.py) |

## Chapter 8: Tool Use and Coding Agents

| Section or statement | Example |
|---|---|
| Foundations of Tool Use: The Tool Calling Protocol; Definition (Market data tool interface); Permission Systems and Access Control | [`ex01_typed_tool_call.py`](ch08_tool_use/ex01_typed_tool_call.py) |
| The Tool Discovery Pattern; The Model Context Protocol; Definition (MCP Capability Negotiation Rule); Proposition (MCP Tool Discovery Complexity); Context Window Management | [`ex02_discovery_and_mcp.py`](ch08_tool_use/ex02_discovery_and_mcp.py) |
| Coding Agents; Definition (Sandbox boundary); Lemma (Policy-enforced denial, conditional on the platform); Design Rule (Risk-tiered sandboxing) | [`ex03_coding_agent_sandbox.py`](ch08_tool_use/ex03_coding_agent_sandbox.py) |
| Indirect Prompt Injection as Boundary Corruption: Definition (Indirect prompt-injection adversary); Theorem (Typed boundary and external shield neutralize consequential prompt injection); Final note (The deterministic core is not a silver bullet) | [`ex04_prompt_injection_boundary.py`](ch08_tool_use/ex04_prompt_injection_boundary.py) |
| Retry Policies for Probabilistic Activities: Proposition (Expected Cost of Durable Retry); the execution engine's error handling; The Parallel Execution Pattern; Anti-Patterns: Ignoring idempotency | [`ex05_retries_idempotency.py`](ch08_tool_use/ex05_retries_idempotency.py) |
| Durable Execution: Definition (Workflow-Activity Decomposition), Design Principle (Deterministic Replay Invariant), Proposition (Audit Completeness); Anti-Patterns: Ignoring idempotency; Financial Tool Architecture: Design Principle (Tool call determinism); Cost and Efficiency: Proposition (Failure Cost Bound, with explicit cost assumptions) | [`ex06_durable_replay.py`](ch08_tool_use/ex06_durable_replay.py) |
| The Saga Pattern and Compensating Transactions: Definition (Saga); Definition (Pivot Transaction); Remark (Saga consistency bound, union-bound estimate) | [`ex07_saga_compensation.py`](ch08_tool_use/ex07_saga_compensation.py) |
| Long-Running Agents: Definition (Graduated Autonomy Model); Human-in-the-Loop for Long-Running Workflows; Definition (Checkpoint); Proposition (Checkpoint Storage Bound); Design Principle (State Isolation for Long-Running Agents); Anti-Patterns: Stale state acting on live markets | [`ex08_long_running_hitl.py`](ch08_tool_use/ex08_long_running_hitl.py) |

## Chapter 9: Context Engineering for AI Agents

| Section or statement | Example |
|---|---|
| The Context Packet: Not a Prompt; Definition (Context admissibility); Protocol Rule (Missing hard fields fail closed) | [`contracts.py`](ch09_context_engineering/contracts.py) |
| The Context Packet: Not a Prompt; Definition (Context admissibility); Protocol Rule (Missing hard fields fail closed) | [`ex01_context_packet.py`](ch09_context_engineering/ex01_context_packet.py) |
| Definition (Approximate context sufficiency); Order Book State Compression | [`ex02_context_sufficiency.py`](ch09_context_engineering/ex02_context_sufficiency.py) |
| The Four-Strategy Framework: Compress Strategy, with the Write, Isolate and namespace arithmetic | [`ex03_compression_pipeline.py`](ch09_context_engineering/ex03_compression_pipeline.py) |
| Token Allocation as Convex Optimization: Definition, Proposition (Water-Filling), Remark, Proposition (Dynamic allocation regret bound); Design Principle (The 80/20 rule of context); Context Budget Allocation for Trading Agents | [`ex04_token_budget.py`](ch09_context_engineering/ex04_token_budget.py) |
| Attention Distribution and Position Bias: Definition, Empirical Claim (Position Bias), Corollary (Optimal Critical Information Placement); Prompt Caching | [`ex05_render_placement_cache.py`](ch09_context_engineering/ex05_render_placement_cache.py) |
| Context Firewalls and Prompt-Injection Resistance: Protocol Rule (Instruction hierarchy); the channel table | [`ex06_context_firewall.py`](ch09_context_engineering/ex06_context_firewall.py) |
| Financial Document Retrieval: FinRAG pattern; table chunking; entitlements at the retrieval boundary | [`ex07_filing_retrieval.py`](ch09_context_engineering/ex07_filing_retrieval.py) |
| The Financial Context Control File; Diagnostic (Context quality score); Final note (Context-engineering rule) | [`ex08_context_control_file.py`](ch09_context_engineering/ex08_context_control_file.py) |

## Chapter 10: Interpretability, Safety, and Alignment

| Section or statement | Example |
|---|---|
| The Financial-Agent Safety Case: Definition (Financial-agent safety case), Protocol Rule (Explanation is not evidence) | [`ex01_safety_case.py`](ch10_interpretability_safety/ex01_safety_case.py) |
| The Financial-Agent Safety Case: Definition (Financial intervention path); Control Explanations and Intervention Paths: Protocol Rule (Interpretability must have an intervention path) | [`ex02_intervention_path.py`](ch10_interpretability_safety/ex02_intervention_path.py) |
| The Financial-Agent Safety Case: Definition (Alignment Tax Components), Remark (Sign of the Alignment Tax), Proposition (Trade-off frontier, under convex duality assumptions) | [`ex03_alignment_tax_frontier.py`](ch10_interpretability_safety/ex03_alignment_tax_frontier.py) |
| Interpretability: Understanding the Black Box: Definition (SAE Training Objective), Proposition (Feature recovery guarantee, via dictionary learning) | [`ex04_sae_feature_monitor.py`](ch10_interpretability_safety/ex04_sae_feature_monitor.py) |
| Interpretability: Understanding the Black Box: Definition (Robustness Certificate), Theorem (Randomized smoothing certificate), Corollary (Agent action robustness, with runner-up bound) | [`ex05_randomized_smoothing.py`](ch10_interpretability_safety/ex05_randomized_smoothing.py) |
| Safety Mechanisms: Preventing Harm Before It Happens: Risk Classification (R0-R4), AgentSpec runtime enforcement; Adversarial Robustness: Agents Rule of Two | [`ex06_runtime_enforcement.py`](ch10_interpretability_safety/ex06_runtime_enforcement.py) |
| Alignment: Building Systems That Share Our Values: Specification Gaming and Reward Hacking; The Alignment Problem | [`ex07_specification_gaming.py`](ch10_interpretability_safety/ex07_specification_gaming.py) |
| Interpretability for Financial AI Agents: Feature Attribution for Trading Decisions, Remark (Regulatory requirement), Counterfactual Explanations | [`ex08_attribution_counterfactual.py`](ch10_interpretability_safety/ex08_attribution_counterfactual.py) |

## Chapter 11: Benchmarks, Worked Execution Agent, and Deployment Validation

| Section or statement | Example |
|---|---|
| Four Canonical Priors in Closed Form | [`ex01_classical_priors.py`](ch11_benchmarks_deployment/ex01_classical_priors.py) |
| Lemma (Structural-prior sample-complexity advantage) | [`ex02_structural_prior.py`](ch11_benchmarks_deployment/ex02_structural_prior.py) |
| Verification Protocol: Algorithm (Benchmark Recovery Verification); Phase 1 | [`ex03_benchmark_recovery.py`](ch11_benchmarks_deployment/ex03_benchmark_recovery.py) |
| Reproducible Empirical Spine; Example (Why schema validity is not enough); Empirical Registry and Claim Boundaries; Ablation Ladder | [`ex04_execution_spine.py`](ch11_benchmarks_deployment/ex04_execution_spine.py) |
| Replay Packet, Statistical Standard, and Cost Accounting | [`ex05_replay_packet.py`](ch11_benchmarks_deployment/ex05_replay_packet.py) |
| Environment Specification; Three Regimes | [`execution_env.py`](ch11_benchmarks_deployment/execution_env.py) |
| State Estimation via Extended Kalman Filter; F3; Uncertainty Gating and Fallbacks | [`ex06_ekf_health_gate.py`](ch11_benchmarks_deployment/ex06_ekf_health_gate.py) |
| Phase 4: Stress Tests (S1–S4); F2; regime table | [`ex07_stress_tests.py`](ch11_benchmarks_deployment/ex07_stress_tests.py) |
| Validation, Stress Testing, and Deployment: Stress-Test Matrix | [`ex08_stress_matrix.py`](ch11_benchmarks_deployment/ex08_stress_matrix.py) |
| Mechanism-Invariance Falsification: Orbit Dispersion | [`ex09_orbit_dispersion.py`](ch11_benchmarks_deployment/ex09_orbit_dispersion.py) |
| From Model Cards to Action Cards (`tab:from-model-cards-to-action-cards`) | [`ex10_action_card.py`](ch11_benchmarks_deployment/ex10_action_card.py) |
| Statistical Validation Framework: Definition (Policy Comparison Test), Proposition (Sample Size for A/B Testing), Remark (deployment cadence), Algorithm (Block Bootstrap), multiple testing | [`ex11_promotion_statistics.py`](ch11_benchmarks_deployment/ex11_promotion_statistics.py) |

## Chapter 12: Finance Applications and Reference Architectures

| Section or statement | Example |
|---|---|
| Example 1: A Population of LLM Execution Agents (MFG); Proposition (MFG equilibrium feedback) | [`ex01_mfg_execution.py`](ch12_finance_applications/ex01_mfg_execution.py) |
| Example 2: Two LLM Market-Makers and a Prohibited Coordination Equilibrium; Proposition (collusion threshold) | [`ex02_market_maker_collusion.py`](ch12_finance_applications/ex02_market_maker_collusion.py) |
| Example 3: LLM Order Routing Under a MiFID II CMDP | [`ex03_cmdp_order_routing.py`](ch12_finance_applications/ex03_cmdp_order_routing.py) |
| Example 4: LLM Portfolio Manager and the Horizon Budget; Propositions (independence), (correlated errors), (KL tail) | [`ex04_horizon_budget.py`](ch12_finance_applications/ex04_horizon_budget.py) |
| Example 5: LLM Research Ingestion and Thesis Extraction; Remark (Citation-constrained extraction) | [`ex05_citation_constrained_extraction.py`](ch12_finance_applications/ex05_citation_constrained_extraction.py) |
| Example 6: Treasury Operations and Dual Control; Design Principle (Dual-control separation) | [`ex06_treasury_dual_control.py`](ch12_finance_applications/ex06_treasury_dual_control.py) |
| Reference Architectures by Function: Wealth and Client Service; A Simple Placement Test | [`ex07_wealth_suitability.py`](ch12_finance_applications/ex07_wealth_suitability.py) |
| Reference Architectures by Function: Wealth and Client Service; A Simple Placement Test | [`_placement.py`](ch12_finance_applications/_placement.py) |
| Middle- and Back-Office Use Cases: KYC and AML: pipeline decomposition | [`ex08_kyc_aml_pipeline.py`](ch12_finance_applications/ex08_kyc_aml_pipeline.py) |
| Case Study 4: Portfolio Risk Sentinel | [`ex09_risk_sentinel.py`](ch12_finance_applications/ex09_risk_sentinel.py) |

## Chapter 13: The 2026 U.S. Model-Risk Revision and Agentic Finance

| Section or statement | Example |
|---|---|
| The new model boundary; Principle *Out of scope is not out of governance*; scope table | [`ex01_scope_decomposition.py`](ch13_model_risk_sr26/ex01_scope_decomposition.py) |
| Materiality, inherent risk, and aggregate exposure; Principle *Materiality follows decision impact, not algorithmic glamour* | [`ex02_materiality_aggregate_risk.py`](ch13_model_risk_sr26/ex02_materiality_aggregate_risk.py) |
| Effective challenge for systems that delegate; the validator packet and its four questions | [`ex03_validator_packet.py`](ch13_model_risk_sr26/ex03_validator_packet.py) |
| Validation and monitoring after SR 26-2; evidence table (validation concepts to evidence) | [`ex04_outcomes_monitoring.py`](ch13_model_risk_sr26/ex04_outcomes_monitoring.py) |
| A three-file governance architecture; Principle *Three-file governance for hybrid financial agents*; *Roles and responsibilities*; Mapping back to $\mathfrak{A}$ | [`ex05_three_file_governance.py`](ch13_model_risk_sr26/ex05_three_file_governance.py) |
| A three-file governance architecture; Principle *Three-file governance for hybrid financial agents*; *Roles and responsibilities*; Mapping back to $\mathfrak{A}$ | [`governance_files.py`](ch13_model_risk_sr26/governance_files.py) |
| Change management after the 2026 revision; change taxonomy table | [`ex06_change_management.py`](ch13_model_risk_sr26/ex06_change_management.py) |
| Calibration box *Legal-currency date*; Cross-jurisdiction overlay: the EU AI Act (regulatory update, high-risk classification, penalty table); UK overlay: PRA SS1/23 | [`ex07_legal_currency_overlay.py`](ch13_model_risk_sr26/ex07_legal_currency_overlay.py) |
| Immutable audit: Agent Audit Trail as work-in-progress pattern (append-only, cryptographically linked storage; transport-agnostic export) | [`ex08_aat_ledger.py`](ch13_model_risk_sr26/ex08_aat_ledger.py) |

## Chapter 14: Limitations and Counterarguments

| Section or statement | Example |
|---|---|
| Three Objections That Deserve More Weight: "deterministic controls are not free" (with the maintenance principle of Chapter 3) | [`ex01_maintenance_breakeven.py`](ch14_limitations/ex01_maintenance_breakeven.py) |
| The Bitter-Lesson Objection: Remark (Structural generalization lowers error but not the robustness floor) | [`ex02_robustness_floor.py`](ch14_limitations/ex02_robustness_floor.py) |
| The Advanced-Reasoning Objection: Objection (Future reasoning models may absorb the deterministic core), Definition (Reasoning kernel with certificate), Proposition (Capability shifts the frontier, not the authority rule), Boundary Principle (Reasoning is allowed to be stochastic; authority is not) | [`ex03_reasoning_kernel_certificate.py`](ch14_limitations/ex03_reasoning_kernel_certificate.py) |
| The Cost Objection: the portfolio rule and "the tail of the loss distribution" (with Proposition (Stochastic vs. deterministic break-even) of Chapter 3) | [`ex04_tail_breaks_breakeven.py`](ch14_limitations/ex04_tail_breaks_breakeven.py) |
| The Premature-Standardization Objection, and Pilot Evidence That Qualifies the Predictions ("the agent kernel is not one kernel") | [`ex05_evidence_gated_authority.py`](ch14_limitations/ex05_evidence_gated_authority.py) |
| The Refined Thesis: the resulting architecture, natural-language exploration -> typed proposal -> deterministic verification -> authorized execution -> causal audit (with the two-channel protocol of Chapter 2) | [`ex06_refined_thesis_pipeline.py`](ch14_limitations/ex06_refined_thesis_pipeline.py) |

## Chapter 15: From Architecture to Production: A Practitioner's Playbook

| Section or statement | Example |
|---|---|
| Migration Roadmap: From Promptware to Production; Migration Decision Matrix | [`ex01_migration_roadmap.py`](ch15_practitioner_playbook/ex01_migration_roadmap.py) |
| Human-AI Handoff Protocols: Definition (Delegation contract); Human Oversight and Handoff | [`ex02_handoff_protocol.py`](ch15_practitioner_playbook/ex02_handoff_protocol.py) |
| Autonomy Budgeting: the autonomy gate; Design Principle (Bounded financial-authority autonomy) | [`ex03_autonomy_gate.py`](ch15_practitioner_playbook/ex03_autonomy_gate.py) |
| Autonomy Budgeting: Autonomy-Budget Calibration Worksheet; Corollary (The bounded-autonomy rule) | [`ex04_autonomy_worksheet.py`](ch15_practitioner_playbook/ex04_autonomy_worksheet.py) |
| Tooling, Schemas, and Transaction Semantics: the registry entry; Tool transaction classes | [`ex05_tool_registry.py`](ch15_practitioner_playbook/ex05_tool_registry.py) |
| The Shield: a testable shield rule; Example shield specification | [`ex06_shield_spec.py`](ch15_practitioner_playbook/ex06_shield_spec.py) |
| Audit Logging and Replay: Definition (Replay-complete audit log); Theorem (Replay determinism) | [`ex07_replay_audit.py`](ch15_practitioner_playbook/ex07_replay_audit.py) |
| Red-Team Workbook; A Taxonomy of Agent Failures | [`ex08_red_team_workbook.py`](ch15_practitioner_playbook/ex08_red_team_workbook.py) |
| Production Readiness; Use-Case Triage; The Agent Control File; The Red-Line Test | [`ex09_readiness_gate.py`](ch15_practitioner_playbook/ex09_readiness_gate.py) |
| Capstone: Execution Agent | [`ex10_capstone_execution_agent.py`](ch15_practitioner_playbook/ex10_capstone_execution_agent.py) |
| Capstone: Execution Agent | [`capstone_rules.py`](ch15_practitioner_playbook/capstone_rules.py) |
| Capstone: Execution Agent | [`capstone_core.py`](ch15_practitioner_playbook/capstone_core.py) |
| Capstone: Execution Agent | [`capstone_hardened.py`](ch15_practitioner_playbook/capstone_hardened.py) |
| Capstone: Numerical Companion | [`ex11_capstone_numerical_companion.py`](ch15_practitioner_playbook/ex11_capstone_numerical_companion.py) |

## Appendix A: Technical Appendices and Reference Material

| Section or statement | Example |
|---|---|
| Change of Measure: Definition (Radon-Nikodym derivative), Theorem (Girsanov theorem, scalar form) | [`ex01_change_of_measure.py`](appA_technical_appendices/ex01_change_of_measure.py) |
| Convex Analysis: Definition (Convex function and subgradient), Theorem (Fenchel duality); Benchmark formulas reference, CVaR row | [`ex02_cvar_convex_duality.py`](appA_technical_appendices/ex02_cvar_convex_duality.py) |
| Self-Contained Empirical Spine: the minimal audit row and the toy replay trace | [`ex03_audit_row_replay_trace.py`](appA_technical_appendices/ex03_audit_row_replay_trace.py) |
| Self-Contained Empirical Spine: the minimal audit row and the toy replay trace | [`audit_contracts.py`](appA_technical_appendices/audit_contracts.py) |
| Self-Contained Empirical Spine: the minimal audit row and the toy replay trace | [`negotiation.py`](appA_technical_appendices/negotiation.py) |
| Self-Contained Empirical Spine: the minimal audit row and the toy replay trace | [`nvda_scenario.py`](appA_technical_appendices/nvda_scenario.py) |
| Self-Contained Empirical Spine: the snapshot fields; Reproducibility Packet for the Execution Agent: the environment record and the final note | [`ex04_reproducibility_snapshot.py`](appA_technical_appendices/ex04_reproducibility_snapshot.py) |
| Agent Control File Template: Compact machine-readable skeleton, Review cadence; Fourteen Operating Principles (OP4, OP12, OP13) | [`ex05_agent_control_file.py`](appA_technical_appendices/ex05_agent_control_file.py) |
| Agent Control File Template: Compact machine-readable skeleton, Review cadence; Fourteen Operating Principles (OP4, OP12, OP13) | [`control_file.py`](appA_technical_appendices/control_file.py) |
| Prompt optimization as bilevel financial model selection: Proposition (Prompt-selection optimism), Operational implication | [`ex06_prompt_selection_optimism.py`](appA_technical_appendices/ex06_prompt_selection_optimism.py) |
| Tool use as a semi-Markov decision process: Definition (Latency-adjusted value of information), Proposition (Fallback dominance condition), Financial reading | [`ex07_tool_option_fallback.py`](appA_technical_appendices/ex07_tool_option_fallback.py) |
| Offline evaluation, support, and causal deployment value: Distributionally robust stress testing and reverse stress (`eq:wasserstein_stress_dual`) | [`ex08_robust_reverse_stress.py`](appA_technical_appendices/ex08_robust_reverse_stress.py) |
| Human-agent committees and convex aggregation: Proposition (Convex committee existence), `eq:committee_aggregator`; Axioms for agentic financial rationality: Protocol Rule (Projection into an encoded feasible set) | [`ex09_feasible_set_committee.py`](appA_technical_appendices/ex09_feasible_set_committee.py) |
