# Agent-Oriented Planning (AOP): Technical Design Document

## Table of Contents

1. [Overview](#1-overview)
2. [System Architecture](#2-system-architecture)
3. [Core Design Principles](#3-core-design-principles)
   - 3.1 [Solvability](#31-solvability)
   - 3.2 [Completeness](#32-completeness)
   - 3.3 [Non-Redundancy](#33-non-redundancy)
4. [Plan Adjustment Based on Responses (Feedback Loop)](#4-plan-adjustment-based-on-responses-feedback-loop)
5. [Python Modules and Their Roles](#5-python-modules-and-their-roles)
6. [Reward Model Deep Dive](#6-reward-model-deep-dive)
7. [End-to-End Pipeline](#7-end-to-end-pipeline)
8. [Design Principle Cross-Reference](#8-design-principle-cross-reference)
9. [Aspects Not Covered Previously — Reusable Architectural Patterns](#9-aspects-not-covered-previously--reusable-architectural-patterns)
   - 9.1 [Meta-Agent / Executor Separation](#91-meta-agent--executor-separation--the-fundamental-architectural-split)
   - 9.2 [DAG-Based Task Decomposition vs Linear Chain](#92-dag-based-task-decomposition-vs-linear-chain)
   - 9.3 [Three History Provision Strategies](#93-three-history-provision-strategies-dep-parameter)
   - 9.4 [Summarization Agent](#94-summarization-agent--final-response-synthesis)
   - 9.5 [Majority Voting for Uncertain Tasks](#95-majority-voting-for-uncertain-tasks-plan_execution_multi_math)
   - 9.6 [Deterministic Planning via Temperature = 0.0](#96-deterministic-planning-via-temperature--00)
   - 9.7 [Retry + JSON Validation Guard](#97-retry--json-validation-guard)
   - 9.8 [Top-2 Candidate Agent Pre-selection](#98-top-2-candidate-agent-pre-selection-name_1-name_2)
   - 9.9 [Per-Response Token and Latency Telemetry](#99-per-response-token-and-latency-telemetry)
   - 9.10 [Scoring as Training Signal](#910-scoring-as-training-signal-level_score--score_map)
10. [AOP vs Chain-of-Thought: Principled Distinctions](#10-aop-vs-chain-of-thought-principled-distinctions)
    - 10.1 [Conceptual Model](#101-conceptual-model)
    - 10.2 [Planning is Separate from Reasoning](#102-planning-is-separate-from-reasoning)
    - 10.3 [Context Scoping vs Prompt Stuffing](#103-context-scoping-vs-prompt-stuffing)
    - 10.4 [Specialisation vs Generalisation](#104-specialisation-vs-generalisation)
    - 10.5 [Evaluation and Self-Improvement](#105-evaluation-and-self-improvement)
    - 10.6 [When to Prefer CoT vs AOP](#106-when-to-prefer-cot-vs-aop)
11. [Reusable Patterns Checklist](#11-reusable-patterns-checklist-for-building-similar-planners)
12. [Sample Prompt Walkthrough — End-to-End Trace](#12-sample-prompt-walkthrough--end-to-end-trace)
    - 12.1 [Sample Query and Expected Agent Map](#121-sample-query-and-expected-agent-map)
    - 12.2 [Stage 1 — Initial Plan Generation](#122-stage-1--initial-plan-generation)
    - 12.3 [Stage 2 — Plan Modification and Key Decision Cascade](#123-stage-2--plan-modification-and-key-decision-cascade)
    - 12.4 [Stage 3 — Plan Execution](#124-stage-3--plan-execution)
    - 12.5 [Stage 4 — Final Synthesis](#125-stage-4--final-synthesis)
    - 12.6 [Stage 5 — Scoring and Feedback Loop](#126-stage-5--scoring-and-feedback-loop)
    - 12.7 [Stage 6 — Final Evaluation](#127-stage-6--final-evaluation)
    - 12.8 [Decision Point Summary](#128-decision-point-summary)
    - 12.9 [Full Flow Diagram for the Sample Query](#129-full-flow-diagram-for-the-sample-query)

---

## 1. Overview

Agent-Oriented Planning (AOP) is a framework for decomposing complex user queries into sub-tasks that are allocated to specialised LLM-powered agents. A **meta-agent** orchestrates the full lifecycle: it decomposes the query, scores each sub-task against agent capabilities via a trained reward model, applies targeted corrections, executes the plan through the appropriate agents, and evaluates final answers—cycling through a feedback loop to improve robustness.

The framework targets four specialised agents:

| Agent | Capability |
|---|---|
| `code_agent` | Generates Python for precise computations |
| `math_agent` | Solves mathematical problems step-by-step |
| `search_agent` | Queries the Bing Search API for factual information |
| `commonsense_agent` | Applies logical/commonsense reasoning |

The three foundational design principles that govern plan quality are **Solvability**, **Completeness**, and **Non-Redundancy**.

---

## 2. System Architecture

```
User Query
    │
    ▼
┌──────────────────────────────────────┐
│  planner_gpt  (planner.py)           │
│  Decomposes query → initial plan     │
│  (JSON: task, id, name, dep, reason) │
└──────────────┬───────────────────────┘
               │
               ▼
┌──────────────────────────────────────┐
│  plan_modify  (planner.py)           │
│  ┌─────────────────────────────────┐ │
│  │  Reward Model  (MLP.py)         │ │
│  │  SimilarityMLP scores each      │ │
│  │  subtask vs agent descriptions  │ │
│  └─────────────────────────────────┘ │
│  Enforces Solvability,               │
│  Completeness, Non-Redundancy        │
└──────────────┬───────────────────────┘
               │
               ▼
┌──────────────────────────────────────┐
│  plan_execution  (get_response.py)   │
│  Dispatches each subtask to its      │
│  assigned agent with history context │
└──────────────┬───────────────────────┘
               │
               ▼
┌──────────────────────────────────────┐
│  Evaluation & Feedback (evaluate.py, │
│  pipeline.py)                        │
│  Scores answers; triggers re-plan    │
│  if solvability is violated          │
└──────────────────────────────────────┘
```

---

## 3. Core Design Principles

### 3.1 Solvability

**Definition:** Every sub-task in the plan must be solvable by at least one available agent. A sub-task is unsolvable if no agent's capability aligns with its requirements.

#### How AOP Enforces Solvability

Solvability is enforced in `plan_modify()` inside [planner.py](planner.py) through a three-tier decision cascade driven by the reward model score.

**Step 1 — MLP reward scoring**

```python
# planner.py – plan_reward()
def plan_reward(plan, descriptions, model, tokenizer, MLP):
    plan_score = []
    for i in range(len(plan)):
        subtask_score = {}
        for agent_name in descriptions.keys():
            subtask_score[agent_name] = round(
                score(plan[i]['task'], descriptions[agent_name], model, tokenizer, MLP).item(), 4
            )
        plan_score.append(subtask_score)
    return plan_score
```

For every subtask, the reward model produces a solvability score `∈ [0, 1]` for **each** agent. Two threshold constants govern decisions:

| Constant | Default | Meaning |
|---|---|---|
| `threshold_up` | `0.625` | "Confident" — assign directly |
| `threshold_down` | `0.125` | "Unsolvable" — must re-plan |
| `threshold_similar` | `0.7` | Cosine similarity for task rewriting |

**Step 2 — Decision logic for solvability**

```python
# planner.py – plan_modify() solvability decision
if scores[0] >= threshold_up:
    plan[i]['agent'] = names[0]          # CASE A: high confidence, assign directly
elif max(scores[1:]) >= threshold_up:
    plan[i]['agent'] = names[...]         # CASE B: second-best agent qualifies
elif max(scores) < threshold_down:
    print('This subtask cannot be accomplished by any agent.')
    # CASE C: no agent qualifies → trigger semantic fallback or re-planning
```

**Case C — Cosine-Similarity Fallback:** If all MLP scores fall below `threshold_down`, the system searches the live agent representation library for a semantically similar high-scoring task:

```python
# planner.py
task_embd = semb(plan[i]['task'], model, tokenizer)
cos_name1 = F.cosine_similarity(task_embd, torch.stack(agent_rep_embd[name1]))
```

`F.cosine_similarity` (from `torch.nn.functional`) computes per-representation cosine similarity. If any representation crosses `threshold_similar = 0.7`, the task is **rewritten** to match the proven solvable form.

**Case D — Expand via `plan_in_detail_prompt`:** When neither the reward score nor cosine similarity admits any agent, the meta-agent is re-invoked via the `plan_in_detail_prompt` to break the unsolvable sub-task into finer-grained sub-tasks that _can_ be matched:

```python
# planner.py
res = agent(plan_in_detail_prompt % (query, original_subtasks, plan[i]['task']))
```

The prompt explicitly instructs that new sub-tasks must not duplicate existing ones, bridging solvability and non-redundancy simultaneously.

---

### 3.2 Completeness

**Definition:** The set of sub-tasks must collectively cover all key aspects of the original query—every important noun, number, and requirement must be addressed by at least one sub-task.

#### How AOP Enforces Completeness

**Structural enforcement via the meta-agent prompt**

`planner_prompt` (defined in [prompt.py](prompt.py)) instructs the LLM to include all important information:

```
"Make sure all the important information such as nouns or numbers are included in the sub-tasks."
```

Dependency tracking is embedded in the plan JSON schema:

```json
{"task": "...", "id": 2, "name": "math_agent", "dep": [1], "reason": "..."}
```

The `dep` field ensures that a downstream sub-task explicitly consumes the result of an upstream one, enforcing a complete information-flow chain.

**LLM-as-a-Judge completeness detection**

The `plan_detector_prompt` in [prompt.py](prompt.py) defines a dedicated completeness audit step:

```
"Detect whether the plan satisfies the completeness: Evaluate whether the set of subtasks
covers all key aspects of the original task including important numbers and nouns. Check if
each important element and requirement from the original task is addressed by at least one subtask."
```

**Dependency awareness at execution time**

In `get_response.py`, the `dep_detect_prompt` checks at runtime whether the information available from declared dependencies is actually sufficient:

```
"Assess Dependency Information: Evaluate if the provided dependency information is sufficient
to complete the task. If not, review all historical data to find supplemental information."
```

If the dependency bundle is incomplete, the system scans historical task responses and either patches from history or flags missing information—ensuring completeness is maintained even when the plan is partially executed.

**Sub-task rewriting for content preservation**

The `redescribe_subtask_prompt` in [prompt.py](prompt.py) enforces that key information is **never lost** during task rewriting:

```
"Rewrite the following sentence based on the given example, while keeping the key information unchanged."
```

---

### 3.3 Non-Redundancy

**Definition:** No two sub-tasks should contain identical information or requirements. Redundancy wastes computation and can cause conflicting answers.

#### How AOP Enforces Non-Redundancy

**Semantic deduplication in agent representations**

The `agent_rep()` function in [reward_model/representations.py](reward_model/representations.py) builds a non-redundant library of reference tasks per agent using cosine-similarity filtering:

```python
# representations.py
def agent_rep(rep, threshold=0.7, model=model, tokenizer=tokenizer):
    rep_embd = semb(rep, model, tokenizer)
    rep_sim  = [rep[0]]
    rep_embd_sim = [rep_embd[0]]
    for i in range(1, len(rep)):
        flag = 0
        for j in range(len(rep_sim)):
            if F.cosine_similarity(rep_embd[i].unsqueeze(0),
                                   rep_embd_sim[j].unsqueeze(0)) > threshold:
                flag = 1
                break
        if flag == 0:
            rep_sim.append(rep[i])       # Only add if sufficiently different
            rep_embd_sim.append(rep_embd[i])
    return rep_sim, rep_embd_sim
```

This cosine-similarity deduplication (threshold 0.7–0.9 depending on context) ensures that the representation library itself is semantically diverse, preventing similar tasks from contaminating allocation decisions.

**Prompt-level enforcement**

The `plan_in_detail_prompt` carries an explicit non-redundancy constraint when expanding an unsolvable sub-task:

```
"Make sure that there are no duplicate content between new sub-tasks and the given
preliminary task decomposition."
```

**LLM-as-a-Judge redundancy detection**

The `plan_detector_prompt` also checks non-redundancy:

```
"Detect whether the plan satisfies the non-redundancy: Evaluate whether any two sub-tasks
contain identical information and requirements. If there is any redundant part, list and
provide suggestions for optimizing the plan."
```

**Training data diversity**

In [reward_model/training_data.py](reward_model/training_data.py), when preparing the reward model training dataset, each agent's descriptions are represented by 10 paraphrastic variants (from [reward_model/agents_descriptions.py](reward_model/agents_descriptions.py)), helping the reward model learn to score _semantically distinct_ sub-tasks reliably rather than rewarding surface-level repetition.

---

## 4. Plan Adjustment Based on Responses (Feedback Loop)

AOP implements a multi-level feedback mechanism to incorporate response quality back into planning decisions.

### 4.1 Immediate Inline Adjustment (plan_modify)

During plan construction, `plan_modify()` adjusts the plan _before_ execution:

| Trigger | Adjustment |
|---|---|
| Top agent score ≥ `threshold_up` | Direct assignment — no change |
| No score ≥ `threshold_up`, cosine sim ≥ `threshold_similar` | Task **rewritten** to align with proven form using `redescribe_subtask_prompt` |
| No score ≥ `threshold_up`, no cosine match | Task **expanded** to finer sub-tasks using `plan_in_detail_prompt` |
| All scores < `threshold_down` | Flag as unsolvable; triggers `replan_prompt` via `planner_gpt` |

### 4.2 Post-Execution Scoring and Feedback

After each agent responds, the scorer (defined via `scorer_prompt` in [prompt.py](prompt.py)) evaluates **three dimensions**:

| Dimension | Scale | Meaning |
|---|---|---|
| **Correctness** | 0–2 | How accurate is the answer? |
| **Relevance** | 0–2 | Does it address the subtask? |
| **Completeness** | 0–2 | Are all aspects covered? |

The composite `score_map` in [utils.py](utils.py) converts (correctness, relevance, completeness) triples to a single integer score 0–8:

```python
score_map = {
    (2, 2, 2): 8,
    (2, 1, 2): 7,
    (2, 2, 1): 6,
    ...
}
```

Scored responses feed back into `representations.py` to update the agent representation library: only subtasks with scores ≥ threshold (default 10) are retained as canonical representations. This closes the feedback loop—execution quality improves the quality of future solvability assessments.

### 4.3 Final Answer Evaluation

[evaluate.py](evaluate.py) uses a **CompareGPT** judge (`evaluate_prompt`) that compares the final synthesised answer against ground-truth:

```
"A correct prediction includes the ground-truth answer. You must answer 'no' if there
are any specific details in the ground-truth answer that are not mentioned in the prediction."
```

This binary yes/no verdict surfaces plan-level failures, allowing the pipeline to retry or replan entire queries.

### 4.4 Re-planning via `replan_prompt`

When a sub-task is flagged as unsolvable by the reward model, [prompt.py](prompt.py) provides the `replan_prompt`:

```python
replan_prompt = '''
...Given the user query: %s, the preliminary task decomposition is: %s.
But the sub-task: %s cannot be solved by any agent. Now you are responsible for
replanning this sub-task based on agents' capabilities. Output the new sub-task...
'''
```

This directs the meta-agent to regenerate only the problematic sub-task, preserving the rest of the plan—a targeted, efficient correction.

### 4.5 Dependency Check Before Execution

Inside `plan_execution()` in [get_response.py](get_response.py), `dep_detect_prompt` verifies dependency sufficiency before each sub-task is dispatched:

```
1. Is the dependency information sufficient: ***Yes***/***No***
2. Relevant information from historical data: ~~~numbers~~~
3. Missing information: $$$Specific missing information$$$
```

If insufficient, supplemental history is automatically retrieved, preventing incomplete information from causing agent failures mid-execution.

---

## 5. Python Modules and Their Roles

### 5.1 `planner.py` — Meta-Agent and Plan Modification

**Key classes/functions:**

| Symbol | Role |
|---|---|
| `planner_gpt` | Wraps GPT-4o to decompose queries into JSON plans |
| `plan_reward()` | Scores each (subtask, agent) pair using the reward MLP |
| `plan_modify()` | Enforces all three design principles; returns corrected plan |
| `agent()` | Generic LLM call for rewriting, re-planning, and detection tasks |

**Primary principle addressed:** Solvability (all three cases), Non-Redundancy (via `plan_in_detail` constraint)

**Key Python dependencies:**
- `torch`, `torch.nn.functional` — MLP inference, cosine similarity
- `transformers.AutoTokenizer`, `AutoModel` — sentence-transformer loading
- `requests` — GPT API calls

---

### 5.2 `MLP.py` — Reward Model Architecture

```python
class SimilarityMLP(nn.Module):
    def __init__(self):
        self.fc1 = nn.Linear(768, 256)   # Input: concat(subtask_embd, desc_embd) ∈ R^768
        self.fc2 = nn.Linear(256, 64)
        self.fc3 = nn.Linear(64, 1)      # Output: solvability score ∈ (0, 1)
    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        x = torch.sigmoid(self.fc3(x))   # Sigmoid bounds output to [0,1]
        return x
```

The input is a 768-dimensional vector formed by concatenating the 384-dimensional sentence embeddings of the subtask and the agent description (from the Sentence-Transformers `strans` model). The sigmoid output is interpreted as the probability that the agent can solve the subtask.

**Primary principle addressed:** Solvability (core scoring mechanism)

**Key Python dependencies:**
- `torch.nn.Linear`, `torch.relu`, `torch.sigmoid` — feed-forward network
- `torch.nn.Module` — PyTorch module base class

---

### 5.3 `embedding_model.py` + `utils.py` — Sentence Embeddings

```python
def mean_pooling(model_output, attention_mask):
    token_embeddings = model_output[0]
    input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
    return torch.sum(token_embeddings * input_mask_expanded, 1) / \
           torch.clamp(input_mask_expanded.sum(1), min=1e-9)

def semb(sentence, model, tokenizer):
    encoded_input = tokenizer(sentence, padding=True, truncation=True, return_tensors='pt')
    with torch.no_grad():
        model_output = model(**encoded_input)
    sentence_embeddings = mean_pooling(model_output, encoded_input['attention_mask'])
    sentence_embeddings = F.normalize(sentence_embeddings, p=2, dim=1)
    return sentence_embeddings   # Unit-length embedding ∈ R^384
```

`semb()` produces **L2-normalised mean-pooled sentence embeddings**. Normalisation is critical: it ensures that cosine similarity computed downstream (`F.cosine_similarity`) equals the dot product, making thresholding (`threshold_similar = 0.7`) geometrically meaningful and threshold-invariant to sentence length.

**Primary principle addressed:** Solvability (cosine fallback), Non-Redundancy (deduplication)

**Key Python dependencies:**
- `transformers.AutoTokenizer`, `AutoModel` — Sentence-Transformers (HuggingFace)
- `torch.no_grad()` — disables gradient computation for inference
- `torch.nn.functional.normalize` — L2 normalisation

---

### 5.4 `reward_model/representations.py` — Agent Knowledge Base

Builds and maintains a **non-redundant** set of reference sub-tasks per agent, filtered from historical high-scoring executions:

```python
def representations(path, threshold=0.9, score=10):
    # 1. Load all subtasks with score >= threshold from execution history
    # 2. Separate by agent type
    # 3. Deduplicate per agent using agent_rep() (cosine similarity filter)
    return code_rep, code_rep_embd, math_rep, math_rep_embd, ...
```

The deduplicated embeddings (`*_rep_embd`) are used in `plan_modify()` for the cosine-similarity fallback path, while the text representations (`*_rep`) are used to craft rewrite prompts.

**Primary principle addressed:** Non-Redundancy (representation library), Solvability (fallback matching)

**Key Python dependencies:**
- `torch.nn.functional.cosine_similarity` — pairwise similarity filtering
- `collections.Counter` — frequency analysis of agent assignments

---

### 5.5 `reward_model/training_data.py` + `reward_model/reward_model_training.py` — Reward Model Training

`training_data.py` prepares the dataset:

```python
# Each (subtask, agent_description) pair is embedded and concatenated
subtasks_embd     = semb(subtasks, model, tokenizer)      # shape: (N, 384)
descriptions_embd = semb(descriptions, model, tokenizer)  # shape: (N, 384)
x_tensor = torch.cat((subtasks_embd, descriptions_embd), 1)  # shape: (N, 768)
y_tensor = torch.tensor(scores).reshape(-1, 1)            # Normalised in training
```

Each agent description is represented with **10 paraphrastic variants** (from `agents_descriptions.py`), multiplying training diversity 10× and improving generalisation to varied subtask phrasings.

`reward_model_training.py` trains with:

```python
criterion = nn.MSELoss()
optimizer = optim.Adam(MLP.parameters(), lr=0.0001)
# Target: y_batch / 10  → normalises original score scale to [0, 1]
loss = criterion(outputs, y_batch / 10)
```

**Key Python dependencies:**
- `torch.utils.data.TensorDataset`, `DataLoader`, `random_split` — dataset management
- `torch.nn.MSELoss` — regression loss for score prediction
- `torch.optim.Adam` — adaptive gradient optimisation
- `tqdm` — training progress visualisation

---

### 5.6 `reward_model/agents_descriptions.py` — Capability Vocabulary

Provides 10 semantically distinct phrasings for each agent's capability. These serve two functions:

1. **Reward model training diversity** — training the MLP on multiple phrasings improves robustness.
2. **Scoring at inference time** — `plan_reward()` uses `descriptions[agent_name][0]` (the canonical description) to score each subtask.

**Primary principle addressed:** Solvability (accurate capability scoring)

---

### 5.7 `prompt.py` — Prompt Engineering for Design Principles

Each design principle has dedicated prompt templates:

| Prompt | Principle | Purpose |
|---|---|---|
| `planner_prompt` / `meta_agent_prompt` | Completeness | Ensures important info (nouns, numbers) is in sub-tasks |
| `plan_detector_prompt` | Completeness + Non-Redundancy | LLM-as-a-Judge audit of the plan |
| `redescribe_subtask_prompt` | Solvability + Completeness | Rewrite task to match a solvable form without losing key info |
| `plan_in_detail_prompt` | Solvability + Non-Redundancy | Expand unsolvable sub-task; prohibit duplication explicitly |
| `replan_prompt` | Solvability | Targeted re-planning of a failing sub-task |
| `dep_detect_prompt` | Completeness | Runtime dependency sufficiency check |
| `scorer_prompt` | Feedback | Multi-dimensional scoring post execution |
| `evaluate_prompt` | Feedback | Final answer binary verdict |

---

### 5.8 `get_response.py` — Multi-Agent Execution Engine

Dispatches each sub-task to its assigned agent and manages the **history context** for dependency resolution:

```python
def get_response(agent_name, subtask, query, ollama=False, history=None, model_name=None):
    if agent_name == 'math_agent':    ...  # Step-by-step reasoning + rewrite
    elif agent_name == 'code_agent':  ...  # Code generation + subprocess execution + rewrite
    elif agent_name == 'search_agent': ... # Bing API query + answer extraction
    elif agent_name == 'commonsense_agent': ... # Direct reasoning
```

For the `code_agent`, code is **sandboxed** via `subprocess.run([sys.executable, "-c", code], ...)` with a 10-second timeout, providing safety isolation. For `math_agent`, a secondary rewrite step converts the LaTeX-boxed answer into a natural language sentence, improving downstream comprehension by dependent sub-tasks.

**Key Python dependencies:**
- `subprocess` — sandboxed Python code execution
- `importlib.reload` — hot-reloading for iterative development
- `torch.nn.functional` — cosine similarity for dependency resolution

---

### 5.9 `search.py` — Search Agent Backend

```python
class BingSearchAPI:
    def search(self, query: str):
        response = requests.get(self.endpoint, headers=headers, params=params)
        search_result = [response.json()['webPages']['value'][i]['snippet'] for i in range(10)]
        # Rewrites raw snippets into a coherent answer via LLM
        prompt = rewrite_search_agent_prompt % (query, search_result)
        output = agent(prompt)
        return output, prompt_tokens, completion_tokens
```

The search agent fetches the top-10 Bing snippets and uses the LLM to distil a concise answer—ensuring the response fed to downstream sub-tasks is compact and relevant, preserving completeness without adding noise.

---

### 5.10 `pipeline.py` — End-to-End Orchestration

Ties all components together:

1. **Plan generation** — `planner_gpt.plan()` produces the initial JSON plan.
2. **Plan validation** — `is_valid_json()` from `utils.py` guards against API failures.
3. **Plan modification** — `plan_modify()` enforces the three principles.
4. **Response collection** — `plan_execution()` dispatches and collects all agent responses.
5. **Evaluation** — `evaluate_prompt` compares final answers to ground truth.
6. **Label & scoring** — structured scoring drives reward model update.

---

### 5.11 `evaluate.py` — Automated Evaluation

Implements CompareGPT-style evaluation: given a query, ground-truth answer, and predicted answer, the LLM judge returns yes/no, enabling bulk automated accuracy measurement over datasets like HuskyQA.

---

## 6. Reward Model Deep Dive

### Input Construction

```
subtask_text  ──[semb]──► R^384 ─┐
                                  ├─[concat]─► R^768 ──[SimilarityMLP]──► score ∈ (0,1)
agent_desc    ──[semb]──► R^384 ─┘
```

The concatenation captures the **alignment** between a sub-task's semantic content and an agent's capability domain. The MLP learns the non-linear mapping from this alignment representation to a solvability score, supervised by actual execution scores from historical runs.

### Threshold Semantics

| Range | Interpretation |
|---|---|
| `score ≥ 0.625` | High confidence — assign immediately |
| `0.125 ≤ score < 0.625` | Ambiguous — fallback to cosine similarity against representation library |
| `score < 0.125` | Unsolvable — trigger re-planning or expansion |

### Training Target Normalisation

Raw execution scores are integer-valued (0–10). The training objective normalises them to `[0, 1]` by dividing by 10:

```python
loss = criterion(outputs, y_batch / 10)
```

The sigmoid activation at the output layer (`torch.sigmoid`) ensures predictions remain in `[0, 1]`, consistent with the normalised targets.

---

## 7. End-to-End Pipeline

```
Query
  │
  ├─ [planner_gpt] ──► Initial Plan (JSON)
  │         │
  │         ▼
  │   is_valid_json()? ──No──► retry (up to 5 times)
  │         │ Yes
  │         ▼
  │   [plan_modify]
  │         │
  │         ├─ [plan_reward] → scores per (subtask, agent)
  │         │
  │         ├─ score ≥ 0.625   → assign agent directly       [SOLVABILITY]
  │         ├─ score in mid    → find similar repr → rewrite  [SOLVABILITY + COMPLETENESS]
  │         └─ score < 0.125   → expand via plan_in_detail    [SOLVABILITY + NON-REDUNDANCY]
  │
  ├─ [plan_execution] (in dependency order)
  │         │
  │         ├─ dep_detect_prompt: dependency sufficiency     [COMPLETENESS]
  │         ├─ get_response(agent, subtask, history)
  │         └─ collect responses with token/time metadata
  │
  └─ [evaluate] ──► yes/no verdict vs ground truth
            │
            └─ scores feed back to representations()        [FEEDBACK LOOP]
```

---

## 8. Design Principle Cross-Reference

| Mechanism | Module | Solvability | Completeness | Non-Redundancy |
|---|---|:---:|:---:|:---:|
| MLP reward scoring | `planner.py`, `MLP.py` | ✓ | | |
| High-score threshold assignment | `planner.py` | ✓ | | |
| Cosine-similarity fallback + rewrite | `planner.py`, `utils.py` | ✓ | ✓ | |
| `plan_in_detail` expansion | `planner.py`, `prompt.py` | ✓ | | ✓ |
| `replan_prompt` | `prompt.py` | ✓ | | |
| Structural `dep` field in plan | `prompt.py`, `get_response.py` | | ✓ | |
| `plan_detector_prompt` | `prompt.py` | | ✓ | ✓ |
| `dep_detect_prompt` runtime check | `prompt.py`, `get_response.py` | | ✓ | |
| `redescribe_subtask_prompt` | `prompt.py` | ✓ | ✓ | |
| `meta_agent_prompt` (noun/number instruction) | `prompt.py` | | ✓ | |
| Representation deduplication | `representations.py` | ✓ | | ✓ |
| Description paraphrase variants | `agents_descriptions.py` | ✓ | | |
| `scorer_prompt` (Correctness/Relevance/Completeness) | `prompt.py` | | ✓ | |
| Feedback → representation update | `representations.py`, `pipeline.py` | ✓ | | ✓ |
| `evaluate_prompt` (CompareGPT) | `evaluate.py`, `prompt.py` | ✓ | | |

---

## 9. Aspects Not Covered Previously — Reusable Architectural Patterns

This section documents mechanisms from the codebase that were not covered in the initial sections but are architecturally significant for anyone building planners of similar structure.

---

### 9.1 Meta-Agent / Executor Separation — The Fundamental Architectural Split

The most reusable insight in AOP is the **hard boundary between planning and execution**. The system has two entirely distinct roles:

| Concern | Component | Responsibility |
|---|---|---|
| **Planning** | `planner_gpt`, `plan_modify()` | What tasks to do, in what order, allocated to whom |
| **Execution** | `get_response()`, `plan_execution()` | How to do each task using the right tool |

The planner never executes. The executors never plan. This separation means either layer can be swapped independently (e.g., replacing GPT-4o planning with a smaller fine-tuned model, or swapping `math_agent` to a different LLM). In contrast, Chain-of-Thought collapses both layers into a single model's autoregressive generation.

**Reuse pattern:** Any multi-agent system should enforce this boundary. The plan is a **contract** (a JSON structure) between the planner and executors. The schema:

```json
{"task": "...", "id": 2, "name": "math_agent", "dep": [1], "reason": "..."}
```

is the interface. Planners and executors agree on this schema, not on each other's internals.

---

### 9.2 DAG-Based Task Decomposition vs Linear Chain

The `dep` field in every sub-task turns the plan from a linear list into a **Directed Acyclic Graph (DAG)**. This is architecturally critical and not highlighted in the original sections.

```
subtask 1 (search)──────► subtask 3 (math)
                                     ▲
subtask 2 (search)──────────────────┘
```

- Sub-tasks with `dep: []` have no dependencies and could in principle execute **in parallel**.
- `plan_execution()` supports this: when `plan[i]` is itself a `list`, it dispatches a group of parallel sub-tasks and collects all responses before proceeding.

```python
# get_response.py – parallel slot detection
if type(plan[i]) == list:
    # parallel group: multiple subtasks execute with the same history
    for j in range(len(plan[i])):
        agent_output = get_response(agent_name, task, ...)
        history[-1].append(agent_output['response'])
```

**Reuse pattern:** When building a planner, store sub-task inter-dependencies explicitly. This enables parallel dispatch, better history scoping (a sub-task only needs its declared parents' outputs, not the full history), and clearer auditability.

---

### 9.3 Three History Provision Strategies (`dep` parameter)

`plan_execution()` supports three strategies for deciding what history to give each agent, controlled by the `dep` parameter:

| Strategy | Value | Behaviour | Use Case |
|---|---|---|---|
| **Full history** | `'all'` | Every prior response is included regardless of declared dependencies | Simpler tasks; maximum context |
| **Declared deps only** | `'dep'` | Only the direct parent sub-tasks' responses are included | Clean separation; reduces noise |
| **Detect + augment** | `'detect'` | Declared deps provided; then `dep_detect_prompt` is used to check sufficiency and scan full history for any missing information | Complex, non-obvious information flows |

```python
# get_response.py
elif dep == 'dep':
    history_provide = '\n'.join(... [history[temp-1] for temp in plan[i]['dep']] ...)
elif dep == 'detect':
    # dep_detect_prompt decides whether to pull from full history or flag missing info
```

**Reuse pattern:** This three-tier strategy is directly portable. Start with `'all'` for prototyping, move to `'dep'` for scalability, and add `'detect'` when the dependency graph may be incomplete or the user query contains implicit information requirements not captured in the plan.

---

### 9.4 Summarization Agent — Final Response Synthesis

After all sub-tasks execute, a dedicated **summarization agent** synthesises all responses into a single coherent final answer. This is a separate LLM call using `summarization_agent_prompt`:

```python
# get_response.py – plan_execution()
extract_plan     = [...]  # list of executed sub-task descriptions
extract_responses = [...]  # list of agent responses
prompt = summarization_agent_prompt % (query, extract_plan, extract_responses)
res    = agent(prompt)
final_answer = res['data']['response']['choices'][0]['message']['content']
```

**Why this matters:** Individual agent outputs are task-scoped (e.g., "1.4 billion" for a population sub-task). The summarization agent is responsible for integration—combining intermediate results into a natural-language answer that directly addresses the original user query. Without this layer, the system would return a list of sub-answers rather than a final answer.

**Reuse pattern:** Always include a synthesis step separate from sub-task execution. The synthesiser should receive both the sub-task descriptions _and_ their responses (not just responses) so it can contextualise each answer.

---

### 9.5 Majority Voting for Uncertain Tasks (`plan_execution_multi_math`)

For math tasks where no single model has high similarity to the representation library, AOP implements **majority voting across multiple model variants** (GPT-3.5, GPT-4o, Qwen, Llama):

```python
# get_response.py – plan_execution_multi_math()
if max(sim) >= math_threshold:
    model_name = model_names[sim.index(max(sim))]
    agent_output = get_response_multi_math(...)   # confident: use best model directly
else:
    # uncertain: query all four models
    gpt_3_5_output = get_response_multi_math(agent_name, task, ..., 'gpt_3_5')
    gpt_4o_output  = get_response_multi_math(agent_name, task, ..., 'gpt_4o')
    qwen_output    = get_response_multi_math(agent_name, task, ..., 'qwen')
    llama_output   = get_response_multi_math(agent_name, task, ..., 'llama')
    prompt_output  = majority_vote_prompt % (task, gpt_3_5_output, gpt_4o_output, ...)
    # LLM selects the best response and optionally a set of supporting agents
```

After majority vote, the winning model's task is appended to that **model's representation library**, making the routing more accurate for future similar tasks:

```python
if 2 in best_num:
    gpt_4o_rep.append(task)   # update per-model rep library
```

**Reuse pattern:** When a single agent's capability is uncertain for a task type, ensemble over multiple backends and use an LLM judge to select the best. The judge prompt (`majority_vote_prompt`) should output not just the best candidate but a list of "supporting agents" (models that agree) to enable confidence estimation.

---

### 9.6 Deterministic Planning via Temperature = 0.0

All `planner_gpt` calls use `"temperature": 0.0`:

```python
# planner.py – planner_gpt.plan()
data = {
    "model": model,
    "messages": [...],
    "n": 1,
    "temperature": 0.0      # deterministic output
}
```

This is a deliberate design choice. Planning is a **structured, reproducible output task** (JSON). Stochastic variation would corrupt the JSON schema or introduce arbitrary agent assignments. Execution agents (math, code) also use temperature 0.0 for reliable, auditable outputs.

**Reuse pattern:** Use temperature 0.0 for any planner or JSON-emitting component. Reserve non-zero temperature for creative or generative tasks only.

---

### 9.7 Retry + JSON Validation Guard

Because the planner's output must be valid structured JSON, a validation loop with up to 5–10 retries guards every API call:

```python
# pipeline.py
for j in range(5):          # up to 5 retries
    res = planner.plan(query)
    if isinstance(res.get('data'), dict):
        if is_valid_json(res['data']['response']['choices'][0]['message']['content']):
            plan = json.loads(...)
            break
if plan == None:
    # log API error, skip
```

`is_valid_json()` from `utils.py` wraps `json.loads()` in a try/except to return a boolean without raising:

```python
def is_valid_json(variable):
    try:
        json.loads(variable)
    except ValueError:
        return False
    return True
```

**Reuse pattern:** Any LLM call that must produce structured output (JSON, XML, code) requires a validation + retry loop. Do not assume the LLM will always produce valid structure on the first attempt.

---

### 9.8 Top-2 Candidate Agent Pre-selection (`name_1`, `name_2`)

The initial plan produced by the meta-agent includes **two ranked candidate agents** per sub-task (`name_1`, `name_2`), not just one. The reward model then independently confirms or overrides this ranking:

```python
# planner.py – plan_modify()
name1 = plan[i]['name_1']
name2 = plan[i]['name_2']
score1 = plan_score[i][name1]
score2 = plan_score[i][name2]
```

This is a **two-stage selection** architecture:

1. **Stage 1 (LLM nomination):** Meta-agent nominates its top-2 agents with reasoning.
2. **Stage 2 (MLP arbitration):** Reward model objectively scores all agents and may promote a different agent.

This prevents the LLM from defaulting to familiar agent names and ensures capability-grounded allocation.

**Reuse pattern:** When building planners, have the LLM propose candidates and use a separate scoring mechanism (embeddings, fine-tuned classifier, rule-based) to arbitrate. Never trust a single LLM call for agent assignment without an independent check.

---

### 9.9 Per-Response Token and Latency Telemetry

Every agent output dictionary includes cost and latency metadata:

```python
# get_response.py – all agent branches
ans = {
    "task": subtask,
    "agent": agent_name,
    "response": rewrite_answer,
    "prompt_tokens": original_answer_prompt_tokens + rewrite_answer_prompt_tokens,
    "completion_tokens": original_answer_completion_tokens + rewrite_answer_completion_tokens,
    "time": end_time - start_time
}
```

This telemetry is collected at every sub-task execution and is available in `subtasks_response` for the entire plan. It enables:
- Cost analysis per agent type or task category
- Latency profiling to identify bottlenecks
- Informing future model selection (e.g., preferring faster models for simple tasks)

**Reuse pattern:** Always instrument agent calls with token counts and wall-clock time. This data becomes training signal for future routing and capacity planning.

---

### 9.10 Scoring as Training Signal (`level_score` + `score_map`)

The `level_score()` function converts the three-dimensional LLM-judge score into a single integer label that directly feeds reward model training:

```python
# utils.py
score_map = {
    (2, 2, 2): 8,
    (2, 1, 2): 7,
    (2, 2, 1): 6,
    (2, 1, 1): 5,
    (1, 2, 2): 4,
    (1, 1, 2): 3,
    (1, 2, 1): 2,
    (1, 1, 1): 1,
}
def level_score(correctness, relevance, completeness):
    return score_map.get((correctness, relevance, completeness), 0)
```

The ordering prioritises **correctness first, then completeness, then relevance** — a valid prioritisation for factual question-answering tasks. The integer label is then used as the `y` value in reward model training (normalised by /10).

**Reuse pattern:** Design your scoring function to encode domain priorities in the label ordering, not just simple averaging. For other domains (creative tasks, code generation), the priority ordering of (correctness, relevance, completeness) would change.

---

## 10. AOP vs Chain-of-Thought: Principled Distinctions

This section explicitly contrasts AOP with Chain-of-Thought (CoT) frameworks—the most widely used alternative planning/reasoning paradigm.

### 10.1 Conceptual Model

| Dimension | Chain-of-Thought (CoT) | Agent-Oriented Planning (AOP) |
|---|---|---|
| **Architecture** | Single model with extended reasoning | Meta-agent + specialised executor agents |
| **Decomposition** | Implicit in the reasoning trace | Explicit up-front plan (JSON DAG) |
| **Agent allocation** | None — same model does everything | Reward-model-grounded capability matching |
| **Tool access** | Optional tool-augmented reasoning | First-class: search, code execution, etc. |
| **Execution order** | Strictly sequential reasoning tokens | DAG-ordered; parallelism possible |
| **Context growth** | Linear — full trace stays in context | Scoped — each agent only sees its deps |
| **Intermediate evaluation** | None — single final answer scored | Per-subtask scoring; rewards training signal |
| **Replanning** | Not possible mid-trace | Explicit; triggered per-subtask if needed |
| **Specialisation** | Generalised — one model for all tasks | Specialised — best agent per task type |
| **Interpretability** | Reasoning hidden inside tokens | Plan is an explicit, human-readable structure |

### 10.2 Planning is Separate from Reasoning

In CoT, "planning" is a byproduct of the model's autoregressive generation — the model both decides what to do and does it in the same forward pass. There is no explicit plan that can be validated, modified, or rerouted before execution.

In AOP:
1. **Planning phase** (planner.py): The meta-agent produces a complete plan. This plan is validated, modified by the reward model, and potentially replanned — all _before_ any task is executed.
2. **Execution phase** (get_response.py): Specialised agents execute tasks in dependency order, with scoped history. Execution failures can trigger re-planning of individual sub-tasks without invalidating the entire plan.

This separation means **planning quality is measurable independently of execution quality**, which is impossible in CoT.

### 10.3 Context Scoping vs Prompt Stuffing

**CoT:** The full reasoning trace — including all intermediate steps — grows the prompt for subsequent reasoning. By the final answer, the model is processing an ever-longer prompt, increasing cost and risk of attention dilution.

**AOP:** Each agent receives only:
- Its assigned sub-task
- The outputs of its declared parent sub-tasks (in `dep` mode)
- The original user query

Context is **surgically scoped**. An agent solving sub-task 4 is not burdened with the raw reasoning from sub-tasks 1–3, only their summarised responses. This is enforced by the three history strategies in `plan_execution()`.

### 10.4 Specialisation vs Generalisation

CoT is a generalisation mechanism — it improves performance by giving a general LLM more "room to think." AOP is a **specialisation mechanism** — it routes tasks to agents whose training or capabilities are best suited to that task type. The reward model (`SimilarityMLP`) explicitly encodes this capability-task alignment.

The practical effect is visible in agent prompt design:

```
# code_agent_prompt – specialised for computational precision
"You are a code agent. You can be used for: 1) computing large numbers, fractions..."

# math_agent_prompt – specialised for step-by-step reasoning
"You are a math agent. You can answer math questions by reasoning step-by-step..."
```

A CoT prompt has no such specialisation; it relies on the model to self-select an appropriate reasoning strategy.

### 10.5 Evaluation and Self-Improvement

**CoT:** Evaluated end-to-end; a wrong intermediate step that leads to a correct final answer is not caught or corrected.

**AOP:** Each sub-task response is scored independently (correctness, relevance, completeness). This allows:
- Identification of the specific sub-task that failed (not just the final answer)
- Per-sub-task retry with a different agent
- Scored data to improve the reward model over time (closed training loop)

### 10.6 When to Prefer CoT vs AOP

| Condition | Prefer |
|---|---|
| Single homogeneous reasoning domain (pure math proof) | CoT |
| Query requires heterogeneous capabilities (search + compute + reasoning) | AOP |
| Low query volume; no need for routing infrastructure | CoT |
| High query volume; cost-efficiency via specialised agents | AOP |
| Opaque debugging is acceptable | CoT |
| Auditable, step-by-step execution trace required | AOP |
| No external tools needed | CoT |
| Real-world data access required (search, code execution) | AOP |

---

## 11. Reusable Patterns Checklist for Building Similar Planners

The following table summarises every architectural pattern from AOP that can be directly re-applied:

| Pattern | Where in AOP | Portability |
|---|---|---|
| Separate meta-agent and executor agents | `planner.py` vs `get_response.py` | Universal |
| JSON schema as planner-executor contract | `meta_agent_prompt`, `planner.py` | Universal |
| Explicit dependency DAG (`dep` field) | Plan schema | Universal |
| Three-tier history provision (all/dep/detect) | `plan_execution()` | Universal |
| Retry + JSON validation guard | `pipeline.py`, `is_valid_json()` | Universal |
| Temperature 0.0 for structured output | All `planner_gpt` / `agent()` calls | Universal |
| Top-2 candidate nomination + independent scoring | `plan_modify()` + `plan_reward()` | Universal |
| Reward MLP for capability matching | `MLP.py`, `SimilarityMLP` | Requires labelled execution data |
| Cosine-similarity fallback + task rewrite | `plan_modify()`, `representations.py` | Requires embedding model |
| Non-redundant representation library per agent | `representations.py` | Requires execution history |
| Summarization agent for final synthesis | `summarization_agent_prompt` | Universal |
| Majority voting for uncertain tasks | `plan_execution_multi_math()` | When multiple backends available |
| Per-response token + latency telemetry | `get_response()` | Universal |
| Composite score map for training signal | `level_score()`, `score_map` | Adapt priorities per domain |
| 10× description paraphrase for training | `agents_descriptions.py` | When training reward models |
| LLM-as-judge for completeness + redundancy | `plan_detector_prompt` | Universal |

---

## 12. Sample Prompt Walkthrough — End-to-End Trace

This section follows a single, concrete query from raw user input to final evaluated answer, annotating every module invocation and flagging each architectural decision point (`DP-N`) as it occurs.

---

### 12.1 Sample Query and Expected Agent Map

> **Query:** *"What is the current GDP per capita of the United States, and if a family of 4 earns 5 times that amount annually, how much income tax would they owe at a 35% flat rate?"*

This query deliberately spans three agent capability domains:

| Sub-task | Expected Agent | Reason |
|---|---|---|
| Retrieve GDP per capita | `search_agent` | Live factual data — Bing API required |
| Multiply GDP per capita by 5 | `math_agent` | Step-by-step arithmetic on a retrieved number |
| Apply 35% tax rate via computation | `code_agent` | Precise percentage multiplication on a large decimal |

The two-level dependency chain (`search → math → code`) exercises the full plan-modification and plan-execution pipelines.

---

### 12.2 Stage 1 — Initial Plan Generation

**Modules invoked:** `pipeline.py` → `planner_gpt.plan()` in [planner.py](planner.py) using `planner_prompt` / `meta_agent_prompt` from [prompt.py](prompt.py).

**What happens:**

1. `pipeline.py` calls `planner.plan(query)`, which dispatches the raw query to GPT-4o with `meta_agent_prompt` as the system prompt.
2. GPT-4o is instructed to produce a JSON array where each element carries `task`, `id`, `name_1`, `name_2`, `dep`, and `reason` fields.
3. The structural instruction in `meta_agent_prompt` ensures all nouns and numbers (`5 times`, `35%`, `family of 4`) appear verbatim in at least one sub-task.

**Raw output from `planner_gpt.plan()`:**

```json
[
  {
    "task": "Find the current GDP per capita of the United States.",
    "id": 1, "name_1": "search_agent", "name_2": "commonsense_agent",
    "dep": [], "reason": "Factual up-to-date data requires a web search."
  },
  {
    "task": "Calculate 5 times the GDP per capita of the United States to determine the family's annual income.",
    "id": 2, "name_1": "math_agent", "name_2": "code_agent",
    "dep": [1], "reason": "A simple multiplication of the retrieved number."
  },
  {
    "task": "Calculate 35% of the family's annual income to determine the income tax owed by a family of 4.",
    "id": 3, "name_1": "code_agent", "name_2": "math_agent",
    "dep": [2], "reason": "Precise percentage computation on a large decimal."
  }
]
```

> **DP-1 — Temperature = 0.0 ([planner.py](planner.py))**
> `planner_gpt.plan()` sends `"temperature": 0.0` in every API request. Planning produces structured JSON; any stochastic variation risks corrupting field names, breaking the DAG's `dep` pointers, or introducing arbitrary agent assignments that bypass the reward model. Deterministic output is mandatory at this stage.

> **DP-2 — JSON Validation + Retry Guard ([pipeline.py](pipeline.py) + [utils.py](utils.py))**
> `is_valid_json()` wraps `json.loads()` in a try/except. `pipeline.py` wraps the plan call in `for j in range(5)` — if the LLM returns truncated or malformed JSON, the loop retries automatically. The pipeline does not advance to `plan_modify()` until a parse-clean plan is confirmed.

---

### 12.3 Stage 2 — Plan Modification and Key Decision Cascade

**Modules invoked:** `plan_modify()` in [planner.py](planner.py) → `plan_reward()` → `SimilarityMLP` in [MLP.py](MLP.py) → `semb()` in [utils.py](utils.py) / [embedding_model.py](embedding_model.py) → `representations()` in [reward_model/representations.py](reward_model/representations.py) → `redescribe_subtask_prompt` / `plan_in_detail_prompt` in [prompt.py](prompt.py).

`plan_modify()` processes every sub-task through the same four-tiered cascade. The outcomes for each sub-task in the sample query follow.

---

#### Sub-task 1 — "Find the current GDP per capita of the United States."

**MLP Scoring step (`plan_reward()` in [planner.py](planner.py)):**

`semb()` encodes the sub-task text into a 384-d L2-normalised vector. The canonical description of each agent (index `[0]` from [reward_model/agents_descriptions.py](reward_model/agents_descriptions.py)) is encoded separately. The two 384-d vectors are concatenated into a 768-d input for `SimilarityMLP`:

```
semb("Find the current GDP per capita of the United States.")  →  R^384
semb(search_agent_descriptions[0])                             →  R^384
                               concat                          →  R^768
                        SimilarityMLP.forward()                →  score ∈ (0, 1)
```

Representative scores across all four agents:

| Agent | MLP Score |
|---|---|
| `search_agent` | 0.81 |
| `commonsense_agent` | 0.14 |
| `math_agent` | 0.09 |
| `code_agent` | 0.07 |

> **DP-3 — MLP Threshold Gate: Direct Assignment ([planner.py](planner.py), [MLP.py](MLP.py))**
> ```python
> if scores[0] >= threshold_up:   # 0.81 ≥ 0.625 → True
>     plan[0]['agent'] = names[0]  # assign 'search_agent' immediately
> ```
> `name_1 = 'search_agent'` is the LLM's top nominee **and** its MLP score clears `threshold_up = 0.625`. The two-stage selection (LLM nomination → MLP arbitration) converges in one step. No fallback is needed.

---

#### Sub-task 2 — "Calculate 5 times the GDP per capita…"

Representative MLP scores:

| Agent | MLP Score |
|---|---|
| `math_agent` | 0.71 |
| `code_agent` | 0.68 |
| `search_agent` | 0.11 |
| `commonsense_agent` | 0.08 |

> **DP-3 (again) — Direct Assignment**
> `name_1 = 'math_agent'`, `score = 0.71 ≥ 0.625` → assigned directly. Although `code_agent`'s score (0.68) also exceeds `threshold_up`, the LLM's first nominee already passes the gate, so the cascade terminates. The independent MLP score *confirms* the LLM's intuition; it does not override it.

---

#### Sub-task 3 — "Calculate 35% of the family's annual income…"

Assume the reward model cannot clearly separate agents (ambiguous phrasing):

| Agent | MLP Score |
|---|---|
| `code_agent` | 0.58 |
| `math_agent` | 0.55 |
| `search_agent` | 0.12 |
| `commonsense_agent` | 0.10 |

Both top agents fall in the ambiguous band (`threshold_down=0.125` ≤ score < `threshold_up=0.625`). This triggers the cosine-similarity fallback.

> **DP-4 — Cosine-Similarity Fallback ([planner.py](planner.py) + [reward_model/representations.py](reward_model/representations.py))**
> ```python
> task_embd = semb(plan[2]['task'], model, tokenizer)
> cos_code = F.cosine_similarity(task_embd, torch.stack(code_rep_embd))  # max = 0.83
> cos_math = F.cosine_similarity(task_embd, torch.stack(math_rep_embd))  # max = 0.76
> ```
> `cos_code` (0.83) > `threshold_similar = 0.7` and beats `cos_math` → `code_agent` selected. The representation library `code_rep_embd` was built by `representations()` in [reward_model/representations.py](reward_model/representations.py) from historically high-scoring `code_agent` sub-tasks, deduplicated by cosine similarity so that the library spans diverse capability evidence rather than near-duplicate entries.

> **DP-5 — Task Rewriting to Proven Solvable Form ([prompt.py](prompt.py), [planner.py](planner.py))**
> The most similar known `code_agent` task is retrieved from `code_rep`:
> > *"Compute the tax amount by multiplying the income by the applicable tax rate in Python."*
>
> `redescribe_subtask_prompt` instructs the LLM to rewrite the current sub-task in the style of this proven example while preserving key information (`35%`, `family's annual income`, `income tax`):
> > *"Compute the income tax owed by multiplying the family's annual income by 0.35 in Python."*
>
> The rewritten task is stored in-place: `plan[2]['task'] = rewrite_task`. The phrasing now closely matches an entry in the `code_agent` representation library, eliminating ambiguity about agent assignment for downstream execution.

**If no cosine match had been found** (`max cosine < 0.7` for all agents), `plan_modify()` would instead call `plan_in_detail_prompt` to instruct the LLM to break sub-task 3 into two or more finer-grained sub-tasks — each of which must avoid duplicating the existing plan (the non-redundancy constraint is embedded directly in that prompt template).

**Modified plan after `plan_modify()`:**

```json
[
  {"id": 1, "agent": "search_agent",
   "task": "Find the current GDP per capita of the United States.", "dep": []},
  {"id": 2, "agent": "math_agent",
   "task": "Calculate 5 times the GDP per capita of the United States to determine the family's annual income.", "dep": [1]},
  {"id": 3, "agent": "code_agent",
   "task": "Compute the income tax owed by multiplying the family's annual income by 0.35 in Python.", "dep": [2]}
]
```

---

### 12.4 Stage 3 — Plan Execution

**Modules invoked:** `plan_execution()` in [get_response.py](get_response.py) → per-agent `get_response()` branches → `BingSearchAPI` in [search.py](search.py) → `subprocess` (code sandbox).

Sub-tasks are dispatched in dependency order: 1 → 2 → 3.

---

#### Sub-task 1 — search_agent

`get_response('search_agent', task, query, history=None)` is called. Inside [search.py](search.py):

1. `BingSearchAPI.search()` issues a GET request to the Bing endpoint, extracting the top-10 `snippet` strings from the JSON response.
2. `rewrite_search_agent_prompt % (subtask, snippets)` is sent to GPT-4o to distil the raw snippets into a single concise answer, preventing noisy verbatim output from polluting the history fed to sub-task 2.

**Response appended to history:** `"The GDP per capita of the United States is approximately $76,330 (2023 estimate)."`

---

#### Sub-task 2 — math_agent (dep: [1])

> **DP-6 — Dependency History Provision Strategy ([get_response.py](get_response.py), [prompt.py](prompt.py))**
> Three strategies (controlled by the `dep` parameter) determine which history is injected:
> - `'all'` — full history regardless of declared deps
> - `'dep'` — only declared parent responses (sub-task 1's answer in this case)
> - `'detect'` — injects declared deps, then calls `dep_detect_prompt` to ask the LLM: *"Is the dependency information sufficient? If not, scan all historical data for missing information."*
>
> Under `'detect'` mode the check returns `***Yes***` (sub-task 1's response contains the exact number needed), so no supplemental history scan is triggered.

History injected: `"The answer to 'Find the current GDP per capita…' is: $76,330."`

`get_response('math_agent', task, query, history)`:
1. GPT-4o receives `math_agent_prompt % (query, subtask, history)` and reasons: `5 × $76,330 = $381,650`.
2. `rewrite_math_agent_prompt` converts the LaTeX-boxed answer (`\boxed{381650}`) into a natural-language sentence that downstream agents can parse cleanly.

**Response appended to history:** `"The family's annual income is $381,650."`

---

#### Sub-task 3 — code_agent (dep: [2])

> **DP-7 — Sandboxed Code Execution with Timeout ([get_response.py](get_response.py))**
> ```python
> result = subprocess.run(
>     [sys.executable, "-c", code],
>     capture_output=True, text=True, timeout=10
> )
> ```
> The generated Python code runs in an isolated child process with a hard 10-second wall-clock timeout. Only stdout is captured; no filesystem or network access is available to the code snippet. This provides safety isolation: malformed or infinite-looping code cannot affect the parent process.

The `code_agent` generates and executes:

```python
income = 381650
tax_rate = 0.35
tax_owed = income * tax_rate
print(f"The income tax owed is ${tax_owed:,.2f}")
```

Stdout: `The income tax owed is $133,577.50`

Structured response object stored in `subtasks_response`:
```python
{
    "task":               "Compute the income tax owed by multiplying the family's annual income by 0.35 in Python.",
    "agent":              "code_agent",
    "response":           "The income tax owed is $133,577.50",
    "prompt_tokens":      312,
    "completion_tokens":  89,
    "time":               2.4   # seconds — telemetry always captured
}
```

---

### 12.5 Stage 4 — Final Synthesis

**Modules invoked:** `summarization_agent_prompt` in [prompt.py](prompt.py) → `agent()` in [planner.py](planner.py).

After all sub-tasks complete, `plan_execution()` calls the summarization agent:

```python
prompt = summarization_agent_prompt % (
    query,
    [s['task']     for s in subtasks_response],
    [s['response'] for s in subtasks_response]
)
final_answer = agent(prompt)['data']['response']['choices'][0]['message']['content']
```

The synthesiser receives both the **sub-task descriptions** and their **responses** — not responses alone. This allows it to contextualise numbers (e.g., `$133,577.50` is the *tax owed*, not the income) and produce a coherent answer:

> *"The current GDP per capita of the United States is approximately $76,330. For a family of 4 earning 5 times this amount ($381,650 annually), the income tax owed at a 35% flat rate would be $133,577.50."*

---

### 12.6 Stage 5 — Scoring and Feedback Loop

**Modules invoked:** `scorer_prompt` in [prompt.py](prompt.py) → `level_score()` / `score_map` in [utils.py](utils.py) → `representations()` in [reward_model/representations.py](reward_model/representations.py).

> **DP-8 — Multi-Dimensional Post-Execution Scoring ([prompt.py](prompt.py), [utils.py](utils.py))**
> Each agent response is evaluated by an LLM judge (via `scorer_prompt`) on three independent axes:
>
> | Dimension | Scale | Definition |
> |---|---|---|
> | Correctness | 0–2 | Factual accuracy of the answer |
> | Relevance | 0–2 | Whether the answer addresses the assigned sub-task |
> | Completeness | 0–2 | Whether all parts of the sub-task are covered |
>
> `level_score()` in [utils.py](utils.py) maps the `(correctness, relevance, completeness)` triple to a single integer score via `score_map`, encoding domain priorities (correctness weighted first):
>
> | Sub-task | Correctness | Relevance | Completeness | `level_score()` |
> |---|---|---|---|---|
> | 1 — search_agent | 2 | 2 | 2 | 8 |
> | 2 — math_agent | 2 | 2 | 2 | 8 |
> | 3 — code_agent | 2 | 2 | 2 | 8 |

> **DP-9 — Representation Library Update ([reward_model/representations.py](reward_model/representations.py), [pipeline.py](pipeline.py))**
> Sub-tasks with a score ≥ threshold (normalised: `score / 10 ≥ 0.7` by default) are appended to the respective agent's representation library:
> - `"Find the current GDP per capita of the United States."` → `search_rep`
> - `"Calculate 5 times the GDP per capita of the United States…"` → `math_rep`
> - `"Compute the income tax owed by multiplying the family's annual income by 0.35 in Python."` → `code_rep`
>
> Before appending, `agent_rep()` in [reward_model/representations.py](reward_model/representations.py) runs a cosine-similarity deduplication pass (threshold 0.7–0.9) to ensure the library does not accumulate near-duplicate entries.
>
> **This closes the feedback loop**: the next time a structurally similar query arrives, the `code_agent` representation library already contains evidence of solvability for "compute tax by multiplying income by a rate". `plan_modify()` will then score this sub-task above `threshold_up=0.625` directly, bypassing the cosine-similarity fallback path (DP-4 / DP-5) entirely.

---

### 12.7 Stage 6 — Final Evaluation

**Modules invoked:** `evaluate_prompt` in [prompt.py](prompt.py) via [evaluate.py](evaluate.py).

`evaluate_prompt` presents the final synthesised answer alongside the ground-truth answer to GPT-4o acting as a binary CompareGPT judge:

```
"A correct prediction includes the ground-truth answer. You must answer 'no' if there
are any specific details in the ground-truth answer that are not mentioned in the prediction."
```

Verdict: `yes` → the pipeline records a correct prediction and advances to the next query in the dataset.

A `no` verdict would surface to the pipeline as a plan-level failure. The query could be retried or flagged for reward-model retraining with the failed sub-task as a negative training example.

---

### 12.8 Decision Point Summary

| # | Decision Point | Key Logic | Module / Function | File(s) |
|---|---|---|---|---|
| DP-1 | Deterministic plan output | `"temperature": 0.0` in all planner API calls | `planner_gpt.plan()` | [planner.py](planner.py) |
| DP-2 | JSON validation + retry | `is_valid_json()` + `for j in range(5)` loop | `is_valid_json()`, pipeline loop | [utils.py](utils.py), [pipeline.py](pipeline.py) |
| DP-3 | MLP threshold gate — direct assignment | `score ≥ threshold_up (0.625)` → assign `name_1` or best scorer | `plan_modify()`, `plan_reward()` | [planner.py](planner.py), [MLP.py](MLP.py) |
| DP-4 | Cosine-similarity fallback | `0.125 ≤ score < 0.625` → `F.cosine_similarity` vs rep library; match ≥ 0.7 | `plan_modify()` | [planner.py](planner.py), [representations.py](reward_model/representations.py), [utils.py](utils.py) |
| DP-5 | Task rewrite to proven form | Matched rep task + `redescribe_subtask_prompt` | `agent()` + prompt | [planner.py](planner.py), [prompt.py](prompt.py) |
| DP-6 | Dependency history strategy | `dep='all'/'dep'/'detect'`; `dep_detect_prompt` sufficiency check | `plan_execution()` | [get_response.py](get_response.py), [prompt.py](prompt.py) |
| DP-7 | Sandboxed code execution | `subprocess.run(..., timeout=10)` — isolated child process | `get_response()` code branch | [get_response.py](get_response.py) |
| DP-8 | Multi-dimensional post-execution scoring | `scorer_prompt` → `(C, R, Cp)` triple → `level_score()` → `score_map` | `level_score()` | [prompt.py](prompt.py), [utils.py](utils.py) |
| DP-9 | Representation library update | High-scoring tasks appended after cosine deduplication | `representations()`, `agent_rep()` | [reward_model/representations.py](reward_model/representations.py), [pipeline.py](pipeline.py) |

---

### 12.9 Full Flow Diagram for the Sample Query

```
Query: "What is the GDP per capita of the US, and calculate tax at 35%
        for a family of 4 earning 5× that amount?"
         │
         ▼
[DP-1] planner_gpt.plan()  ──  temperature=0.0  ──►  JSON plan (name_1, name_2, dep)
         │
[DP-2] is_valid_json()  ──  valid? ──► advance  │  invalid? retry (up to 5×)
         │
         ▼
plan_modify()  [for each sub-task i]:
  ┌──────────────────────────────────────────────────────────────────────────┐
  │  plan_reward()  →  semb(task) + semb(agent_desc)  →  SimilarityMLP      │
  │                                                                          │
  │  [DP-3]  score_i ≥ 0.625?                                               │
  │           ├─ YES  ──►  assign name_1 (or highest scorer)  ───────────┐  │
  │           └─ NO                                                       │  │
  │                any score ≥ 0.625?  ──►  assign that agent  ──────────┤  │
  │                └─ all scores < 0.125  ──►  replan_prompt  ───────────┤  │
  │                                                                       │  │
  │                0.125 ≤ max_score < 0.625  (ambiguous)                │  │
  │                [DP-4]  F.cosine_similarity vs rep library             │  │
  │                         ├─ match ≥ 0.7                                │  │
  │                         │    [DP-5]  redescribe_subtask_prompt        │  │
  │                         │           rewrite task in-place  ───────────┤  │
  │                         └─ no match                                   │  │
  │                              plan_in_detail_prompt                    │  │
  │                              (expand + no-duplicate constraint) ──────┘  │
  └──────────────────────────────────────────────────────────────────────────┘
         │
         ▼
plan_execution()  [dependency order: 1 → 2 → 3]:

  Sub-task 1 (search_agent)
    └─► BingSearchAPI → top-10 snippets → distil via LLM → "GDP per capita ≈ $76,330"

  Sub-task 2 (math_agent, dep:[1])
    [DP-6] inject dep history (dep / detect strategy)
    └─► math_agent_prompt → reason → rewrite_math_agent_prompt → "$381,650"

  Sub-task 3 (code_agent, dep:[2])
    [DP-6] inject dep history
    [DP-7] generate code → subprocess.run(timeout=10) → stdout "$133,577.50"
         │
         ▼
summarization_agent_prompt  ──►  coherent final answer blending all 3 responses
         │
         ▼
[DP-8]  scorer_prompt  ──►  (correctness, relevance, completeness)  ──►  level_score()
         │
[DP-9]  score ≥ threshold?
           ├─ YES  ──►  append to agent rep library (feedback loop closed)
           └─ NO   ──►  discard; optionally flag for retraining
         │
         ▼
evaluate_prompt (CompareGPT)  ──►  yes / no verdict  ──►  pipeline logs result
```

---

*Document generated from codebase: AOP — Agent-Oriented Planning in Multi-Agent Systems (ICLR 2025)*
