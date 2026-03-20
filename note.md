# tau2-bench Notes

## Setup

Installed from https://github.com/sierra-research/tau2-bench on HPC (no docker, no GPU needed).

- Python 3.12 via `uv sync`
- pyaudio stub at `.venv/lib/python3.12/site-packages/pyaudio/__init__.py` (no portaudio on HPC)
- Installed voice extras minus pyaudio: `elevenlabs deepgram-sdk websockets jiwer pydub google-genai boto3 google-cloud-aiplatform google-auth`
- Installed knowledge extras: `rank-bm25 openai`

### Config changes (`src/tau2/config.py`)

Changed evaluator LLM defaults from GPT-4.1 to OpenRouter Qwen3-30B (to avoid needing OpenAI key):
```python
DEFAULT_LLM_NL_ASSERTIONS = "openrouter/qwen/qwen3-30b-a3b-instruct-2507"
DEFAULT_LLM_ENV_INTERFACE = "openrouter/qwen/qwen3-30b-a3b-instruct-2507"
DEFAULT_LLM_EVAL_USER_SIMULATOR = "openrouter/qwen/qwen3-30b-a3b-instruct-2507"
```

### API Keys (`.env`)
- `OPENROUTER_API_KEY` — for all LLM calls via OpenRouter
- `TINKER_API_KEY` — for fine-tuned model serving (not yet used)
- `OPENAI_API_KEY` and `ANTHROPIC_API_KEY` commented out to prevent LiteLLM from picking up bogus values

---

## Running Eval

### Basic command
```bash
cd /sfs/weka/scratch/ks8vf/exp/tau2-bench

# Full base split (114 tasks = 74 train + 40 test)
uv run tau2 run --domain retail \
  --agent-llm "openrouter/qwen/qwen3-30b-a3b-instruct-2507" \
  --user-llm "openrouter/qwen/qwen3-30b-a3b-instruct-2507"

# Train split only (74 tasks)
uv run tau2 run --domain retail --task-split-name train \
  --agent-llm "openrouter/qwen/qwen3-30b-a3b-instruct-2507" \
  --user-llm "openrouter/qwen/qwen3-30b-a3b-instruct-2507"

# Test split only (40 tasks)
uv run tau2 run --domain retail --task-split-name test \
  --agent-llm "openrouter/qwen/qwen3-30b-a3b-instruct-2507" \
  --user-llm "openrouter/qwen/qwen3-30b-a3b-instruct-2507"

# First N tasks from a split
uv run tau2 run --domain retail --task-split-name train --num-tasks 5 \
  --agent-llm "openrouter/qwen/qwen3-30b-a3b-instruct-2507" \
  --user-llm "openrouter/qwen/qwen3-30b-a3b-instruct-2507"
```

### Programmatic single-task script
```bash
python -u scripts/run_single_retail_task.py --task-id 0
python -u scripts/run_single_retail_task.py --task-id 0 --output results/task_0.json
```

---

## Task Splits

Defined in `data/tau2/domains/<domain>/split_tasks.json`. Train and test are fully disjoint.

| Domain  | Train | Test | Base (all) |
|---------|-------|------|------------|
| Retail  | 74    | 40   | 114        |
| Airline | 30    | 20   | 50         |
| Telecom | 74    | 40   | 114        |

Default `--task-split-name` is `base` (train + test). The base list has train IDs first, so `--num-tasks N` with small N always selects train tasks.

---

## Output Structure

```
data/simulations/<timestamp>_<domain>_<agent>_<user>/
  results.json              ← everything in one file
  tasks/
    task_<id>/
      sim_<uuid>/
        task.log            ← human-readable conversation transcript
        sim_status.json     ← marker file
        llm_debug/          ← raw LLM request/response JSONs
```

### results.json layout
```
{
  info: {agent_info, user_info, environment_info, seed, ...}
  tasks: [                         ← task definitions with eval criteria
    {id, user_scenario, evaluation_criteria: {
      actions: [{name, arguments}],   ← expected tool calls
      reward_basis: ["DB", "NL_ASSERTION"],
      nl_assertions, communicate_info, env_assertions
    }}
  ]
  simulations: [                    ← one per task×trial
    {
      id, task_id, duration, termination_reason,
      agent_cost, user_cost,
      reward_info: {
        reward: 1.0,                ← final score (product of components)
        db_check: {db_match, db_reward},
        action_checks: [{action, action_match, action_reward, tool_type}],
        nl_assertions: [{assertion, reward}],
        communicate_checks: [{query, reward}],
        reward_breakdown: {"DB": 1.0, "NL_ASSERTION": 1.0}
      },
      messages: [                   ← full trajectory
        {role:"assistant", content:"Hi!", tool_calls:null, turn_idx:0, timestamp, cost, usage},
        {role:"user", content:"I'd like to exchange...", turn_idx:1, ...},
        {role:"assistant", tool_calls:[{name:"find_user_id_by_name_zip", arguments:{...}}]},
        {role:"tool", content:"yusuf_rossi_9620", id:"..."},
        ...
      ]
    }
  ]
}
```

### Example trajectory (task 0, reward=1.0)

```
AGENT → USER   "Hi! How can I help you today?"
USER  → AGENT  "I'd like to exchange two items from order #W2378156..."
AGENT → ENV    find_user_id_by_name_zip("Yusuf", "Rossi", "19122")
ENV   → AGENT  "yusuf_rossi_9620"
AGENT → ENV    get_order_details("#W2378156")
ENV   → AGENT  {5 items, status: "delivered"}
AGENT → ENV    get_product_details("1656367028")   // keyboard variants
ENV   → AGENT  {20 variants, clicky+RGB+full unavailable}
AGENT → ENV    get_product_details("4896585277")   // thermostat variants
ENV   → AGENT  {9 variants, Google Assistant+black available}
AGENT → USER   "Options: keyboard clicky/no-backlight/full ($269.16),
                thermostat Google/black ($249.01). Refund $16.63. Confirm?"
USER  → AGENT  "Yes, proceed."
AGENT → ENV    exchange_delivered_order_items(items→new_items, payment)
ENV   → AGENT  {status: "exchange requested", diff: -$16.63}
AGENT → USER   "Exchange processed! Refund in 5-7 days."
USER  → AGENT  "Will I get tracking? Return deadline?"
AGENT → USER   "Yes tracking via email. 14 days to return."
USER  → [STOP] "Thanks! ###STOP###"
```

### Reward evaluation
- **reward = DB_match × Action_check × Communicate_check × NL_assertions**
- Which components apply depends on `reward_basis` field in the task
- If any component is 0, total reward is 0
- For task 0: reward_basis=["DB", "NL_ASSERTION"], both passed → reward=1.0

---

## Results (5-task base split, Qwen3-30B-Instruct via OpenRouter)

Run: `20260319_183308_retail_llm_agent_qwen3-30b-a3b-instruct-2507_user_simulator_qwen3-30b-a3b-instruct-2507`

Average Reward: **0.40** (Pass^1 = 0.400), tasks 0-4 (all train split)
