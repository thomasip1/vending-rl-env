# Workshop: Building an RL Environment for LLM Agents

In this workshop you'll implement the `step()` function of a vending machine RL environment. An LLM agent manages a vending machine — restocking items, setting prices, and serving customers over a 10-day episode.

## Setup

```bash
uv sync
```

Set your Tinker API key (create a `.env` file):
```bash
echo 'TINKER_API_KEY="your-api-key-here"' > .env
```

Get your key from the [Tinker dashboard](https://tinker.thinkingmachines.ai/).

## Your Task

Open `src/vending_rl_env/env.py` and implement the `step()` method in the `VendingEnv` class. The method docstring describes 7 sections to implement:

1. **Parse** the LLM response into a message + decision
2. **Handle parse failure** — return error feedback with a small negative reward
3. **Validate** the decision — reject invalid orders/prices
4. **Execute** — restock items, change prices, simulate customer purchases, update cash, deduct operating costs, advance day
5. **Calculate reward** — profit from sales + stockout penalty
6. **Check if done** — episode ends after 10 days
7. **Build next observation** — show the agent what happened and the new state

## Run Tests

```bash
uv run pytest tests/ -v
```

All tests should pass once `step()` is correctly implemented.

## Run Simulation

```bash
uv run --env-file .env main.py
```

This runs a 10-day simulation where an LLM agent manages the vending machine.

## Project Structure

```
src/vending_rl_env/
    env.py              # Everything lives here. step() is your TODO.
main.py                 # Simulation loop (create env → LLM action → step → repeat)
tests/
    test_step.py        # Tests to verify your implementation
solutions/
    step_solution.py    # Reference implementation (no peeking!)
```

## Key Concepts

| Concept | Description |
|---------|-------------|
| `Env` | Base class from Tinker framework — defines `initial_observation()` and `step()` |
| `StepResult` | Return type of `step()` — contains reward, episode_done, next observation |
| `Observation` | What the LLM sees — built from chat messages via the renderer |
| `Action` | Raw LLM output tokens |
| `VendingDecision` | Parsed agent decision: restock orders + price changes |

## Environment Constants

| Parameter | Value |
|-----------|-------|
| Slots | 5 |
| Slot capacity | 10 items |
| Episode length | 10 days |
| Starting cash | £100 |
| Daily operating cost | £5 |
| Stockout penalty | -1.0 per lost sale |

## Item Catalog

| Item | Cost | Base Demand | Reference Price |
|------|------|-------------|-----------------|
| Candy Bar | £0.25 | 8.0 | £1.00 |
| Chips | £0.50 | 7.0 | £1.50 |
| Soda | £0.75 | 9.0 | £2.00 |
| Water | £0.40 | 10.0 | £1.20 |
| Gum | £0.10 | 6.0 | £0.80 |
