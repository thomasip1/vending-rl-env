"""Run a vending machine simulation with an LLM agent.

Usage:
    uv run main.py
"""

import asyncio

import tinker
from tinker_cookbook import renderers
from tinker_cookbook.rl.types import StepResult
from tinker_cookbook.tokenizer_utils import get_tokenizer
from tinker_cookbook.utils.format_colorized import format_colorized

from vending_rl_env import VendingEnv

MODEL_NAME = "Qwen/Qwen3-4B-Instruct-2507"
RENDERER_NAME = "qwen3_instruct"


def print_colorized_prompt_response(
    obs: tinker.ModelInput, action_tokens: list[int], tokenizer
) -> None:
    """Print the prompt (yellow) and response (green) using format_colorized."""
    prompt_tokens = obs.to_ints()
    all_tokens = list(prompt_tokens) + list(action_tokens)
    weights = [0.0] * len(prompt_tokens) + [1.0] * len(action_tokens)
    print(format_colorized(all_tokens, weights, tokenizer))


async def run() -> None:
    service_client = tinker.ServiceClient()
    sampling_client = service_client.create_sampling_client(base_model=MODEL_NAME)
    tokenizer = get_tokenizer(MODEL_NAME)
    renderer = renderers.get_renderer(RENDERER_NAME, tokenizer=tokenizer)

    env = VendingEnv(renderer)
    obs, stop = await env.initial_observation()
    total_reward = 0.0

    print(f"Starting {env.total_steps}-day vending machine simulation...")
    print(f"Starting cash: £{env.state.cash_balance:.2f}")
    print()

    while True:
        result = await sampling_client.sample_async(
            prompt=obs,
            num_samples=1,
            sampling_params=tinker.SamplingParams(stop=stop, max_tokens=1024),
        )
        action = result.sequences[0].tokens

        print("=" * 80)
        print(f"Step: Day {env.state.day}")
        print("=" * 80)
        print_colorized_prompt_response(obs, action, tokenizer)
        print()

        step_result: StepResult = await env.step(action)
        total_reward += step_result.reward

        print(
            f"  -> reward={step_result.reward:.2f}, "
            f"cash=£{env.state.cash_balance:.2f}, "
            f"inventory={env.state.total_inventory}"
        )
        print()

        if step_result.episode_done:
            break

        obs = step_result.next_observation
        stop = step_result.next_stop_condition

    print("=" * 80)
    print(f"Episode complete! Total reward: {total_reward:.2f}")
    print(f"Final cash: £{env.state.cash_balance:.2f}")
    print(f"Total revenue: £{env.state.total_revenue:.2f}")
    print(f"Total costs: £{env.state.total_costs:.2f}")


if __name__ == "__main__":
    asyncio.run(run())
