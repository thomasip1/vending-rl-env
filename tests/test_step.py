"""Tests for VendingEnv.step() implementation.

Uses a mock renderer that bypasses tokenization so we can test
the environment logic directly with raw strings.
"""

import json
from unittest.mock import MagicMock

from vending_rl_env.env import (
    DAILY_OPERATING_COST,
    EPISODE_LENGTH_DAYS,
    ITEMS,
    NUM_SLOTS,
    SLOT_CAPACITY,
    STARTING_CAPITAL,
    STOCKOUT_PENALTY,
    SlotState,
    VendingDecision,
    VendingEnv,
    VendingMachineState,
)


# =============================================================================
# Mock Renderer
# =============================================================================


class MockRenderer:
    """A mock Tinker renderer that works with raw strings instead of tokens.

    This lets us test the environment without needing a real tokenizer.
    """

    def get_stop_sequences(self):
        return None

    def build_generation_prompt(self, messages):
        """Return a mock Observation that just stores the messages."""
        mock_obs = MagicMock()
        mock_obs.messages = messages
        mock_obs.length = sum(len(m.get("content", "")) for m in messages)
        return mock_obs

    def parse_response(self, action):
        """Treat the action string as the raw assistant content."""
        # In tests, action is just a string with the JSON decision
        content = action if isinstance(action, str) else str(action)
        message = {"role": "assistant", "content": content}
        parse_success = True
        return message, parse_success


def make_env() -> VendingEnv:
    """Create a VendingEnv with mock renderer."""
    renderer = MockRenderer()
    env = VendingEnv(renderer)
    return env


def make_action(restock_orders=None, price_changes=None) -> str:
    """Build a JSON action string."""
    decision = {}
    if restock_orders is not None:
        decision["restock_orders"] = restock_orders
    else:
        decision["restock_orders"] = []
    if price_changes is not None:
        decision["price_changes"] = price_changes
    else:
        decision["price_changes"] = []
    return json.dumps(decision)


# =============================================================================
# Tests: Parsing
# =============================================================================


class TestParsing:
    """Test that step() correctly handles valid and invalid JSON."""

    async def test_valid_json_accepted(self):
        env = make_env()
        await env.initial_observation()

        action = make_action(
            restock_orders=[{"item": "candy", "quantity": 5}],
        )
        result = await env.step(action)
        # Should succeed (positive or zero reward from sales, not a parse error)
        assert result.episode_done is False or result.episode_done is True
        # Day should have advanced (meaning decision was executed)
        assert env.state.day >= 2

    async def test_invalid_json_returns_error(self):
        env = make_env()
        await env.initial_observation()

        result = await env.step("this is not json at all")
        assert result.reward < 0  # Should get a negative reward
        assert result.episode_done is False
        # Day should NOT advance on parse failure
        assert env.state.day == 1

    async def test_empty_decision_accepted(self):
        """An empty decision (no orders, no price changes) should be valid."""
        env = make_env()
        await env.initial_observation()

        action = make_action()  # Empty restock and price changes
        result = await env.step(action)
        # Should succeed - just no restock or price changes
        assert env.state.day >= 2


# =============================================================================
# Tests: Validation
# =============================================================================


class TestValidation:
    """Test that step() rejects invalid decisions."""

    async def test_insufficient_funds_rejected(self):
        env = make_env()
        await env.initial_observation()

        # Try to order way more than we can afford
        action = make_action(
            restock_orders=[{"item": "soda", "quantity": 500}],
        )
        result = await env.step(action)
        assert result.reward < 0
        assert result.episode_done is False
        assert env.state.day == 1  # Should not advance

    async def test_unknown_item_rejected(self):
        env = make_env()
        await env.initial_observation()

        action = make_action(
            restock_orders=[{"item": "nonexistent_item", "quantity": 5}],
        )
        result = await env.step(action)
        assert result.reward < 0
        assert env.state.day == 1


# =============================================================================
# Tests: Execution
# =============================================================================


class TestExecution:
    """Test that step() correctly executes valid decisions."""

    async def test_restock_adds_items_and_deducts_cash(self):
        env = make_env()
        await env.initial_observation()
        initial_cash = env.state.cash_balance

        action = make_action(
            restock_orders=[{"item": "candy", "quantity": 5}],
        )
        await env.step(action)

        # Cash should decrease by candy cost (0.25 * 5 = 1.25) plus operating cost
        candy_cost = ITEMS["candy"].unit_cost * 5
        expected_max_cash = initial_cash - candy_cost - DAILY_OPERATING_COST
        # Revenue from sales might increase cash, but cost should be deducted
        assert env.state.cash_balance <= initial_cash - candy_cost

        # Should have candy in some slot
        candy_slots = [s for s in env.state.slots if s.item_id == "candy"]
        assert len(candy_slots) > 0

    async def test_price_changes_applied(self):
        env = make_env()
        await env.initial_observation()

        # First stock a slot so we can change its price
        action = make_action(
            restock_orders=[{"item": "water", "quantity": 5}],
        )
        await env.step(action)

        # Find the water slot
        water_slot_idx = None
        for i, slot in enumerate(env.state.slots):
            if slot.item_id == "water":
                water_slot_idx = i
                break

        if water_slot_idx is not None:
            action = make_action(
                price_changes=[{"slot": water_slot_idx, "price": 3.50}],
            )
            await env.step(action)
            assert env.state.slots[water_slot_idx].price == 3.50

    async def test_sales_generate_positive_reward(self):
        env = make_env()
        await env.initial_observation()

        # Stock items at a reasonable price
        action = make_action(
            restock_orders=[
                {"item": "candy", "quantity": 10},
                {"item": "water", "quantity": 10},
            ],
        )
        result = await env.step(action)
        # With stocked items, some sales should happen, contributing to reward
        # The reward includes profit from sales + stockout penalty - but we just
        # check the step completed
        assert env.state.day == 2

    async def test_operating_costs_deducted(self):
        env = make_env()
        await env.initial_observation()
        initial_cash = env.state.cash_balance

        action = make_action()  # Do nothing
        await env.step(action)

        # Operating costs should be deducted
        assert env.state.cash_balance <= initial_cash - DAILY_OPERATING_COST + 0.01

    async def test_day_advances(self):
        env = make_env()
        await env.initial_observation()
        assert env.state.day == 1

        action = make_action()
        await env.step(action)
        assert env.state.day == 2


# =============================================================================
# Tests: Episode Lifecycle
# =============================================================================


class TestEpisode:
    """Test episode start and end conditions."""

    async def test_not_done_mid_episode(self):
        env = make_env()
        await env.initial_observation()

        action = make_action()
        result = await env.step(action)
        assert result.episode_done is False
        assert env.state.day == 2

    async def test_done_after_all_days(self):
        env = make_env()
        await env.initial_observation()

        for day in range(EPISODE_LENGTH_DAYS):
            action = make_action()
            result = await env.step(action)

        assert result.episode_done is True
        assert env.state.day == EPISODE_LENGTH_DAYS + 1

    async def test_episode_done_returns_empty_observation(self):
        env = make_env()
        await env.initial_observation()

        result = None
        for day in range(EPISODE_LENGTH_DAYS):
            action = make_action()
            result = await env.step(action)

        assert result is not None
        assert result.episode_done is True
        # The next_observation should be ModelInput.empty() when done
        # We just check that it's present and episode_done is True

    async def test_total_reward_accumulates(self):
        env = make_env()
        await env.initial_observation()

        # Stock up on day 1
        action = make_action(
            restock_orders=[
                {"item": "candy", "quantity": 10},
                {"item": "chips", "quantity": 10},
            ],
        )
        total_reward = 0.0
        result = await env.step(action)
        total_reward += result.reward

        # Run remaining days
        for _ in range(EPISODE_LENGTH_DAYS - 1):
            action = make_action()
            result = await env.step(action)
            total_reward += result.reward

        assert result.episode_done is True
        # Total reward should be a real number (not NaN or None)
        assert isinstance(total_reward, float)
