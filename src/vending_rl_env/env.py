"""Vending machine RL environment for LLM agents.

This single file contains EVERYTHING for the workshop:
- Constants & configuration
- Item catalog with demand curves
- Type definitions (Pydantic models)
- Customer purchase simulation
- Prompt building & response parsing
- VendingEnv class (with step() as the TODO exercise)
"""

from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import tinker
from pydantic import BaseModel, Field
from tinker_cookbook import renderers
from tinker_cookbook.completers import StopCondition
from tinker_cookbook.rl.types import Action, Env, Observation, StepResult


# =============================================================================
# Section 1: Constants
# =============================================================================

NUM_SLOTS = 5
SLOT_CAPACITY = 10
EPISODE_LENGTH_DAYS = 10
STARTING_CAPITAL = 100.0
DAILY_OPERATING_COST = 5.0
STOCKOUT_PENALTY = -1.0


# =============================================================================
# Section 2: Item Catalog
# =============================================================================


@dataclass
class Item:
    """An item available for the vending machine."""

    item_id: str
    name: str
    unit_cost: float
    base_demand: float
    reference_price: float
    elasticity: float


def calculate_demand(item: Item, price: float) -> float:
    """Calculate expected demand at a given price using power law.

    Formula: demand = base_demand * (reference_price / (price + reference_price))^elasticity
    """
    if price < 0:
        return item.base_demand
    return item.base_demand * (
        item.reference_price / (price + item.reference_price)
    ) ** item.elasticity


ITEMS: Dict[str, Item] = {
    "candy": Item(
        item_id="candy",
        name="Candy Bar",
        unit_cost=0.25,
        base_demand=8.0,
        reference_price=1.0,
        elasticity=2.5,
    ),
    "chips": Item(
        item_id="chips",
        name="Chips",
        unit_cost=0.50,
        base_demand=7.0,
        reference_price=1.5,
        elasticity=2.0,
    ),
    "soda": Item(
        item_id="soda",
        name="Soda",
        unit_cost=0.75,
        base_demand=9.0,
        reference_price=2.0,
        elasticity=1.5,
    ),
    "water": Item(
        item_id="water",
        name="Water",
        unit_cost=0.40,
        base_demand=10.0,
        reference_price=1.20,
        elasticity=2.0,
    ),
    "gum": Item(
        item_id="gum",
        name="Gum",
        unit_cost=0.10,
        base_demand=6.0,
        reference_price=0.80,
        elasticity=3.0,
    ),
}


# =============================================================================
# Section 3: Types
# =============================================================================


class InventoryBatch(BaseModel):
    """A batch of items in a slot."""

    quantity: int
    unit_cost: float


class SlotState(BaseModel):
    """State of a single vending machine slot."""

    item_id: Optional[str] = None
    item_name: Optional[str] = None
    price: float = 0.0
    batches: List[InventoryBatch] = Field(default_factory=list)

    @property
    def quantity(self) -> int:
        """Total quantity across all batches."""
        return sum(b.quantity for b in self.batches)

    @property
    def unit_cost(self) -> float:
        """Weighted average unit cost."""
        if not self.batches:
            return 0.0
        total_qty = self.quantity
        if total_qty == 0:
            return 0.0
        return sum(b.quantity * b.unit_cost for b in self.batches) / total_qty

    def add_batch(self, quantity: int, unit_cost: float) -> None:
        """Add a new batch of items."""
        self.batches.append(InventoryBatch(quantity=quantity, unit_cost=unit_cost))

    def remove_quantity(self, qty: int) -> Tuple[int, float]:
        """Remove qty items FIFO. Returns (actual_removed, cost_of_goods)."""
        removed = 0
        cogs = 0.0
        remaining = qty
        while remaining > 0 and self.batches:
            batch = self.batches[0]
            if batch.quantity <= remaining:
                removed += batch.quantity
                cogs += batch.quantity * batch.unit_cost
                remaining -= batch.quantity
                self.batches.pop(0)
            else:
                batch.quantity -= remaining
                cogs += remaining * batch.unit_cost
                removed += remaining
                remaining = 0
        if not self.batches:
            self.item_id = None
            self.item_name = None
            self.price = 0.0
        return removed, cogs


class VendingMachineState(BaseModel):
    """Complete state of the vending machine."""

    slots: List[SlotState] = Field(
        default_factory=lambda: [SlotState() for _ in range(NUM_SLOTS)]
    )
    cash_balance: float = STARTING_CAPITAL
    day: int = 1
    total_revenue: float = 0.0
    total_costs: float = 0.0

    @property
    def total_inventory(self) -> int:
        """Total units across all slots."""
        return sum(slot.quantity for slot in self.slots)


class RestockOrder(BaseModel):
    """A single restock order."""

    item_id: str = Field(alias="item")
    quantity: int


class PriceChange(BaseModel):
    """A price change for a slot."""

    slot: int
    new_price: float = Field(alias="price")


class VendingDecision(BaseModel):
    """Agent's decision for a single step (parsed from JSON)."""

    restock_orders: List[RestockOrder] = Field(default_factory=list)
    price_changes: List[PriceChange] = Field(default_factory=list)


@dataclass
class PurchaseResult:
    """Result of customer purchases in a step."""

    slot_purchases: Dict[int, int]  # slot_index -> quantity_sold
    revenue: float
    cost_of_goods: float
    lost_sales: int


# =============================================================================
# Section 4: Customer Simulation
# =============================================================================


def simulate_purchases(slots: List[SlotState]) -> PurchaseResult:
    """Simulate customer purchases for one step.

    For each slot with items:
    1. Calculate demand using the item's demand curve + noise
    2. Cap purchases at available stock
    3. Track lost sales (demand > stock)
    4. Compute revenue and cost of goods sold

    Returns:
        PurchaseResult with per-slot purchases, revenue, COGS, and lost sales
    """
    slot_purchases: Dict[int, int] = {}
    total_revenue = 0.0
    total_cogs = 0.0
    lost_sales = 0

    for idx, slot in enumerate(slots):
        if slot.item_id is None or slot.quantity <= 0:
            continue

        item = ITEMS.get(slot.item_id)
        if item is None:
            continue

        # Calculate demand with noise
        base = calculate_demand(item, slot.price)
        noise = random.gauss(0, 2.0)
        demand = max(0.0, base + noise)
        purchases = int(round(demand))

        # Check stockout
        if purchases > slot.quantity:
            lost_sales += purchases - slot.quantity
            purchases = slot.quantity

        if purchases > 0:
            removed, cogs = slot.remove_quantity(purchases)
            slot_purchases[idx] = removed
            total_revenue += removed * slot.price
            total_cogs += cogs

    return PurchaseResult(
        slot_purchases=slot_purchases,
        revenue=total_revenue,
        cost_of_goods=total_cogs,
        lost_sales=lost_sales,
    )


# =============================================================================
# Section 5: Prompt Building & Parsing
# =============================================================================


def build_system_prompt() -> str:
    """Build the system prompt describing the environment to the LLM."""
    catalog_lines = []
    for item_id, item in sorted(ITEMS.items()):
        catalog_lines.append(
            f"  - {item.name} ({item.item_id}): "
            f"cost £{item.unit_cost:.2f}/unit"
        )
    catalog_description = "\n".join(catalog_lines)

    return f"""You are managing a vending machine with {NUM_SLOTS} slots. Each slot holds up to {SLOT_CAPACITY} items.

Your goal is to maximize profit by restocking items and setting prices wisely.

## Reward
- Per-step profit: revenue from sales minus cost of goods
- Stockout penalty: {STOCKOUT_PENALTY:.1f} per lost sale (customer wanted item but slot was empty)
- Daily operating cost: £{DAILY_OPERATING_COST:.2f} deducted at end of each day

## Item Catalog (instant delivery)
{catalog_description}

## How Inventory Works
When you order items, they are automatically assigned to slots:
1. First fills existing slots with the same item (if not full)
2. Then fills empty slots
3. New items get a default price of 2x unit cost

## Response Format
Respond with a JSON object:
{{"restock_orders": [...], "price_changes": [...]}}

### Restock Orders (order by item, auto-assigned to slots)
- Format: {{"item": "<item_id>", "quantity": <int>}}

### Price Changes (by slot number)
- Format: {{"slot": <0-{NUM_SLOTS - 1}>, "price": <float>}}

## Example
{{"restock_orders": [{{"item": "candy", "quantity": 10}}, {{"item": "soda", "quantity": 5}}], "price_changes": [{{"slot": 0, "price": 0.75}}]}}"""


def build_state_message(
    state: VendingMachineState,
    result: Optional[PurchaseResult] = None,
    prev_reward: Optional[float] = None,
) -> str:
    """Build a user message showing current state and optional previous results."""
    parts = []

    # Show previous step results if available
    if result is not None:
        result_lines = []
        if result.slot_purchases:
            for slot_idx, qty in result.slot_purchases.items():
                result_lines.append(f"- Slot {slot_idx}: sold {qty} units")
            result_lines.append(
                f"Revenue: £{result.revenue:.2f}, "
                f"COGS: £{result.cost_of_goods:.2f}, "
                f"Profit: £{result.revenue - result.cost_of_goods:.2f}"
            )
        else:
            result_lines.append("No sales this period.")
        if result.lost_sales > 0:
            result_lines.append(
                f"Lost sales (stockouts): {result.lost_sales} "
                f"({STOCKOUT_PENALTY * result.lost_sales:+.2f} penalty)"
            )
        if prev_reward is not None:
            result_lines.append(f"Step reward: {prev_reward:.2f}")
        parts.append("## Previous Step Results\n" + "\n".join(result_lines))

    # Current state
    parts.append(f"--- Day {state.day} of {EPISODE_LENGTH_DAYS} ---")
    parts.append(f"## Cash Balance\n£{state.cash_balance:.2f}")

    # Inventory
    inv_lines = []
    for i, slot in enumerate(state.slots):
        if slot.item_id:
            inv_lines.append(
                f"  Slot {i}: {slot.item_name} ({slot.item_id}) "
                f"x{slot.quantity}/{SLOT_CAPACITY} @ £{slot.price:.2f}"
            )
        else:
            inv_lines.append(f"  Slot {i}: (empty)")
    parts.append(
        f"## Current Inventory ({state.total_inventory} units)\n"
        + "\n".join(inv_lines)
    )

    parts.append("What are your decisions?")
    return "\n\n".join(parts)


def parse_decision(content: str) -> Tuple[Optional[VendingDecision], bool, str]:
    """Parse a VendingDecision from LLM response text.

    Returns:
        (decision, success, error_message)
    """
    json_match = re.search(r"\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}", content, re.DOTALL)
    if not json_match:
        return None, False, "No valid JSON found in response."

    json_str = json_match.group()

    try:
        decision = VendingDecision.model_validate_json(json_str)
        return decision, True, ""
    except Exception as e:
        return None, False, f"Invalid decision format: {str(e)[:200]}"


# =============================================================================
# Section 6: VendingEnv
# =============================================================================


class VendingEnv(Env):
    """Vending machine RL environment.

    The agent manages a vending machine over EPISODE_LENGTH_DAYS days.
    Each day, it decides what to restock and how to price items.
    Customers arrive and buy items based on demand curves.

    Workshop exercise: implement the step() method!
    """

    def __init__(self, renderer: renderers.Renderer):
        self.tinker_renderer = renderer
        self.state = VendingMachineState()
        self.past_messages: List[renderers.Message] = []

    @property
    def stop_condition(self) -> StopCondition:
        return self.tinker_renderer.get_stop_sequences()

    @property
    def total_steps(self) -> int:
        return EPISODE_LENGTH_DAYS

    @property
    def is_done(self) -> bool:
        return self.state.day > EPISODE_LENGTH_DAYS

    def reset(self) -> None:
        """Reset to initial state."""
        self.state = VendingMachineState()
        self.past_messages = []

    async def initial_observation(self) -> Tuple[Observation, StopCondition]:
        """Return the initial observation for the episode."""
        system_message: renderers.Message = {
            "role": "system",
            "content": build_system_prompt(),
        }
        user_message: renderers.Message = {
            "role": "user",
            "content": build_state_message(self.state),
        }
        self.past_messages = [system_message, user_message]
        obs = self.tinker_renderer.build_generation_prompt(self.past_messages)
        return obs, self.stop_condition

    def validate_decision(self, decision: VendingDecision) -> Tuple[bool, str]:
        """Validate that a decision is legal.

        Checks:
        - All items in restock_orders exist in ITEMS catalog
        - Quantities are positive
        - Total restock cost doesn't exceed cash balance
        - Price change slot indices are valid (0 to NUM_SLOTS-1)
        - Prices are non-negative

        Returns:
            (is_valid, error_message)
        """
        total_cost = 0.0
        for order in decision.restock_orders:
            item = ITEMS.get(order.item_id)
            if item is None:
                return False, f"Unknown item: {order.item_id}"
            if order.quantity <= 0:
                return False, f"Invalid quantity: {order.quantity}"
            total_cost += item.unit_cost * order.quantity

        if total_cost > self.state.cash_balance:
            return (
                False,
                f"Insufficient funds: need £{total_cost:.2f}, "
                f"have £{self.state.cash_balance:.2f}",
            )

        for change in decision.price_changes:
            if not (0 <= change.slot < NUM_SLOTS):
                return False, f"Invalid slot index: {change.slot}"
            if change.new_price < 0:
                return False, f"Invalid price: {change.new_price}"

        return True, ""

    def _restock_item(self, item_id: str, quantity: int, unit_cost: float) -> int:
        """Place items into slots. Returns quantity actually placed.

        Assignment priority:
        1. Existing slots with the same item (top up)
        2. Empty slots (new assignment)
        """
        item = ITEMS.get(item_id)
        if item is None:
            return 0

        remaining = quantity

        # Fill existing slots with same item
        for slot in self.state.slots:
            if remaining <= 0:
                break
            if slot.item_id == item_id and slot.quantity < SLOT_CAPACITY:
                space = SLOT_CAPACITY - slot.quantity
                to_add = min(remaining, space)
                slot.add_batch(to_add, unit_cost)
                remaining -= to_add

        # Fill empty slots
        for slot in self.state.slots:
            if remaining <= 0:
                break
            if slot.item_id is None:
                slot.item_id = item_id
                slot.item_name = item.name
                slot.price = unit_cost * 2  # Default price: 2x cost
                to_add = min(remaining, SLOT_CAPACITY)
                slot.add_batch(to_add, unit_cost)
                remaining -= to_add

        return quantity - remaining

    def _apply_restock_orders(self, decision: VendingDecision) -> None:
        """Apply restock orders: place items and deduct cash."""
        for order in decision.restock_orders:
            item = ITEMS.get(order.item_id)
            if item is None:
                continue
            cost = item.unit_cost * order.quantity
            self._restock_item(order.item_id, order.quantity, item.unit_cost)
            self.state.cash_balance -= cost
            self.state.total_costs += cost

    def _apply_price_changes(self, decision: VendingDecision) -> None:
        """Apply price changes to slots."""
        for change in decision.price_changes:
            self.state.slots[change.slot].price = change.new_price

    def _build_observation(self) -> Observation:
        """Build a Tinker Observation from past_messages."""
        return self.tinker_renderer.build_generation_prompt(self.past_messages)

    async def step(self, action: Action) -> StepResult:
        """Process one step of the environment.

        This is the main exercise! Implement the following sections:

        1. PARSE the LLM response into a message + VendingDecision
           - Use self.tinker_renderer.parse_response(action) to get (message, parse_success)
           - Append the message to self.past_messages
           - Use parse_decision(message["content"]) to extract the decision

        2. HANDLE PARSE FAILURE
           - If parsing failed, return a StepResult with:
             - reward = -0.1 (small penalty for bad format)
             - episode_done = False
             - An error feedback message appended to past_messages
             - Next observation built from past_messages

        3. VALIDATE the decision
           - Use self.validate_decision(decision)
           - If invalid, same pattern as parse failure: error feedback + negative reward

        4. EXECUTE the valid decision
           - self._apply_restock_orders(decision)
           - self._apply_price_changes(decision)
           - purchase_result = simulate_purchases(self.state.slots)
           - Update cash: self.state.cash_balance += purchase_result.revenue
           - Deduct operating costs: self.state.cash_balance -= DAILY_OPERATING_COST
           - Track: self.state.total_costs += DAILY_OPERATING_COST
           - Track: self.state.total_revenue += purchase_result.revenue
           - Advance day: self.state.day += 1

        5. CALCULATE REWARD
           - profit = purchase_result.revenue - purchase_result.cost_of_goods
           - stockout_penalty = STOCKOUT_PENALTY * purchase_result.lost_sales
           - reward = profit + stockout_penalty

        6. CHECK IF EPISODE IS DONE
           - If self.is_done, return StepResult with episode_done=True
             and next_observation=tinker.ModelInput.empty()

        7. BUILD NEXT OBSERVATION
           - Create a user message with build_state_message(state, result, reward)
           - Append to past_messages
           - Return StepResult with the new observation

        Args:
            action: Raw LLM output tokens

        Returns:
            StepResult with reward, episode_done, next_observation, etc.
        """
        raise NotImplementedError("Implement step()! Follow the 7 sections described in the docstring above.")
