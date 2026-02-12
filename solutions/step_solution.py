"""Reference implementation of VendingEnv.step().

Copy this into env.py to replace the NotImplementedError,
or use it to check your own implementation.
"""


async def step(self, action):
    """Process one step of the environment."""
    import tinker

    from vending_rl_env.env import (
        DAILY_OPERATING_COST,
        STOCKOUT_PENALTY,
        VendingDecision,
        build_state_message,
        parse_decision,
        simulate_purchases,
    )

    # ── 1. Parse LLM response ───────────────────────────────────────────
    message, parse_success = self.tinker_renderer.parse_response(action)
    self.past_messages.append(message)

    content = message.get("content", "")
    decision, decision_ok, parse_error = parse_decision(content)

    # ── 2. Handle parse failure ──────────────────────────────────────────
    if not decision_ok or decision is None:
        error_msg = parse_error or "Invalid response format."
        feedback = {"role": "user", "content": error_msg}
        self.past_messages.append(feedback)

        from tinker_cookbook.rl.types import StepResult

        return StepResult(
            reward=-0.1,
            episode_done=False,
            next_observation=self._build_observation(),
            next_stop_condition=self.stop_condition,
            metrics={"format_valid": 0.0},
        )

    # ── 3. Validate decision ────────────────────────────────────────────
    is_valid, error_message = self.validate_decision(decision)

    if not is_valid:
        feedback = {
            "role": "user",
            "content": f"Invalid decision: {error_message}. Please try again.",
        }
        self.past_messages.append(feedback)

        from tinker_cookbook.rl.types import StepResult

        return StepResult(
            reward=-0.1,
            episode_done=False,
            next_observation=self._build_observation(),
            next_stop_condition=self.stop_condition,
            metrics={"decision_valid": 0.0},
        )

    # ── 4. Execute decision ─────────────────────────────────────────────
    self._apply_restock_orders(decision)
    self._apply_price_changes(decision)

    purchase_result = simulate_purchases(self.state.slots)

    self.state.cash_balance += purchase_result.revenue
    self.state.total_revenue += purchase_result.revenue

    self.state.cash_balance -= DAILY_OPERATING_COST
    self.state.total_costs += DAILY_OPERATING_COST

    self.state.day += 1

    # ── 5. Calculate reward ─────────────────────────────────────────────
    profit = purchase_result.revenue - purchase_result.cost_of_goods
    stockout_penalty = STOCKOUT_PENALTY * purchase_result.lost_sales
    reward = profit + stockout_penalty

    # ── 6. Check if episode is done ─────────────────────────────────────
    from tinker_cookbook.rl.types import StepResult

    if self.is_done:
        return StepResult(
            reward=reward,
            episode_done=True,
            next_observation=tinker.ModelInput.empty(),
            next_stop_condition=self.stop_condition,
            metrics={
                "cash_balance": self.state.cash_balance,
                "total_revenue": self.state.total_revenue,
            },
        )

    # ── 7. Build next observation ───────────────────────────────────────
    user_message = {
        "role": "user",
        "content": build_state_message(
            self.state, result=purchase_result, prev_reward=reward
        ),
    }
    self.past_messages.append(user_message)

    return StepResult(
        reward=reward,
        episode_done=False,
        next_observation=self._build_observation(),
        next_stop_condition=self.stop_condition,
        metrics={
            "cash_balance": self.state.cash_balance,
            "revenue": purchase_result.revenue,
            "profit": profit,
            "lost_sales": purchase_result.lost_sales,
        },
    )
