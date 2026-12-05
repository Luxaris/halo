from wallfacer.rft import kimi_sft


def test_tool_error_share_counts_error_results():
    messages = [
        {"role": "assistant", "content": ""},
        {"role": "tool", "content": "Error: unknown instrument"},
        {"role": "tool", "content": "run 0: 1.2"},
        {"role": "tool", "content": "  Error: python timeout"},
        {"role": "tool", "content": "ok"},
    ]
    assert kimi_sft.tool_error_share(messages) == 0.5
    assert kimi_sft.tool_error_share([{"role": "user", "content": "x"}]) == 0.0


def test_budget_rate_keeps_weights_and_meets_budget():
    row = {"prompt": "x" * 240, "tools": ""}  # 100 planned tokens
    weighted = [("kimi", row, 2), ("own", row, 1)]
    assert kimi_sft.budget_rate(weighted, None) == 1.0
    assert kimi_sft.budget_rate(weighted, 1000) == 1.0
    assert kimi_sft.budget_rate(weighted, 150) == 0.5
