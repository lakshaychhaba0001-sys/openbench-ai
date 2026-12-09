from openbench.html_report import render_html


def test_paired_html_renders_failure_rate_comparisons() -> None:
    payload = {
        "analysis": "paired_comparison",
        "analysis_id": "test-failure-rates",
        "analysis_mode": "confirmatory",
        "analysis_seed": 42,
        "parameters": {
            "confidence_level": 0.95,
            "missing_policy": "exclude",
            "correction": "holm",
            "alpha": 0.05,
        },
        "arms": [],
        "comparisons": [],
        "failure_rate_comparisons": [
            {
                "baseline": "model_a",
                "challenger": "model_b",
                "sample_count": 100,
                "failure_rate": {"model_a": 0.20, "model_b": 0.05},
                "difference": -0.15,
                "confidence_interval": {"lower": -0.25, "upper": -0.05},
                "p_value": 0.01,
                "adjusted_p_value": 0.02,
            }
        ],
        "pairs": [],
    }

    html_out = render_html(payload)

    assert "<h2>Failure-rate comparisons</h2>" in html_out
    assert "Baseline failure rate" in html_out
    assert "Challenger failure rate" in html_out
    assert "Adjusted p (Holm)" in html_out
    assert "model_a → model_b" in html_out
    assert "0.200" in html_out
    assert "0.050" in html_out
