import pytest

from scripts.verify_results import ARMS, RUNS, group_rows, main


def test_published_results(capsys):
    main()
    output = capsys.readouterr().out
    assert "original 20, grep 30, rebuilt 40" in output
    assert "Baseline 8192 to repair 8192: +6 -0, paired p=0.03125" in output
    assert "Baseline 16384 to repair 16384: +3 -0, paired p=0.25" in output
    assert "Baseline 8192 to repair 16384: +8 -0, paired p=0.0078125" in output


@pytest.mark.parametrize("defect", ["duplicate", "missing", "split", "outcome"])
def test_invalid_pairing(defect):
    rows = [
        dict(limit=n, arm=a, instance_id="x", split_tag="heldout", outcome="pass")
        for n in RUNS for a in ARMS
    ]
    if defect == "duplicate":
        rows.append(rows[0])
    elif defect == "missing":
        rows.pop()
    elif defect == "split":
        rows[0]["split_tag"] = "train_discriminative"
    else:
        rows[0]["outcome"] = "unknown"
    with pytest.raises(ValueError):
        group_rows(rows, {"x": "heldout"})
