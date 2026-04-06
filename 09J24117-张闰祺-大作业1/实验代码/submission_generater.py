from __future__ import annotations

from pathlib import Path

import pandas as pd


def write_submission(transaction_ids: pd.Series, predictions, output_path: str | Path) -> Path:
    submission = pd.DataFrame(
        {
            "TransactionID": transaction_ids,
            "isFraud": pd.Series(predictions).clip(lower=0.0, upper=1.0),
        }
    )

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(output, index=False)
    return output
