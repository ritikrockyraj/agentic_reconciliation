"""Start a seeded local demo, optionally using Groq.

Run from the project directory:
    python start_demo.py
"""
from __future__ import annotations

import getpass
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT / "src"))

import uvicorn
from dotenv import load_dotenv
from recon_copilot.seed import seed


def main() -> None:
    load_dotenv(ROOT / ".env")
    print("\nAgentic Reconciliation Copilot - local demo setup\n")
    print("This seeds synthetic BANK + LEDGER transactions into data/demo.db.")
    print("Groq is optional for browsing; required for live AI reconciliation.\n")

    key = os.environ.get("GROQ_API_KEY", "").strip()
    if not key:
        key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not key:
        key = getpass.getpass("Groq API key (Enter to browse UI without AI): ").strip()
    if key:
        os.environ["GROQ_API_KEY"] = key
        os.environ["OPENAI_API_KEY"] = key
        os.environ["OPENAI_BASE_URL"] = "https://api.groq.com/openai/v1"
        os.environ["MODEL_NAME"] = os.environ.get(
            "MODEL_NAME", "llama-3.3-70b-versatile"
        )
        print(f"Groq configured · model {os.environ['MODEL_NAME']}")
    else:
        os.environ["OPENAI_API_KEY"] = ""
        print("No key entered · UI and deterministic demo data will still work.")

    db_file = ROOT / "data" / "demo.db"
    db_file.parent.mkdir(parents=True, exist_ok=True)
    if db_file.exists():
        print(f"\nUsing existing demo database: {db_file}")
        print("Delete data/demo.db and restart if you want fresh synthetic records.")
    else:
        db_url = "sqlite:///" + str(db_file)
        summary = seed(
            seed_val=13,
            n_true=30,
            n_hard=20,
            n_filler=50,
            database_url=db_url,
        )
        print("\nSynthetic dataset ready:")
        for name in (
            "bank_records",
            "ledger_records",
            "true_pairs",
            "hard_negative_pairs",
            "sample_true_pair",
            "sample_hard_neg_pair",
        ):
            print(f"  {name}: {summary.get(name)}")

    os.environ["DATABASE_URL"] = "sqlite:///" + str(db_file)
    from recon_copilot.config import get_settings
    get_settings.cache_clear()

    print("\nStarting dashboard at http://127.0.0.1:8000")
    print("API docs: http://127.0.0.1:8000/docs\n")
    uvicorn.run(
        "recon_copilot.api.app:create_app",
        factory=True,
        host="0.0.0.0",
        port=int(os.environ.get("PORT", "8000")),
    )


if __name__ == "__main__":
    main()
