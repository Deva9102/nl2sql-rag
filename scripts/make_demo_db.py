"""Create a small retail database to demo the system on data the model never trained on.

    python scripts/make_demo_db.py data/retail.sqlite
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from nl2sql.demo_db import create_demo_db  # noqa: E402

if __name__ == "__main__":
    create_demo_db(sys.argv[1] if len(sys.argv) > 1 else "data/retail.sqlite")
