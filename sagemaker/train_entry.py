"""Entry point that runs inside the SageMaker training job.

SageMaker downloads the Spider data from S3 to SM_CHANNEL_SPIDER, runs this script, then uploads
SM_MODEL_DIR as model.tar.gz and SM_OUTPUT_DATA_DIR as output.tar.gz back to S3.
The model folder is laid out so it can be deployed to an endpoint as-is: model files at the top,
the inference handler in code/inference.py.
"""
import argparse
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def run(cmd):
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, cwd=HERE)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--use-retrieval", default="true")
    p.add_argument("--model", default="t5-base")
    p.add_argument("--epochs", default="5")
    p.add_argument("--batch-size", default="8")
    p.add_argument("--grad-accum", default="4")
    p.add_argument("--lr", default="5e-5")
    p.add_argument("--top-k", default="4")
    args, _ = p.parse_known_args()

    spider = os.environ["SM_CHANNEL_SPIDER"]
    model_dir = os.environ["SM_MODEL_DIR"]
    report_dir = os.environ.get("SM_OUTPUT_DATA_DIR", "/opt/ml/output/data")
    work = "/tmp/run"
    retrieval = args.use_retrieval.lower() == "true"
    flags = [] if retrieval else ["--no-retrieval"]

    run([sys.executable, "-m", "nl2sql.train", "--spider-dir", spider, "--output-dir", work,
         "--model", args.model, "--epochs", args.epochs, "--batch-size", args.batch_size,
         "--grad-accum", args.grad_accum, "--lr", args.lr, "--top-k", args.top_k, *flags])
    run([sys.executable, "-m", "nl2sql.evaluate", "--spider-dir", spider, "--model-dir", f"{work}/best",
         "--output", report_dir, "--top-k", args.top_k, *flags])

    shutil.copytree(f"{work}/best", model_dir, dirs_exist_ok=True)
    os.makedirs(os.path.join(model_dir, "code"), exist_ok=True)
    shutil.copy(os.path.join(HERE, "inference.py"), os.path.join(model_dir, "code", "inference.py"))
    for name in ("run_config.json", "history.json", "loss_curve.png"):
        if os.path.exists(f"{work}/{name}"):
            shutil.copy(f"{work}/{name}", report_dir)
    print("Training and evaluation finished.", flush=True)


if __name__ == "__main__":
    main()
