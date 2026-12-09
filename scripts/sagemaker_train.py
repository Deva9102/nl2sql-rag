"""Train and evaluate on Amazon SageMaker. Run this from your laptop.

    python scripts/sagemaker_train.py --bucket nl2sql-yourname --role-arn arn:aws:iam::123:role/NL2SQLSageMakerRole
    python scripts/sagemaker_train.py ... --baseline        # the full-schema baseline for the ablation

Packages the code, uploads it to S3 and starts a training job on a GPU instance. The job trains T5,
evaluates it on Spider's dev set and writes the model (ready to deploy) and the reports back to S3.
Uses boto3 directly, so it doesn't depend on a particular version of the SageMaker Python SDK.
"""
import argparse
import io
import json
import os
import tarfile
import time

import boto3

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# PyTorch 2.3 training container with CUDA 12.1 (AWS Deep Learning Containers account 763104351884).
DEFAULT_IMAGE = "763104351884.dkr.ecr.{region}.amazonaws.com/pytorch-training:2.3.0-gpu-py311-cu121-ubuntu20.04-sagemaker"


def build_source_tarball() -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for name in ("train_entry.py", "inference.py", "requirements.txt"):
            tar.add(os.path.join(ROOT, "sagemaker", name), arcname=name)
        tar.add(os.path.join(ROOT, "nl2sql"), arcname="nl2sql",
                filter=lambda t: None if "__pycache__" in t.name else t)
    return buf.getvalue()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--bucket", required=True)
    p.add_argument("--role-arn", required=True, help="IAM role SageMaker assumes (needs S3 access)")
    p.add_argument("--region", default=os.getenv("AWS_REGION", "us-east-1"))
    p.add_argument("--spider-prefix", default="spider", help="S3 prefix holding the Spider folder")
    p.add_argument("--baseline", action="store_true", help="Train without retrieval (full schema)")
    p.add_argument("--instance-type", default="ml.g5.xlarge")
    p.add_argument("--image", default=None, help="Override the training container image")
    p.add_argument("--model", default="t5-base")
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--max-hours", type=float, default=6)
    p.add_argument("--no-wait", action="store_true")
    args = p.parse_args()

    run = "baseline" if args.baseline else "rag"
    job_name = f"nl2sql-{run}-{time.strftime('%Y%m%d-%H%M%S')}"
    s3 = boto3.client("s3", region_name=args.region)
    sm = boto3.client("sagemaker", region_name=args.region)

    source_key = f"code/{job_name}/sourcedir.tar.gz"
    s3.put_object(Bucket=args.bucket, Key=source_key, Body=build_source_tarball())
    print(f"Uploaded code to s3://{args.bucket}/{source_key}")

    hyperparameters = {
        "use-retrieval": "false" if args.baseline else "true",
        "model": args.model,
        "epochs": str(args.epochs),
        # tell the SageMaker training toolkit which script to run and where the code is
        "sagemaker_program": "train_entry.py",
        "sagemaker_submit_directory": f"s3://{args.bucket}/{source_key}",
        "sagemaker_region": args.region,
    }
    sm.create_training_job(
        TrainingJobName=job_name,
        RoleArn=args.role_arn,
        AlgorithmSpecification={
            "TrainingImage": args.image or DEFAULT_IMAGE.format(region=args.region),
            "TrainingInputMode": "File",
        },
        HyperParameters={k: json.dumps(v) for k, v in hyperparameters.items()},
        InputDataConfig=[{
            "ChannelName": "spider",
            "DataSource": {"S3DataSource": {
                "S3DataType": "S3Prefix",
                "S3Uri": f"s3://{args.bucket}/{args.spider_prefix}/",
                "S3DataDistributionType": "FullyReplicated",
            }},
        }],
        OutputDataConfig={"S3OutputPath": f"s3://{args.bucket}/training-output/"},
        ResourceConfig={"InstanceType": args.instance_type, "InstanceCount": 1, "VolumeSizeInGB": 100},
        StoppingCondition={"MaxRuntimeInSeconds": int(args.max_hours * 3600)},
        Tags=[{"Key": "project", "Value": "nl2sql"}, {"Key": "run", "Value": run}],
    )
    print(f"Started training job {job_name}. Logs: CloudWatch → /aws/sagemaker/TrainingJobs")
    if args.no_wait:
        return

    status = "InProgress"
    while status == "InProgress":
        time.sleep(60)
        desc = sm.describe_training_job(TrainingJobName=job_name)
        status = desc["TrainingJobStatus"]
        print(f"  {time.strftime('%H:%M')} {status} ({desc.get('SecondaryStatus', '')})", flush=True)
    if status != "Completed":
        raise SystemExit(f"Job ended with status {status}: {desc.get('FailureReason', 'see CloudWatch logs')}")

    base = f"s3://{args.bucket}/training-output/{job_name}/output"
    print(f"\nModel (deployable):  {base}/model.tar.gz")
    print(f"Reports:             {base}/output.tar.gz  (metrics.json, predictions.jsonl, loss curve)")
    print(f"\nDeploy it:  python scripts/sagemaker_deploy.py --model-data {base}/model.tar.gz --role-arn {args.role_arn}")


if __name__ == "__main__":
    main()
