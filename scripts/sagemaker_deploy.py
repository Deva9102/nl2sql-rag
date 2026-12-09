"""Deploy the trained T5 model to a SageMaker endpoint, or delete it.

    # serverless: pay per request, scales to zero, a few seconds of cold start (good for a demo)
    python scripts/sagemaker_deploy.py --model-data s3://.../model.tar.gz --role-arn <role> --serverless
    # real-time: always on, steady latency
    python scripts/sagemaker_deploy.py --model-data s3://.../model.tar.gz --role-arn <role> --instance-type ml.m5.large
    # smoke test, then clean up
    python scripts/sagemaker_deploy.py --test
    python scripts/sagemaker_deploy.py --delete
"""
import argparse
import json
import os
import time

import boto3

# Hugging Face inference container (PyTorch 2.6, Transformers 4.51).
IMAGES = {
    "cpu": "763104351884.dkr.ecr.{region}.amazonaws.com/huggingface-pytorch-inference:2.6.0-transformers4.51.3-cpu-py312-ubuntu22.04",
    "gpu": "763104351884.dkr.ecr.{region}.amazonaws.com/huggingface-pytorch-inference:2.6.0-transformers4.51.3-gpu-py312-cu124-ubuntu22.04",
}
TEST_PROMPT = ("translate to SQL: How many customers live in Boston?\n"
               "Table: customers (customer_id (number) [PK], name (text), city (text))")


def deploy(sm, args):
    stamp = time.strftime("%Y%m%d-%H%M%S")
    device = "gpu" if args.instance_type.startswith(("ml.g", "ml.p")) and not args.serverless else "cpu"
    model_name, config_name = f"{args.endpoint}-{stamp}", f"{args.endpoint}-config-{stamp}"

    sm.create_model(
        ModelName=model_name,
        ExecutionRoleArn=args.role_arn,
        PrimaryContainer={"Image": args.image or IMAGES[device].format(region=args.region),
                          "ModelDataUrl": args.model_data},
        Tags=[{"Key": "project", "Value": "nl2sql"}],
    )
    variant = {"VariantName": "AllTraffic", "ModelName": model_name}
    if args.serverless:
        variant["ServerlessConfig"] = {"MemorySizeInMB": 6144, "MaxConcurrency": 2}
    else:
        variant.update(InstanceType=args.instance_type, InitialInstanceCount=1)
    sm.create_endpoint_config(EndpointConfigName=config_name, ProductionVariants=[variant])

    existing = {e["EndpointName"] for e in sm.list_endpoints(NameContains=args.endpoint)["Endpoints"]}
    if args.endpoint in existing:
        sm.update_endpoint(EndpointName=args.endpoint, EndpointConfigName=config_name)
        print(f"Updating endpoint {args.endpoint} to the new model...")
    else:
        sm.create_endpoint(EndpointName=args.endpoint, EndpointConfigName=config_name)
        print(f"Creating endpoint {args.endpoint} (takes about 5–10 minutes)...")
    sm.get_waiter("endpoint_in_service").wait(EndpointName=args.endpoint,
                                               WaiterConfig={"Delay": 30, "MaxAttempts": 60})
    print(f"Endpoint {args.endpoint} is in service. Set NL2SQL_GENERATOR=sagemaker "
          f"and NL2SQL_SAGEMAKER_ENDPOINT={args.endpoint} to use it.")


def test(args):
    runtime = boto3.client("sagemaker-runtime", region_name=args.region)
    start = time.perf_counter()
    response = runtime.invoke_endpoint(
        EndpointName=args.endpoint, ContentType="application/json",
        Body=json.dumps({"inputs": [TEST_PROMPT], "parameters": {"num_beams": 5}}),
    )
    print(json.loads(response["Body"].read()), f"({(time.perf_counter() - start) * 1000:.0f} ms)")


def delete(sm, args):
    desc = sm.describe_endpoint(EndpointName=args.endpoint)
    config = sm.describe_endpoint_config(EndpointConfigName=desc["EndpointConfigName"])
    sm.delete_endpoint(EndpointName=args.endpoint)
    sm.delete_endpoint_config(EndpointConfigName=desc["EndpointConfigName"])
    for variant in config["ProductionVariants"]:
        sm.delete_model(ModelName=variant["ModelName"])
    print(f"Deleted endpoint {args.endpoint}, its config and model. Billing for it has stopped.")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--endpoint", default="nl2sql-t5")
    p.add_argument("--region", default=os.getenv("AWS_REGION", "us-east-1"))
    p.add_argument("--model-data", help="s3://.../model.tar.gz from the training job")
    p.add_argument("--role-arn")
    p.add_argument("--instance-type", default="ml.m5.large")
    p.add_argument("--serverless", action="store_true")
    p.add_argument("--image", default=None)
    p.add_argument("--test", action="store_true")
    p.add_argument("--delete", action="store_true")
    args = p.parse_args()
    sm = boto3.client("sagemaker", region_name=args.region)

    if args.delete:
        delete(sm, args)
    elif args.test:
        test(args)
    else:
        if not (args.model_data and args.role_arn):
            p.error("--model-data and --role-arn are needed to deploy")
        deploy(sm, args)
        test(args)


if __name__ == "__main__":
    main()
