from argparse import ArgumentParser
from src.models import model_cls_mapping
import json
from tqdm import tqdm
from loguru import logger
import pandas as pd
import pickle
import os


def split_shard(data, shard_id: int, num_shards: int):
    """
    shard_id: 0 ~ num_shards-1
    """
    n = len(data)
    shard_size = (n + num_shards - 1) // num_shards  # ceil
    start = shard_id * shard_size
    end = min(start + shard_size, n)
    return data[start:end], start, end, n


def str2bool(v):
    if isinstance(v, bool):
        return v
    v = v.lower()
    if v in ("yes", "true", "t", "1", "y"):
        return True
    if v in ("no", "false", "f", "0", "n"):
        return False
    raise ValueError(f"Invalid boolean value: {v}")


def main():
    parser = ArgumentParser()
    parser.add_argument(
        "--model",
        type=str,
        default="prosody_qwen",
        choices=list(model_cls_mapping.keys()),
    )
    parser.add_argument("--data", type=str, default="mmsu")
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--thinking", type=str2bool, default=True)
    parser.add_argument("--save_dir", type=str, default="./")
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--tokenizer_path", type=str, required=True)
    parser.add_argument("--num_shards", type=int, default=1)
    parser.add_argument("--shard_id", type=int, default=0)
    args = parser.parse_args()

    assert 0 <= args.shard_id < args.num_shards, (
        f"--shard_id must be in [0, {args.num_shards - 1}]"
    )

    path = f"./datasets/{args.data}/_v01_raw_00000_00001.parquet"
    df = pd.read_parquet(path)
    data = df.to_dict(orient="records")

    # shard split
    data_shard, start, end, n = split_shard(data, args.shard_id, args.num_shards)
    logger.info(
        f"Sharding: shard_id={args.shard_id}/{args.num_shards}  range=[{start}:{end}) out of {n}"
    )

    os.makedirs(args.save_dir, exist_ok=True)
    logger.info(f"Thinking Mode: {args.thinking}")

    # load model
    model = model_cls_mapping[args.model](model_path=args.model_path, tokenizer_path=args.tokenizer_path)
    prompt2reference = pickle.load(
        open(f"./datasets/{args.data}/filestem2reference.dict", "rb")
    )

    # inference
    results = []

    for item in tqdm(data_shard, total=len(data_shard)):
        thinking_content = None
        try:
            response, thinking_content = model.generate_audio(
                item["annotated"], args.thinking
            )
        except Exception as e:
            logger.error(f"Error processing item {item.get('input', 'N/A')}: {e}")
            response = "Error generating response"

        logger.info(item.get("input", "N/A"))
        logger.info(response)
        logger.info("====================================")

        results.append(
            {
                "prompt": item["input"],
                "response": response,
                "reference": prompt2reference[item["book"]],
                "thinking_content": thinking_content,
            }
        )

    # save results (per-shard)
    base = f"{args.model}-{args.data}-{args.split}"
  
    output_file = os.path.join(
        args.save_dir, f"{base}.shard{args.shard_id:02d}-of-{args.num_shards:02d}.jsonl"
    )

    with open(output_file, "w") as f:
        for record in results:
            f.write(json.dumps(record) + "\n")

    print(f"Results saved to {output_file}")


if __name__ == "__main__":
    main()
