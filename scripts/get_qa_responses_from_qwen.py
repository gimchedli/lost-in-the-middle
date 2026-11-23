#!/usr/bin/env python3
"""Given a data file with questions and retrieval results to use, run Qwen3.5 to get responses.

Currently supports:

- ...

The retrieval results are used in the exact order that they're given.
"""
import argparse
import dataclasses
import sys
import json
import logging
import random
import pathlib
import os
from copy import deepcopy
import torch
from tqdm import tqdm
from xopen import xopen

from transformers import AutoModelForImageTextToText, AutoTokenizer

from lost_in_the_middle.prompting import (
    Document,
    get_closedbook_qa_prompt,
    get_qa_prompt,
)

logger = logging.getLogger(__name__)
random.seed(0)


def main(
    input_path,
    model_name,
    temperature,
    top_p,
    closedbook,
    prompt_mention_random_ordering,
    use_random_ordering,
    query_aware_contextualization,
    num_gpus,
    max_new_tokens,
    max_prompt_length,
    hf_cache_path,
    output_path,
    limit,
    resume=False,
):
    # Create directory for output path if it doesn't exist.
    pathlib.Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    logger.info("Loading tokenizer")
    tokenizer = AutoTokenizer.from_pretrained(model_name, revision=os.environ.get('QWEN_MODEL_REVISION'))
    tokenizer.padding_side = "left"
    tokenizer.pad_token = tokenizer.eos_token  # to avoid an error

    examples = []
    prompts = []
    all_model_documents = []

    # Fetch all of the prompts
    with xopen(input_path) as fin:
        logger.info("Loading model")
        model, tokenizer = load_qwen_model(model_name)

        for index, line in enumerate(tqdm(fin)):
            if limit is not None and index >= limit:
                break
            input_example = json.loads(line)
            # Get the prediction for the input example
            question = input_example["question"]
            if closedbook:
                documents = []
            else:
                documents = []
                for ctx in deepcopy(input_example["ctxs"]):
                    documents.append(Document.from_dict(ctx))
                if not documents:
                    raise ValueError(f"Did not find any documents for example: {input_example}")

            if use_random_ordering:
                # Randomly order only the distractors (isgold is False), keeping isgold documents
                # at their existing index.
                (original_gold_index,) = [idx for idx, doc in enumerate(documents) if doc.isgold is True]
                original_gold_document = documents[original_gold_index]
                distractors = [doc for doc in documents if doc.isgold is False]
                random.shuffle(distractors)
                distractors.insert(original_gold_index, original_gold_document)
                documents = distractors

            if closedbook:
                prompt = get_closedbook_qa_prompt(question)
            else:
                prompt = get_qa_prompt(
                    question,
                    documents,
                    mention_random_ordering=prompt_mention_random_ordering,
                    query_aware_contextualization=query_aware_contextualization,
                )

            prompt = format_qwen_chat_prompt(prompt, tokenizer)

            prompt_length = len(tokenizer(prompt, add_special_tokens=False)["input_ids"])
            if max_prompt_length < prompt_length:
                raise ValueError(
                    f"Example {index} has {prompt_length} tokens, exceeding "
                    f"--max-prompt-length={max_prompt_length}. No examples were skipped."
                )

            prompts.append(prompt)
            examples.append(deepcopy(input_example))
            all_model_documents.append(documents)

    logger.info(f"Loaded {len(prompts)} prompts to process")

    # Get responses for all of the prompts
    if not torch.cuda.is_available():
        raise ValueError("Unable to find CUDA device with torch. Please use a CUDA device to run this script.")
    
    # Resume only when each existing prediction exactly matches this run's prefix.
    completed = 0
    if resume and pathlib.Path(output_path).exists():
        with xopen(output_path, "r") as existing:
            for completed, line in enumerate(existing, start=1):
                if completed > len(examples):
                    raise ValueError("Existing output contains more rows than the input")
                if not line.endswith("\n"):
                    raise ValueError("Existing output has an incomplete final line; move or repair it before resuming")
                saved = json.loads(line)
                example = examples[completed - 1]
                if (any(saved.get(key) != value for key, value in example.items())
                    or saved.get("model") != model_name
                    or saved.get("model_prompt") != prompts[completed - 1]
                    or saved.get("model_temperature") != temperature
                    or saved.get("model_top_p") != top_p
                    or saved.get("model_max_new_tokens") != max_new_tokens
                    or not isinstance(saved.get("model_answer"), str)):
                    raise ValueError(f"Existing output does not match this run at row {completed}")
        logger.info("Resuming after %s completed examples", completed)

    mode = "a" if resume and pathlib.Path(output_path).exists() else "w"
    with xopen(output_path, mode) as f, torch.inference_mode():
        records = zip(examples[completed:], all_model_documents[completed:], prompts[completed:])
        for example, model_documents, prompt in tqdm(
            records, total=len(prompts) - completed, desc="Generating answers"
        ):
            response = generate_qwen_response(model, tokenizer, prompt, max_new_tokens, temperature, top_p).strip()
            output_example = deepcopy(example)
            output_example["model_prompt"] = prompt
            output_example["model_documents"] = [dataclasses.asdict(document) for document in model_documents]
            output_example["model_answer"] = response
            output_example["model"] = model_name
            output_example["model_temperature"] = temperature
            output_example["model_top_p"] = top_p
            output_example["model_thinking"] = False
            output_example["model_max_new_tokens"] = max_new_tokens
            output_example["model_prompt_mention_random_ordering"] = prompt_mention_random_ordering
            output_example["model_use_random_ordering"] = use_random_ordering
            f.write(json.dumps(output_example) + "\n")
            f.flush()


def chunks(lst, n):
    """Yield successive n-sized chunks from lst."""
    for i in range(0, len(lst), n):
        yield lst[i : i + n]


def load_qwen_model(model_name):
    #https://huggingface.co/Qwen/Qwen3.5-0.8B
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU is required to run this experiment.")
    dtype = "auto" if torch.cuda.is_bf16_supported() else torch.float16
    logger.info("GPU: %s; requested dtype: %s", torch.cuda.get_device_name(0), dtype)
    model = AutoModelForImageTextToText.from_pretrained(
        model_name,
        dtype=dtype,
        device_map="auto",
        revision=os.environ.get('QWEN_MODEL_REVISION'),
    )
    logger.info("Model device placement: %s", getattr(model, "hf_device_map", model.device))

    tokenizer = AutoTokenizer.from_pretrained(model_name, revision=os.environ.get('QWEN_MODEL_REVISION'))

    #switches from training to evaluation mode
    model.eval()

    return model, tokenizer


def format_qwen_chat_prompt(prompt, tokenizer):
    #https://huggingface.co/Qwen/Qwen3.5-0.8B
    messages = [
        #{"role": "system", "content": "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."},
        {"role": "user", "content": prompt}
    ]
    
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )

    return text


def generate_qwen_response(model, tokenizer, text, max_new_tokens, temperature, top_p):
    #https://huggingface.co/Qwen/Qwen3.5-0.8B
    model_inputs = tokenizer([text], return_tensors="pt", add_special_tokens=False).to(model.device)

    generated_ids = model.generate(
        **model_inputs,
        max_new_tokens=max_new_tokens,
        do_sample=temperature > 0,
        **({"temperature": temperature, "top_p": top_p} if temperature > 0 else {})
    )

    generated_ids = [
        output_ids[len(input_ids):] for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
    ]

    response = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]

    return response


if __name__ == "__main__":
    logging.basicConfig(format="%(asctime)s - %(module)s - %(levelname)s - %(message)s", level=logging.INFO)
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-path", help="Path to data with questions and documents to use.", required=True)
    parser.add_argument(
        "--model",
        help="Model to use in generating responses",
        required=True,
        choices=[
            "Qwen/Qwen3.5-0.8B",
            "Qwen/Qwen3.5-2B",
            "Qwen/Qwen3.5-4B",
            "Qwen/Qwen3.5-9B",
            "Qwen/Qwen3.5-27B",
            "Qwen/Qwen3.5-35B-A3B",
        ],
    )
    parser.add_argument("--temperature", help="Temperature to use in generation", type=float, default=0.0)
    parser.add_argument("--top-p", help="Top-p to use in generation", type=float, default=1.0)
    parser.add_argument("--closedbook", action="store_true", help="Run the model in closed-book mode (i.e., don't use documents).")
    parser.add_argument(
        "--prompt-mention-random-ordering",
        action="store_true",
        help="Mention that search results are ordered randomly in the prompt",
    )
    parser.add_argument(
        "--use-random-ordering",
        action="store_true",
        help="Randomize the ordering of the distractors, rather than sorting by relevance.",
    )
    parser.add_argument(
        "--query-aware-contextualization",
        action="store_true",
        help="Place the question both before and after the documents.",
    )
    parser.add_argument("--num-gpus", help="Number of GPUs to use", type=int, default=1)
    parser.add_argument("--hf-cache-path", help="Path to huggingface cache to use.")
    parser.add_argument("--output-path", help="Path to write output file of generated responses", required=True)
    parser.add_argument(
        "--max-new-tokens",
        help="Maximum number of new tokens to generate",
        type=int,
        default=100,
    )
    parser.add_argument(
        "--max-prompt-length",
        help="Maximum number of tokens in the prompt. Longer prompts will be skipped.",
        type=int,
        default=4096,
    )
    parser.add_argument("--limit", type=int, help="Limit examples for a smoke test")
    parser.add_argument("--resume", action="store_true", help="Resume an existing matching output file")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")

    logger.info("running %s", " ".join(sys.argv))
    main(
        args.input_path,
        args.model,
        args.temperature,
        args.top_p,
        args.closedbook,
        args.prompt_mention_random_ordering,
        args.use_random_ordering,
        args.query_aware_contextualization,
        args.num_gpus,
        args.max_new_tokens,
        args.max_prompt_length,
        args.hf_cache_path,
        args.output_path,
        args.limit,
        args.resume,
    )
    logger.info("finished running %s", sys.argv[0])
