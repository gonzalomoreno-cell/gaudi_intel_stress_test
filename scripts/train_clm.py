#!/usr/bin/env python
# Copyright 2022 The HuggingFace Inc. team. Portions adapted for this repo under Apache-2.0.
# Original: https://github.com/huggingface/optimum-habana/blob/main/examples/language-modeling/run_clm.py
"""Causal language modeling on Intel Gaudi (HPU) via Optimum Habana."""

from __future__ import annotations

import logging
import math
import os
import sys
from dataclasses import dataclass, field
from itertools import chain
from typing import Optional

import datasets
import evaluate
import torch
import transformers
from datasets import load_dataset
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoTokenizer,
    HfArgumentParser,
    default_data_collator,
)
from transformers.testing_utils import CaptureLogger
from transformers.trainer_utils import get_last_checkpoint
from transformers.utils import check_min_version, send_example_telemetry
from transformers.utils.versions import require_version

from optimum.habana import GaudiConfig, GaudiTrainer, GaudiTrainingArguments
from optimum.habana.transformers.modeling_utils import adapt_transformers_to_gaudi
from optimum.habana.utils import set_seed

try:
    from optimum.habana.utils import check_optimum_habana_min_version
except ImportError:

    def check_optimum_habana_min_version(*_a, **_kw):
        return ()


logger = logging.getLogger(__name__)

check_min_version("4.40.0")
try:
    check_optimum_habana_min_version("1.16.0")
except Exception:
    logger.warning("Could not verify optimum-habana minimum version; continuing.")

require_version("datasets>=2.14.0", "To fix: pip install -r requirements-gaudi.txt")

adapt_transformers_to_gaudi()


@dataclass
class ModelArguments:
    model_name_or_path: str = field(
        metadata={"help": "Hugging Face model checkpoint to initialize weights (causal LM)."},
    )
    config_name: Optional[str] = field(
        default=None,
        metadata={"help": "Pretrained config name or path if different from the model."},
    )
    tokenizer_name: Optional[str] = field(
        default=None,
        metadata={"help": "Pretrained tokenizer name or path if different from the model."},
    )
    cache_dir: Optional[str] = field(default=None, metadata={"help": "Where to store pretrained models and datasets."})
    use_fast_tokenizer: bool = field(default=True, metadata={"help": "Whether to use a fast tokenizer."})
    model_revision: str = field(default="main", metadata={"help": "Model revision on the Hub."})
    token: Optional[str] = field(
        default=None,
        metadata={"help": "Hugging Face token (or set HF_TOKEN in the environment)."},
    )
    trust_remote_code: bool = field(
        default=False, metadata={"help": "Whether to trust remote code for custom models."}
    )
    torch_dtype: Optional[str] = field(
        default=None,
        metadata={
            "help": "Load dtype: auto, bfloat16, float16, float32",
            "choices": ["auto", "bfloat16", "float16", "float32"],
        },
    )
    use_cache: bool = field(
        default=True,
        metadata={"help": "Model use_cache (disabled when gradient_checkpointing is on)."},
    )


@dataclass
class DataTrainingArguments:
    dataset_name: Optional[str] = field(
        default=None,
        metadata={"help": "Dataset name from the Hugging Face Datasets hub."},
    )
    dataset_config_name: Optional[str] = field(
        default=None,
        metadata={"help": "Dataset configuration name (e.g. wikitext-2-raw-v1)."},
    )
    train_file: Optional[str] = field(
        default=None, metadata={"help": "Training file path (txt, csv, or json)."}
    )
    validation_file: Optional[str] = field(
        default=None, metadata={"help": "Optional validation file path."}
    )
    max_train_samples: Optional[int] = field(default=None, metadata={"help": "Truncate training set for debugging."})
    max_eval_samples: Optional[int] = field(default=None, metadata={"help": "Truncate evaluation set."})
    block_size: Optional[int] = field(
        default=None,
        metadata={"help": "Sequence length after tokenization (defaults to a safe bound from the model)."},
    )
    overwrite_cache: bool = field(default=False, metadata={"help": "Overwrite cached preprocessing."})
    validation_split_percentage: int = field(
        default=5,
        metadata={"help": "If no validation split exists, percentage of train used for validation."},
    )
    preprocessing_num_workers: Optional[int] = field(
        default=None,
        metadata={"help": "Number of processes for datasets.map (None = library default)."},
    )
    keep_linebreaks: bool = field(default=True, metadata={"help": "Keep line breaks when loading txt files."})
    save_last_ckpt: bool = field(default=True, metadata={"help": "Save a checkpoint at the end of training."})

    def __post_init__(self):
        if self.dataset_name is None and self.train_file is None:
            raise ValueError("Provide either --dataset_name or --train_file.")
        if self.train_file is not None:
            ext = self.train_file.split(".")[-1]
            if ext not in ("csv", "json", "txt"):
                raise ValueError("train_file must be .csv, .json, or .txt")
        if self.validation_file is not None:
            ext = self.validation_file.split(".")[-1]
            if ext not in ("csv", "json", "txt"):
                raise ValueError("validation_file must be .csv, .json, or .txt")


def main():
    parser = HfArgumentParser((ModelArguments, DataTrainingArguments, GaudiTrainingArguments))
    if len(sys.argv) == 2 and sys.argv[1].endswith(".json"):
        model_args, data_args, training_args = parser.parse_json_file(json_file=os.path.abspath(sys.argv[1]))
    else:
        model_args, data_args, training_args = parser.parse_args_into_dataclasses()

    send_example_telemetry("train_clm", model_args, data_args)

    if model_args.token is None and os.environ.get("HF_TOKEN"):
        model_args.token = os.environ.get("HF_TOKEN")

    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        handlers=[logging.StreamHandler(sys.stdout)],
    )
    if training_args.should_log:
        transformers.utils.logging.set_verbosity_info()

    log_level = training_args.get_process_log_level()
    logger.setLevel(log_level)
    datasets.utils.logging.set_verbosity(log_level)
    transformers.utils.logging.set_verbosity(log_level)
    transformers.utils.logging.enable_default_handler()
    transformers.utils.logging.enable_explicit_format()

    gaudi_config = GaudiConfig.from_pretrained(
        training_args.gaudi_config_name,
        cache_dir=model_args.cache_dir,
        revision=model_args.model_revision,
        token=model_args.token,
    )

    mixed_precision = training_args.bf16 or getattr(gaudi_config, "use_torch_autocast", False)
    logger.warning(
        "Process rank: %s, device: %s, distributed: %s, mixed-precision: %s",
        training_args.local_rank,
        training_args.device,
        training_args.parallel_mode.value == "distributed",
        mixed_precision,
    )
    logger.info("Training/evaluation parameters %s", training_args)

    last_checkpoint = None
    if os.path.isdir(training_args.output_dir) and training_args.do_train and not training_args.overwrite_output_dir:
        last_checkpoint = get_last_checkpoint(training_args.output_dir)
        if last_checkpoint is None and len(os.listdir(training_args.output_dir)) > 0:
            raise ValueError(
                f"Output directory ({training_args.output_dir}) is not empty. "
                "Use --overwrite_output_dir or change --output_dir."
            )
        if last_checkpoint is not None and training_args.resume_from_checkpoint is None:
            logger.info(
                "Checkpoint found; resuming from %s. To train from scratch, change --output_dir or use "
                "--overwrite_output_dir.",
                last_checkpoint,
            )

    set_seed(training_args.seed)

    # Datasets
    if data_args.dataset_name is not None:
        raw_datasets = load_dataset(
            data_args.dataset_name,
            data_args.dataset_config_name,
            cache_dir=model_args.cache_dir,
            token=model_args.token,
            trust_remote_code=model_args.trust_remote_code,
        )
        if "validation" not in raw_datasets:
            raw_datasets["validation"] = load_dataset(
                data_args.dataset_name,
                data_args.dataset_config_name,
                split=f"train[:{data_args.validation_split_percentage}%]",
                cache_dir=model_args.cache_dir,
                token=model_args.token,
                trust_remote_code=model_args.trust_remote_code,
            )
            raw_datasets["train"] = load_dataset(
                data_args.dataset_name,
                data_args.dataset_config_name,
                split=f"train[{data_args.validation_split_percentage}%:]",
                cache_dir=model_args.cache_dir,
                token=model_args.token,
                trust_remote_code=model_args.trust_remote_code,
            )
    else:
        data_files = {}
        if data_args.train_file is not None:
            data_files["train"] = data_args.train_file
        if data_args.validation_file is not None:
            data_files["validation"] = data_args.validation_file
        extension = (
            data_args.train_file.split(".")[-1]
            if data_args.train_file is not None
            else data_args.validation_file.split(".")[-1]
        )
        ext = extension
        if ext == "txt":
            ext = "text"
        dataset_kwargs = {}
        if extension == "txt":
            dataset_kwargs["keep_linebreaks"] = data_args.keep_linebreaks
        raw_datasets = load_dataset(
            ext,
            data_files=data_files,
            cache_dir=model_args.cache_dir,
            token=model_args.token,
            **dataset_kwargs,
        )
        if "validation" not in raw_datasets:
            raw_datasets["validation"] = load_dataset(
                ext,
                data_files=data_files,
                split=f"train[:{data_args.validation_split_percentage}%]",
                cache_dir=model_args.cache_dir,
                token=model_args.token,
                **dataset_kwargs,
            )
            raw_datasets["train"] = load_dataset(
                ext,
                data_files=data_files,
                split=f"train[{data_args.validation_split_percentage}%:]",
                cache_dir=model_args.cache_dir,
                token=model_args.token,
                **dataset_kwargs,
            )

    config_kwargs = {
        "cache_dir": model_args.cache_dir,
        "revision": model_args.model_revision,
        "token": model_args.token,
        "trust_remote_code": model_args.trust_remote_code,
        "use_cache": False if training_args.gradient_checkpointing else model_args.use_cache,
    }
    if model_args.config_name:
        config = AutoConfig.from_pretrained(model_args.config_name, **config_kwargs)
    else:
        config = AutoConfig.from_pretrained(model_args.model_name_or_path, **config_kwargs)

    if getattr(config, "model_type", None) == "chatglm":
        config.torch_dtype = torch.bfloat16

    tokenizer_kwargs = {
        "cache_dir": model_args.cache_dir,
        "use_fast": model_args.use_fast_tokenizer,
        "revision": model_args.model_revision,
        "token": model_args.token,
        "trust_remote_code": model_args.trust_remote_code,
    }
    if model_args.tokenizer_name:
        tokenizer = AutoTokenizer.from_pretrained(model_args.tokenizer_name, **tokenizer_kwargs)
    else:
        tokenizer = AutoTokenizer.from_pretrained(model_args.model_name_or_path, **tokenizer_kwargs)

    torch_dtype = model_args.torch_dtype
    if torch_dtype in ("auto", None):
        torch_dtype = getattr(config, "torch_dtype", None)
    else:
        torch_dtype = getattr(torch, torch_dtype)

    model = AutoModelForCausalLM.from_pretrained(
        model_args.model_name_or_path,
        config=config,
        cache_dir=model_args.cache_dir,
        revision=model_args.model_revision,
        token=model_args.token,
        trust_remote_code=model_args.trust_remote_code,
        torch_dtype=torch_dtype,
    )

    embedding_size = model.get_input_embeddings().weight.shape[0]
    if len(tokenizer) > embedding_size:
        model.resize_token_embeddings(len(tokenizer))

    if training_args.do_train:
        column_names = list(raw_datasets["train"].features)
    else:
        column_names = list(raw_datasets["validation"].features)
    text_column_name = "text" if "text" in column_names else column_names[0]

    tok_logger = transformers.utils.logging.get_logger("transformers.tokenization_utils_base")

    def tokenize_function(examples):
        with CaptureLogger(tok_logger) as cl:
            output = tokenizer(examples[text_column_name])
        if "Token indices sequence length is longer than the" in cl.out:
            tok_logger.warning(
                "Ignore the warning above: long sequences are chunked into blocks before the model."
            )
        return output

    with training_args.main_process_first(desc="dataset map tokenization"):
        tokenized_datasets = raw_datasets.map(
            tokenize_function,
            batched=True,
            num_proc=data_args.preprocessing_num_workers,
            remove_columns=column_names,
            load_from_cache_file=not data_args.overwrite_cache,
            desc="Running tokenizer on dataset",
        )

    max_pos_embeddings = getattr(config, "max_position_embeddings", 1024) or 1024

    if data_args.block_size is None:
        block_size = tokenizer.model_max_length
        if block_size > max_pos_embeddings:
            logger.warning(
                "model_max_length is very large (%s); using block_size=%s.",
                tokenizer.model_max_length,
                min(1024, max_pos_embeddings) if max_pos_embeddings > 0 else 1024,
            )
            block_size = min(1024, max_pos_embeddings) if max_pos_embeddings > 0 else 1024
    else:
        if data_args.block_size > tokenizer.model_max_length:
            logger.warning(
                "block_size (%s) > model_max_length (%s); using %s.",
                data_args.block_size,
                tokenizer.model_max_length,
                tokenizer.model_max_length,
            )
        block_size = min(data_args.block_size, tokenizer.model_max_length)

    def group_texts(examples):
        concatenated_examples = {k: list(chain(*examples[k])) for k in examples}
        total_length = len(concatenated_examples[list(examples.keys())[0]])
        total_length = (total_length // block_size) * block_size
        result = {
            k: [t[i : i + block_size] for i in range(0, total_length, block_size)]
            for k, t in concatenated_examples.items()
        }
        result["labels"] = result["input_ids"].copy()
        return result

    with training_args.main_process_first(desc="grouping texts together"):
        lm_datasets = tokenized_datasets.map(
            group_texts,
            batched=True,
            num_proc=data_args.preprocessing_num_workers,
            load_from_cache_file=not data_args.overwrite_cache,
            desc=f"Grouping texts in chunks of {block_size}",
        )

    train_dataset = eval_dataset = None

    def tensor_mapper(x):
        return {i: torch.tensor(x[i], dtype=torch.int32) for i in x}

    if training_args.do_train:
        if "train" not in tokenized_datasets:
            raise ValueError("--do_train requires a train split")
        train_dataset = lm_datasets["train"]
        if training_args.resume_from_checkpoint not in (None, ""):
            train_dataset = train_dataset.map(tensor_mapper)
        if data_args.max_train_samples is not None:
            n = min(len(train_dataset), data_args.max_train_samples)
            train_dataset = train_dataset.select(range(n))

    compute_metrics = None
    preprocess_logits_for_metrics = None
    if training_args.do_eval:
        if "validation" not in tokenized_datasets:
            raise ValueError("--do_eval requires a validation split")
        eval_dataset = lm_datasets["validation"]
        if data_args.max_eval_samples is not None:
            n = min(len(eval_dataset), data_args.max_eval_samples)
            eval_dataset = eval_dataset.select(range(n))

        def preprocess_logits_for_metrics(logits, labels):
            if isinstance(logits, tuple):
                logits = logits[0]
            return logits.argmax(dim=-1)

        metric = evaluate.load("accuracy", cache_dir=model_args.cache_dir)

        def compute_metrics(eval_preds):
            preds, labels = eval_preds
            labels = labels[:, 1:].reshape(-1)
            preds = preds[:, :-1].reshape(-1)
            return metric.compute(predictions=preds, references=labels)

    trainer = GaudiTrainer(
        model=model,
        gaudi_config=gaudi_config,
        args=training_args,
        train_dataset=train_dataset if training_args.do_train else None,
        eval_dataset=eval_dataset if training_args.do_eval else None,
        processing_class=tokenizer,
        data_collator=default_data_collator,
        compute_metrics=compute_metrics,
        preprocess_logits_for_metrics=preprocess_logits_for_metrics,
    )

    if training_args.do_train:
        checkpoint = training_args.resume_from_checkpoint or last_checkpoint
        train_result = trainer.train(resume_from_checkpoint=checkpoint)
        if data_args.save_last_ckpt:
            trainer._save_checkpoint(trainer.model, None)

        metrics = train_result.metrics
        max_train_samples = (
            data_args.max_train_samples if data_args.max_train_samples is not None else len(train_dataset)
        )
        metrics["train_samples"] = min(max_train_samples, len(train_dataset))
        trainer.log_metrics("train", metrics)
        trainer.save_metrics("train", metrics)
        trainer.save_state()

    if training_args.do_eval:
        logger.info("*** Evaluate ***")
        metrics = trainer.evaluate()
        max_eval_samples = (
            data_args.max_eval_samples if data_args.max_eval_samples is not None else len(eval_dataset)
        )
        metrics["eval_samples"] = min(max_eval_samples, len(eval_dataset))
        try:
            metrics["perplexity"] = math.exp(metrics["eval_loss"])
        except OverflowError:
            metrics["perplexity"] = float("inf")
        trainer.log_metrics("eval", metrics)
        trainer.save_metrics("eval", metrics)

    kwargs = {"finetuned_from": model_args.model_name_or_path, "tasks": "text-generation"}
    if data_args.dataset_name:
        kwargs["dataset_tags"] = data_args.dataset_name
        if data_args.dataset_config_name:
            kwargs["dataset_args"] = data_args.dataset_config_name
            kwargs["dataset"] = f"{data_args.dataset_name} {data_args.dataset_config_name}"
        else:
            kwargs["dataset"] = data_args.dataset_name

    if training_args.push_to_hub:
        trainer.push_to_hub(**kwargs)
    else:
        trainer.create_model_card(**kwargs)


if __name__ == "__main__":
    main()
