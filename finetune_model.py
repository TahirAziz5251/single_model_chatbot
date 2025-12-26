import json
from pathlib import Path 
import torch
import os
from prompt import get_prompt
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
    DataCollatorForSeq2Seq,
    Trainer,
    TrainingArguments
)

from peft import LoraConfig, get_peft_model, TaskType
from dotenv import load_dotenv

load_dotenv()



hf_token = os.environ.get("HUGGINGFACE_KAY")
MODEL_NAME = os.environ.get("MODEL_NAME")
INPUT_FILE = r"D:\Single_model_Q&A\data\train.jsonl" 
OUTPUT_FILE = r"D:\Single_model_Q&A\data\train_lora_full_context.jsonl"  
LORA_OUTPUT_DIR = r"D:\Single_model_Q&A\data\lora-flan-t5-conversational"

MAX_HISTORY_TURNS = 5
MAX_INPUT_LENGTH = 1024
MAX_OUTPUT_LENGTH = 256
BATCH_SIZE = 2
GRAD_ACCUM_STEPS = 8
LEARNING_RATE = 2e-4
EPOCHS = 3

def compile_prompt(history, user_input, answer):
    return get_prompt(history, user_input, answer)


def convert_dataset(input_path, output_path):
    conversation_history = []

    with open(input_path, "r", encoding="utf-8") as fin, \
         open(output_path, "w", encoding="utf-8") as fout:

        for line in fin:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                context = row.get("context", "").strip()
                user_input = row.get("user_input", "").strip()
                output = row.get("output", "").strip()

                if not user_input or not output:
                    continue
                if context:
                    prior_turns = [line for line in context.split("\n") if line.strip()]
                    conversation_history.extend(prior_turns)

          
                entry = compile_prompt(conversation_history, user_input, output)

             
                conversation_history.append(f"User: {user_input}")
                conversation_history.append(f"Assistant: {output}")

                fout.write(json.dumps(entry, ensure_ascii=False) + "\n")

            except json.JSONDecodeError:
                print(f"Skipping invalid line: {line.strip()}")
                continue

    print(f"Conversion complete! LoRA scaffold-aligned dataset saved to: {output_path}")
    return output_path
def finetune_model(dataset_path, MODEL_NAME="google/flan-t5-base"):
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, padding_side="left", token=hf_token)
    tokenizer.pad_token = tokenizer.eos_token
    base_model = AutoModelForSeq2SeqLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.float32,
        device_map=None,
        low_cpu_mem_usage=False,
        token=hf_token
    )
    dataset = load_dataset("json", data_files=dataset_path)
    def tokenize_fn(example):
        model_inputs = tokenizer(
            example["prompt"],
            truncation=True,
            max_length=MAX_INPUT_LENGTH
        )
        with tokenizer.as_target_tokenizer():
            labels = tokenizer(
                example["completion"],
                truncation=True,
                max_length=MAX_OUTPUT_LENGTH
            )
        model_inputs["labels"] = labels["input_ids"]
        return model_inputs
    tokenized_ds = dataset.map(tokenize_fn, remove_columns=dataset["train"].column_names)
    lora_config = LoraConfig(
        task_type=TaskType.SEQ_2_SEQ_LM,
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=["q", "k", "v", "o"]
    )
    model = get_peft_model(base_model, lora_config)
    model.print_trainable_parameters()


    training_args = TrainingArguments(
        output_dir=LORA_OUTPUT_DIR,
        per_device_train_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRAD_ACCUM_STEPS,
        learning_rate=LEARNING_RATE,
        num_train_epochs=EPOCHS,
        fp16=False,
        use_cpu=True,
        dataloader_pin_memory= False,
        do_train=True,
        logging_steps=50,
        save_steps=500,
        save_total_limit=2,
        # evaluation_strategy="epoch",
        report_to="none"
    )
    print(training_args)
    data_collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        model=model
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_ds["train"],
        data_collator=data_collator
    )
    trainer.train()
    model.save_pretrained(LORA_OUTPUT_DIR)
    tokenizer.save_pretrained(LORA_OUTPUT_DIR)
    print(f"LoRA fine-tuning complete! Adapter saved to: {LORA_OUTPUT_DIR}")
if __name__ == "__main__":
    lora_dataset_path = convert_dataset(INPUT_FILE, OUTPUT_FILE)
    finetune_model(lora_dataset_path)
    