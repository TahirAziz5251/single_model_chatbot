import os
import torch
from peft import PeftModel
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from dotenv import load_dotenv

load_dotenv()


MODEL_NAME = os.environ.get("MODEL_NAME")
LORA_OUTPUT_DIR = r"D:\Single_model_Q&A\data\lora-flan-t5-conversational"
MERGED_DIR = r"D:\Single_model_Q&A\data\flan-t5-lora-merged"


tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
base_model = AutoModelForSeq2SeqLM.from_pretrained(
    MODEL_NAME,
    # use_fast=True,
    torch_dtype=torch.float16,
    trust_remote_code=True
)

model = PeftModel.from_pretrained(
    base_model,
    LORA_OUTPUT_DIR
)

model = model.merge_and_unload()

model.save_pretrained(MERGED_DIR)
tokenizer.save_pretrained(MERGED_DIR)

print("Merged model saved to:", MERGED_DIR)