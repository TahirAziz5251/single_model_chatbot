import os
import torch
import logging
from dotenv import load_dotenv
from peft import PeftModel
from prompt import get_prompt
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM


load_dotenv()
hf_token = os.environ.get("HUGGINGFACE_KAY")
MODEL_NAME = os.environ.get("MODEL_NAME")
LORA_OUTPUT_DIR = r"D:\Single_model_Q&A\data\lora-flan-t5-conversational"
# MERGED_DIR = r"D:\Single_model_Q&A\data\flan-t5-lora-merged"

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("Conversation_LLM_Chatbot")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, user_fast=True, trust_remote_code = True, token=hf_token )
base_model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME,torch_dtype=torch.float32,low_cpu_mem_usage=True,trust_remote_code=True, token= hf_token)
model = base_model
model.eval()

logger.info("Model loaded successfully on CPU!")


conversation_history = []
MAX_HISTORY_TURNS = 5


def build_prompt(user_input: str, history: list[str]) -> str:
    return get_prompt(history, user_input)
    

def generate_answer(prompt: str) -> str:
    """Generate an answer using Huggingface LLM model named flan-t5-large """
    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=512
    )

    input_ids = inputs["input_ids"]
    attention_mask = inputs["attention_mask"]
    print(inputs["input_ids"].shape)

    with torch.no_grad():
        outputs = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=256,
            num_beams=4,
            early_stopping=True,
            repetition_penalty=1.1,
            length_penalty=1.0
        )

        logger.info("outputs:")
        logger.info(outputs)

    answer = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return answer
def conversation(user_input: str) -> str:
    """End to End conversational QA Function."""
    prompt = build_prompt(user_input, conversation_history)
    answer = generate_answer(prompt)
    logger.info("answer:")
    logger.info(answer)
    conversation_history.append(f"User: {user_input}")
    conversation_history.append(f"Assistant:{answer}")
    return answer 
