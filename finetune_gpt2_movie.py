import os
from datasets import load_dataset, Dataset
from transformers import GPT2Tokenizer, GPT2LMHeadModel, Trainer, TrainingArguments, DataCollatorForLanguageModeling
import torch

# Paths
jsonl_path = "data/movie_dialog_pairs.jsonl"
model_name = "gpt2"
output_dir = "gpt2-movie-finetuned"

def preprocess(example, tokenizer, max_length=128):
    prompt = example["prompt"]
    response = example["response"]
    text = prompt + "\nAI: " + response
    encodings = tokenizer(text, truncation=True, max_length=max_length, padding="max_length")
    encodings["labels"] = encodings["input_ids"]
    return encodings

def main():
    tokenizer = GPT2Tokenizer.from_pretrained(model_name)
    tokenizer.pad_token = tokenizer.eos_token
    # Load dataset
    dataset = load_dataset("json", data_files=jsonl_path, split="train")
    # Preprocess
    dataset = dataset.map(lambda x: preprocess(x, tokenizer), batched=False)
    # Model
    model = GPT2LMHeadModel.from_pretrained(model_name)
    model.resize_token_embeddings(len(tokenizer))
    # Training args
    training_args = TrainingArguments(
        output_dir=output_dir,
        overwrite_output_dir=True,
        num_train_epochs=1,
        per_device_train_batch_size=2,
        save_steps=5000,
        save_total_limit=2,
        prediction_loss_only=True,
        logging_steps=100,
        fp16=torch.cuda.is_available(),
        report_to=[],
    )
    data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        data_collator=data_collator,
    )
    trainer.train()
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)
    print(f"Model and tokenizer saved to {output_dir}")

if __name__ == "__main__":
    main()
