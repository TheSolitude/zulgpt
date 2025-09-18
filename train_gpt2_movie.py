import os
import json
from datasets import load_dataset, Dataset
from transformers import GPT2Tokenizer, GPT2LMHeadModel, Trainer, TrainingArguments, DataCollatorForLanguageModeling
import torch

data_path = "data/movie_dialog_pairs.jsonl"
model_name = "gpt2"
output_dir = "gpt2-movie-finetuned"

def preprocess(example):
    # Concatenate prompt and response for language modeling
    text = f"<|user|> {example['prompt']} <|assistant|> {example['response']}"
    return {"text": text}

def main():
    # Load data
    with open(data_path, encoding="utf-8") as f:
        data = [json.loads(line) for line in f]
    # Use only a small subset for quick training/testing
    subset_size = 100
    data = data[:subset_size]
    dataset = Dataset.from_list(data)
    dataset = dataset.map(preprocess)

    # Load tokenizer and model
    tokenizer = GPT2Tokenizer.from_pretrained(model_name)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.add_special_tokens({'pad_token': '<|pad|>', 'additional_special_tokens': ['<|user|>', '<|assistant|>']})
    model = GPT2LMHeadModel.from_pretrained(model_name)
    model.resize_token_embeddings(len(tokenizer))

    # Tokenize
    def tokenize_function(examples):
        return tokenizer(examples["text"], truncation=True, max_length=256, padding="max_length")
    tokenized_dataset = dataset.map(tokenize_function, batched=True)

    # Training arguments
    training_args = TrainingArguments(
        output_dir=output_dir,
        overwrite_output_dir=True,
        num_train_epochs=1,
        per_device_train_batch_size=2,
        max_steps=10,
        save_steps=5,
        save_total_limit=2,
        prediction_loss_only=True,
        logging_steps=1,
        fp16=torch.cuda.is_available(),
        report_to=[],
    )

    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer, mlm=False
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_dataset,
        data_collator=data_collator,
    )

    trainer.train()
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    print(f"Model and tokenizer saved to {output_dir}")

if __name__ == "__main__":
    main()
