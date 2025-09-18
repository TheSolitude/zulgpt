import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer

def main():
    print("Loading fine-tuned GPT-2 model (movie dialog style)...")
    model_dir = "gpt2-movie-finetuned"
    tokenizer = GPT2Tokenizer.from_pretrained(model_dir)
    model = GPT2LMHeadModel.from_pretrained(model_dir)
    model.eval()
    if torch.cuda.is_available():
        model = model.to("cuda")
        print("Using GPU acceleration.")
    else:
        print("Using CPU.")

    print("\nType 'exit' to quit.")
    chat_history = []
    import json
    import os
    feedback_data = []
    feedback_file = "gpt2_feedback.jsonl"
    encouragement_keywords = ["good job", "well done", "proud", "congrats", "awesome", "great work"]
    discouragement_keywords = ["bad", "disappoint", "fail", "not good", "terrible", "awful"]
    logic_rules = [
        (lambda x: "who are you" in x.lower(), "I'm your helpful AI assistant!"),
        (lambda x: "what is your name" in x.lower(), "I'm GPT-2, running locally just for you.")
    ]
    def save_feedback(entry):
        with open(feedback_file, "a") as f:
            f.write(json.dumps(entry) + "\n")

    while True:
        user_input = input("You: ")
        if user_input.strip().lower() == "exit":
            break

        # Encouragement/Discouragement system
        if any(word in user_input.lower() for word in encouragement_keywords):
            print("AI: Thank you! I appreciate your encouragement.")
            chat_history.append(user_input)
            chat_history.append("Thank you! I appreciate your encouragement.")
            save_feedback({"user": user_input, "ai": "Thank you! I appreciate your encouragement.", "feedback": "good"})
            continue
        if any(word in user_input.lower() for word in discouragement_keywords):
            print("AI: I'm sorry to hear that. I'll try to do better!")
            chat_history.append(user_input)
            chat_history.append("I'm sorry to hear that. I'll try to do better!")
            save_feedback({"user": user_input, "ai": "I'm sorry to hear that. I'll try to do better!", "feedback": "bad"})
            continue

        # Custom logic rules
        matched = False
        for rule, reply in logic_rules:
            if rule(user_input):
                print(f"AI: {reply}")
                chat_history.append(user_input)
                chat_history.append(reply)
                save_feedback({"user": user_input, "ai": reply, "feedback": None})
                matched = True
                break
        if matched:
            continue

        chat_history.append(user_input)
        input_text = "\n".join(chat_history) + "\nAI:"
        input_ids = tokenizer.encode(input_text, return_tensors="pt")
        attention_mask = torch.ones_like(input_ids)
        if torch.cuda.is_available():
            input_ids = input_ids.to("cuda")
            attention_mask = attention_mask.to("cuda")
        with torch.no_grad():
            output = model.generate(
                input_ids,
                attention_mask=attention_mask,
                max_length=input_ids.shape[1] + 50,
                pad_token_id=tokenizer.eos_token_id,
                do_sample=True,
                top_k=50,
                top_p=0.95,
                temperature=0.8,
                num_return_sequences=1,
                repetition_penalty=1.2,
                no_repeat_ngram_size=3
            )
        response = tokenizer.decode(output[0][input_ids.shape[1]:], skip_special_tokens=True)
        print(f"AI: {response.strip()}")
        chat_history.append(response.strip())

        # Ask for feedback
        while True:
            feedback = input("Rate this response as (g)ood/(b)ad/(enter to skip): ").strip().lower()
            if feedback in ("g", "b", "", "good", "bad"):
                break
            print("Please enter 'g' for good, 'b' for bad, or just press Enter to skip.")
        feedback_label = None
        if feedback in ("g", "good"):
            feedback_label = "good"
        elif feedback in ("b", "bad"):
            feedback_label = "bad"
        save_feedback({"user": user_input, "ai": response.strip(), "feedback": feedback_label})

if __name__ == "__main__":
    main()
