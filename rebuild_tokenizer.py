# rebuild_tokenizer.py

from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained("distilgpt2")

tok.pad_token = tok.eos_token

tok.save_pretrained("model/therapy_dialogpt_final")

print("Tokenizer rebuilt successfully")