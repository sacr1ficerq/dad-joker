from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

assert torch.cuda.is_available()

DEVICE = torch.device("cuda:0")
MAX_LENGTH = 500


def generate(model: AutoModelForCausalLM, tokenizer: AutoTokenizer, txt: str):
    batch = tokenizer(txt, return_tensors="pt").to(DEVICE)
    outputs = model.generate(**batch, max_length=120)
    return tokenizer.decode(outputs[0], skip_special_tokens=True)


if __name__ == '__main__':
    MODEL = "Qwen/Qwen3-4B"

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL,
        device_map="auto"
    )

    model = AutoModelForCausalLM.from_pretrained(
        MODEL,
        device_map="auto",
        dtype=torch.bfloat16
    ).to(DEVICE)

    txt = "заходит русский, немец и американец в бар"
    print(generate(model, tokenizer, txt))

