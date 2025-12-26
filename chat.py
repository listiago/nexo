import torch
import torch.nn.functional as F
from model import ImprovedGPT

checkpoint = torch.load("model.pth")

stoi = checkpoint["stoi"]
itos = checkpoint["itos"]
context = checkpoint["context"]
embed_dim = checkpoint["embed_dim"]
num_heads = checkpoint.get("num_heads", 8)
num_layers = checkpoint.get("num_layers", 6)
ff_dim = checkpoint.get("ff_dim", 4 * embed_dim)

model = ImprovedGPT(
    vocab_size=len(stoi),
    context_size=context,
    embed_dim=embed_dim,
    num_heads=num_heads,
    num_layers=num_layers,
    ff_dim=ff_dim
)

# Ajustar context se for maior que o suportado
if context > len(stoi) * 2:  # Heurística simples
    context = min(context, 128)  # Limitar para evitar problemas

model.load_state_dict(checkpoint["model_state"])
model.eval()

EOS = stoi["<eos>"]

def generate(prompt, max_tokens=100, temperature=1.0, top_k=None, top_p=1.0):
    tokens = [stoi[c] for c in prompt if c in stoi]

    for _ in range(max_tokens):
        x = torch.tensor(tokens[-context:]).unsqueeze(0)

        with torch.no_grad():
            logits = model(x)[0, -1]

            # Temperature
            if temperature != 1.0:
                logits = logits / temperature

            # Top-k sampling
            if top_k is not None:
                top_k_logits, top_k_indices = torch.topk(logits, top_k)
                logits = torch.full_like(logits, float('-inf'))
                logits[top_k_indices] = top_k_logits

            # Top-p (nucleus) sampling
            if top_p < 1.0:
                sorted_logits, sorted_indices = torch.sort(logits, descending=True)
                sorted_probs = F.softmax(sorted_logits, dim=-1)
                cumulative_probs = torch.cumsum(sorted_probs, dim=-1)

                # Remove tokens with cumulative prob > top_p
                sorted_logits[cumulative_probs > top_p] = float('-inf')

                # Reorder back
                logits = torch.full_like(logits, float('-inf'))
                logits[sorted_indices] = sorted_logits

            probs = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, 1).item()

        if next_token == EOS:
            break

        tokens.append(next_token)

    return "".join(itos[t] for t in tokens)

print("🤖 Improved GPT com TransformerBlocks (Passo 5)")
print(f"Arquitetura: {num_layers} camadas, {num_heads} cabeças, context={context}")
print("Parâmetros: temperatura=0.8 (sem top-k/top-p por limitação do vocabulário)")

while True:
    user = input("\nVocê: ")
    if user.lower() == "sair":
        break
    response = generate(user, temperature=0.8)  # Sem top-k/top-p por enquanto
    print("IA:", response)
