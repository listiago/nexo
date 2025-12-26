import torch
import torch.nn as nn
from tokenizer import SimpleTokenizer
from model import ImprovedGPT

# ========= CONFIG =========
context_size = 64  # Ajustar para corpus pequeno
embed_dim = 128
num_heads = 8
num_layers = 4  # Começar com 4 camadas para o Passo 5
ff_dim = 4 * embed_dim  # 512
epochs = 50  # Teste rápido do Passo 5
lr = 1e-3  # Learning rate menor para estabilidade

# ========= LOAD DATA =========
with open("data/corpus.txt", "r", encoding="utf-8") as f:
    text = f.read()

tokenizer = SimpleTokenizer()
tokenizer.fit(text)

stoi = tokenizer.word2id
itos = tokenizer.id2word

tokens = tokenizer.encode(text)

# ========= DATASET =========
X, Y = [], []

for i in range(len(tokens) - context_size):
    X.append(tokens[i:i+context_size])
    Y.append(tokens[i+1:i+context_size+1])

X = torch.tensor(X)
Y = torch.tensor(Y)

print(f"Dataset size: {len(X)} samples")
print(f"Model: {num_layers} layers, {num_heads} heads, embed_dim={embed_dim}, context={context_size}")

# ========= MODEL =========
model = ImprovedGPT(
    vocab_size=len(stoi),
    context_size=context_size,
    embed_dim=embed_dim,
    num_heads=num_heads,
    num_layers=num_layers,
    ff_dim=ff_dim
)

loss_fn = nn.CrossEntropyLoss()
opt = torch.optim.Adam(model.parameters(), lr=lr)

# ========= TRAIN =========
for epoch in range(epochs):
    opt.zero_grad()

    logits = model(X)
    loss = loss_fn(logits.view(-1, logits.size(-1)), Y.view(-1))

    loss.backward()
    opt.step()

    if epoch % 50 == 0:
        print(f"Epoch {epoch} | Loss: {loss.item():.4f}")

# ========= SAVE =========
torch.save({
    "model_state": model.state_dict(),
    "stoi": stoi,
    "itos": itos,
    "context": context_size,
    "embed_dim": embed_dim,
    "num_heads": num_heads,
    "num_layers": num_layers,
    "ff_dim": ff_dim
}, "model.pth")

print("✅ Improved GPT com TransformerBlocks treinado (Passo 5)")
