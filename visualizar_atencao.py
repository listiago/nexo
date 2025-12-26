import torch
import matplotlib.pyplot as plt
from model import MiniGPT

# ===== LOAD =====
checkpoint = torch.load("model.pth")

stoi = checkpoint["stoi"]
itos = checkpoint["itos"]
context = checkpoint["context"]

model = MiniGPT(len(stoi), context=context)
model.load_state_dict(checkpoint["model_state"])
model.eval()

# ===== TEXTO DE TESTE =====
text = "A internet conecta pessoas"
tokens = [stoi[c] for c in text if c in stoi]
x = torch.tensor(tokens).unsqueeze(0)

# ===== FORWARD COM ATENÇÃO =====
with torch.no_grad():
    logits, attention = model(x, return_attention=True)

# ===== ATENÇÃO (remover batch) =====
att = attention[0].numpy()

labels = [itos[t] for t in tokens]

# ===== VISUALIZAÇÃO =====
plt.figure(figsize=(8, 6))
plt.imshow(att, cmap="viridis")
plt.colorbar()

plt.xticks(range(len(labels)), labels)
plt.yticks(range(len(labels)), labels)

plt.xlabel("Token observado")
plt.ylabel("Token que está olhando")

plt.title("Matriz de Self-Attention")
plt.show()
