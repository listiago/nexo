# Nexo - GPT do Zero com Transformers

Um projeto de implementação completa de um GPT (Generative Pre-trained Transformer) construído do zero usando PyTorch.

## 🚀 Características

- **Tokenizer personalizado** - Tokenização character-level
- **Multi-Head Attention** - 8 cabeças de atenção paralelas
- **Transformer Blocks** - Stack de 4 camadas completas
- **Arquitetura completa** - FeedForward, Residual Connections, LayerNorm
- **Geração de texto** - Com suporte a temperatura e sampling avançado
- **Treinamento** - Next-token prediction com dataset customizável

## 📁 Estrutura do Projeto

```
nexo/
├── model.py          # Arquitetura ImprovedGPT com TransformerBlocks
├── train.py          # Script de treinamento
├── chat.py           # Interface de chat interativo
├── tokenizer.py      # Tokenizer character-level
├── visualizar_atencao.py  # Visualização da atenção (placeholder)
├── data/
│   └── corpus.txt    # Dataset de treinamento
└── README.md         # Esta documentação
```

## 🛠️ Instalação

```bash
# Instalar dependências
pip install torch numpy matplotlib

# Para desenvolvimento
pip install jupyter notebook
```

## 🎯 Uso

### Treinamento
```bash
python train.py
```

### Chat Interativo
```bash
python chat.py
```

### Visualização
```bash
python visualizar_atencao.py
```

## 🏗️ Arquitetura

### ImprovedGPT
- **Embeddings**: Token + Positional (learned)
- **Stack**: 4 TransformerBlocks
- **Cada bloco**:
  - MultiHeadAttention (8 heads) + Residual + LayerNorm
  - FeedForward (4x embed_dim) + Residual + LayerNorm
- **Saída**: Linear projection para vocabulário

### Hiperparâmetros
- `embed_dim`: 128
- `num_heads`: 8
- `num_layers`: 4
- `context_size`: 64
- `ff_dim`: 512

## 📊 Evolução do Projeto

1. **MiniGPT** - Single-head attention, 1 camada
2. **ImprovedGPT** - Multi-head attention, TransformerBlocks completos
3. **Próximos passos** - Context window maior, corpus expandido, fine-tuning

## 🤝 Contribuição

Contribuições são bem-vindas! Abra issues e pull requests.

## 📄 Licença

Este projeto é open source e está sob a licença MIT.

## 🙏 Agradecimentos

Inspirado no paper "Attention is All You Need" e implementações como GPT-2/GPT-3.
