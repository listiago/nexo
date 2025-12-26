class SimpleTokenizer:
    def __init__(self):
        self.word2id = {}
        self.id2word = {}

    def fit(self, text):
        vocab = sorted(set(text))
        vocab.append("<eos>")

        self.word2id = {ch: i for i, ch in enumerate(vocab)}
        self.id2word = {i: ch for ch, i in self.word2id.items()}

    def encode(self, text):
        return [self.word2id[c] for c in text] + [self.word2id["<eos>"]]

    def decode(self, tokens):
        return "".join(self.id2word[t] for t in tokens)
