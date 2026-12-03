# Modelos B y C: Transformer encoder-decoder desde cero ("Attention Is All You Need")
# Los dos modelos usan esta misma clase, solo cambian d_model, num_heads, d_ff y num_layers:
#   B (compacto): d_model=128, num_heads=4, d_ff=512,  num_layers=2
#   C (base):     d_model=512, num_heads=8, d_ff=2048, num_layers=6
# Todo es batch_first=True: los tensores son [B, L, d_model].
#   encoder: self-attention multi-cabeza (solo se enmascara el padding)
#   decoder: self-attention enmascarada (causal + padding) y cross-attention sobre la salida del encoder
# La interfaz es la misma que la del Modelo A (forward, translate), para reutilizar el mismo código de entrenamiento.
import math
import torch
from torch import nn
import torch.nn.functional as F

MAX_SEQ_LEN = 128


class PositionalEmbedding(nn.Module):
    def __init__(self, d_model, max_seq_len=MAX_SEQ_LEN):
        super().__init__()
        pe = torch.zeros(max_seq_len, d_model)
        token_pos = torch.arange(0, max_seq_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(token_pos * div_term)
        pe[:, 1::2] = torch.cos(token_pos * div_term)
        pe = pe.unsqueeze(0)                                   # (1, max_seq_len, d_model)
        self.register_buffer('pos_embed_matrix', pe)

    def forward(self, x):                                      # x: [B, L, d_model]
        return x + self.pos_embed_matrix[:, :x.size(1), :]     # se suma sobre la dimensión temporal x.size(1)


class PositionFeedForward(nn.Module):
    def __init__(self, d_model, d_ff):
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)

    def forward(self, x):
        return self.linear2(F.relu(self.linear1(x)))


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads):
        super().__init__()
        assert d_model % num_heads == 0, 'd_model debe ser divisible entre num_heads'
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)

    def forward(self, Q, K, V, mask=None):
        # Q: [B, Lq, d_model], K y V: [B, Lk, d_model], mask: broadcastable a [B, heads, Lq, Lk] (True = se puede ver)
        B = Q.size(0)
        Q = self.W_q(Q).view(B, -1, self.num_heads, self.d_k).transpose(1, 2)    # [B, h, Lq, d_k]
        K = self.W_k(K).view(B, -1, self.num_heads, self.d_k).transpose(1, 2)    # [B, h, Lk, d_k]
        V = self.W_v(V).view(B, -1, self.num_heads, self.d_k).transpose(1, 2)    # [B, h, Lk, d_k]
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)      # [B, h, Lq, Lk]
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)
        attention = F.softmax(scores, dim=-1)                                    # alpha_ij por cabeza
        out = torch.matmul(attention, V).transpose(1, 2).contiguous().view(B, -1, self.num_heads * self.d_k)
        return self.W_o(out), attention


class EncoderLayer(nn.Module):
    def __init__(self, d_model, num_heads, d_ff, dropout):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, num_heads)
        self.ffn = PositionFeedForward(d_model, d_ff)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, src_mask):
        a, _ = self.self_attn(x, x, x, src_mask)
        x = self.norm1(x + self.dropout(a))
        return self.norm2(x + self.dropout(self.ffn(x)))


class DecoderLayer(nn.Module):
    def __init__(self, d_model, num_heads, d_ff, dropout):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, num_heads)
        self.cross_attn = MultiHeadAttention(d_model, num_heads)
        self.ffn = PositionFeedForward(d_model, d_ff)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, enc_output, tgt_mask, src_mask):
        a, _ = self.self_attn(x, x, x, tgt_mask)
        x = self.norm1(x + self.dropout(a))
        c, cross = self.cross_attn(x, enc_output, enc_output, src_mask)          # cross: [B, h, T, L]
        x = self.norm2(x + self.dropout(c))
        return self.norm3(x + self.dropout(self.ffn(x))), cross


class Transformer(nn.Module):
    def __init__(self, src_vocab_size, tgt_vocab_size, d_model=128, num_heads=4, d_ff=512, num_layers=2,
                 dropout=0.1, max_len=MAX_SEQ_LEN):
        super().__init__()
        self.d_model = d_model
        self.src_embedding = nn.Embedding(src_vocab_size, d_model, padding_idx=0)
        self.tgt_embedding = nn.Embedding(tgt_vocab_size, d_model, padding_idx=0)
        self.pos_embedding = PositionalEmbedding(d_model, max_len)
        self.dropout = nn.Dropout(dropout)
        self.encoder_layers = nn.ModuleList([EncoderLayer(d_model, num_heads, d_ff, dropout) for _ in range(num_layers)])
        self.decoder_layers = nn.ModuleList([DecoderLayer(d_model, num_heads, d_ff, dropout) for _ in range(num_layers)])
        self.output_layer = nn.Linear(d_model, tgt_vocab_size)
        self._init_weights()

    def _init_weights(self):
        # Xavier en las capas lineales; embeddings N(0, d_model^-0.5) para que al multiplicar por sqrt(d_model) tengan varianza 1
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
        for emb in (self.src_embedding, self.tgt_embedding):
            nn.init.normal_(emb.weight, mean=0.0, std=self.d_model ** -0.5)
            with torch.no_grad():
                emb.weight[0].zero_()                                            # <pad>

    def encode(self, src, src_mask):
        # src: [B, L] -> [B, L, d_model]
        x = self.src_embedding(src) * math.sqrt(self.d_model)
        x = self.dropout(self.pos_embedding(x))
        for layer in self.encoder_layers:
            x = layer(x, src_mask)
        return x

    def decode(self, tgt, enc_output, src_mask):
        # tgt: [B, T] -> estados [B, T, d_model] y cross-attention de la última capa, promedio de cabezas [B, T, L]
        T = tgt.size(1)
        pad_mask = (tgt != 0).unsqueeze(1).unsqueeze(2)                          # [B, 1, 1, T]
        causal = torch.tril(torch.ones((1, T, T), device=tgt.device)).bool()     # [1, T, T]
        tgt_mask = pad_mask & causal                                             # [B, 1, T, T]
        x = self.tgt_embedding(tgt) * math.sqrt(self.d_model)
        x = self.dropout(self.pos_embedding(x))
        for layer in self.decoder_layers:
            x, cross = layer(x, enc_output, tgt_mask, src_mask)
        return x, cross.mean(dim=1)

    def forward(self, src, lengths, target_input):
        # lengths no se usa (el padding se maneja con máscaras); se deja para tener la misma interfaz que el Modelo A
        src_mask = (src != 0).unsqueeze(1).unsqueeze(2)                          # [B, 1, 1, L]
        enc_output = self.encode(src, src_mask)
        hidden, alphas = self.decode(target_input, enc_output, src_mask)
        return self.output_layer(hidden), alphas                                 # [B, T, V], [B, T, L]

    def translate(self, src, lengths, sos_idx, eos_idx, max_len=80):
        # decodificación greedy: el encoder corre una vez y en cada paso se toma la palabra más probable
        with torch.no_grad():
            src_mask = (src != 0).unsqueeze(1).unsqueeze(2)
            enc_output = self.encode(src, src_mask)
            tgt = torch.full((src.size(0), 1), sos_idx, dtype=torch.long, device=src.device)
            finished = torch.zeros(src.size(0), dtype=torch.bool, device=src.device)
            for _ in range(max_len):
                hidden, alphas = self.decode(tgt, enc_output, src_mask)
                next_word = self.output_layer(hidden[:, -1]).argmax(dim=-1)
                tgt = torch.cat([tgt, next_word.unsqueeze(1)], dim=1)
                finished = finished | (next_word == eos_idx)
                if finished.all():
                    break
        # alphas: cross-attention del último paso; la fila i es la atención con la que se generó la palabra i
        return tgt[:, 1:], alphas                                                # [B, T], [B, T, L]
