import torch
import torch.nn as nn
import os
from transformers import RobertaTokenizer, RobertaModel
from openai import OpenAI

# ---------------- CONSTANTS ----------------
EMOTION_LABELS = [
    "Neutral",
    "Happy",
    "Excited",
    "Sad",
    "Angry",
    "Fear"
]

# ---------------- RoBERTa ----------------
def load_roberta(model_path):
    tokenizer = RobertaTokenizer.from_pretrained(model_path)
    model = RobertaModel.from_pretrained(model_path)
    model.eval()
    return tokenizer, model


# ---------------- GNN ----------------
class EmotionGNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(768, 256)
        self.fc2 = nn.Linear(256, 6)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        return self.fc2(x)


def load_gnn(path):
    model = EmotionGNN()
    model.load_state_dict(torch.load(path, map_location="cpu"))
    model.eval()
    return model


# ---------------- CapsuleNet ----------------
class CapsuleLayer(nn.Module):
    def __init__(self, in_dim, num_caps, cap_dim):
        super().__init__()
        self.W = nn.Parameter(0.1 * torch.randn(num_caps, in_dim, cap_dim))

    def squash(self, s):
        mag = torch.norm(s, dim=-1, keepdim=True)
        return (mag**2 / (1 + mag**2)) * (s / (mag + 1e-8))

    def forward(self, x):
        # x: [B, in_dim]
        u_hat = torch.einsum("bi,kio->bko", x, self.W)  # [B, 6, 8]
        return self.squash(u_hat)


class EmotionCapsNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.caps = CapsuleLayer(6, 6, 8)

    def forward(self, x):
        return self.caps(x)


def load_capsnet(path):
    model = EmotionCapsNet()
    model.load_state_dict(torch.load(path, map_location="cpu"))
    model.eval()
    return model


# ---------------- MAIN ANALYSIS ----------------
def analyze_comments(comments, tokenizer, roberta, gnn, capsnet):
    """
    Returns:
    - final_emotions: list[str]
    - intensity_scores: tensor[N]
    """

    inputs = tokenizer(
        comments,
        return_tensors="pt",
        padding=True,
        truncation=True
    )

    with torch.no_grad():
        # RoBERTa → CLS embeddings
        outputs = roberta(**inputs)
        cls_embeddings = outputs.last_hidden_state[:, 0, :]  # [N, 768]

        # GNN → logits (FINAL LABEL)
        gnn_logits = gnn(cls_embeddings)          # [N, 6]
        preds = gnn_logits.argmax(dim=1)

        # CapsuleNet uses probabilities (stable intensity)
        gnn_probs = torch.softmax(gnn_logits, dim=1)
        caps_out = capsnet(gnn_probs)             # [N, 6, 8]

        confidence = caps_out.norm(dim=-1)        # [N, 6]
        intensity = confidence.max(dim=1).values
        intensity = intensity / (intensity.max() + 1e-6)

    final_emotions = [EMOTION_LABELS[p.item()] for p in preds]

    return final_emotions, intensity


# ---------------- OPENAI RECOMMENDATION MODULE ----------------
def generate_recommendations(emotion_counts, avg_intensity):
    """
    OpenAI is used ONLY for content strategy suggestions.
    """

    client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))

    prompt = f"""
You are a YouTube content strategy expert.

Emotion analysis from video comments:
- Emotion distribution: {emotion_counts}
- Average emotional intensity: {avg_intensity:.2f}

Generate:
1. Audience mood summary
2. Content improvement suggestions
3. Best posting schedule
4. Engagement and moderation tips

Keep it concise and creator-focused.
"""

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.6
    )

    return response.choices[0].message.content
