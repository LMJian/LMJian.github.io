import torch
from torch import nn
from torch.nn import functional as F

torch.manual_seed(11)
torch.set_num_threads(1)

# 四个标签分别表示方块位于图像的四个象限。
images = torch.zeros(4, 1, 8, 8)
for i, (y, x) in enumerate(((0, 0), (0, 4), (4, 0), (4, 4))):
    images[i, 0, y:y + 4, x:x + 4] = 1
labels = torch.arange(4)


class TinyViT(nn.Module):
    def __init__(self):
        super().__init__()
        self.patch = nn.Conv2d(1, 16, kernel_size=4, stride=4)
        self.cls = nn.Parameter(torch.zeros(1, 1, 16))
        self.position = nn.Parameter(torch.randn(1, 5, 16) * 0.02)
        self.encoder = nn.TransformerEncoderLayer(
            d_model=16, nhead=4, dim_feedforward=32, batch_first=True, dropout=0,
        )

    def forward(self, x):
        tokens = self.patch(x).flatten(2).transpose(1, 2)
        tokens = torch.cat((self.cls.expand(x.shape[0], -1, -1), tokens), dim=1)
        return self.encoder(tokens + self.position)[:, 0]


vision = TinyViT()
# 词表只有四条短标签。真实 CLIP 会用文本分词器和 Transformer。
text = nn.Embedding(4, 16)
optimizer = torch.optim.Adam([*vision.parameters(), *text.parameters()], lr=0.01)

for _ in range(150):
    image_vectors = F.normalize(vision(images + torch.randn_like(images) * 0.03), dim=-1)
    text_vectors = F.normalize(text(labels), dim=-1)
    scores = 12 * (image_vectors @ text_vectors.T)
    loss = (F.cross_entropy(scores, labels) + F.cross_entropy(scores.T, labels)) / 2
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

with torch.no_grad():
    test_images = images * 0.8 + torch.randn_like(images) * 0.04
    scores = F.normalize(vision(test_images), dim=-1) @ F.normalize(text(labels), dim=-1).T
    assert torch.equal(scores.argmax(1), labels)
    assert torch.equal(scores.argmax(0), labels)
print("图像补丁数：4，加入 CLS 后为 5。相似度矩阵：", list(scores.shape))
print("合成样本的图找文与文找图均通过")
