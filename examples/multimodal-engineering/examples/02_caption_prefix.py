"""Show image-prefix caption training on four fixed feature vectors."""
import torch
from torch import nn
from torch.nn import functional as F

torch.manual_seed(23)
torch.set_num_threads(1)

# A fixed input stands in for a frozen vision encoder in this toy task.
features = torch.tensor([
    [1., 0., 1., 0.], [1., 0., 0., 1.],
    [0., 1., 1., 0.], [0., 1., 0., 1.],
])
vocabulary = ("<eos>", "左上", "右下", "裂口", "压痕", "明显", "<pad>")
eos_id, pad_id = 0, 6
captions = torch.tensor([
    [1, 3, eos_id, pad_id], [1, 4, 5, eos_id],
    [2, 3, eos_id, pad_id], [2, 4, 5, eos_id],
])
prefix_size, width = 2, 24


class CaptionModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.map_image = nn.Sequential(nn.Linear(4, width), nn.Tanh(),
                                       nn.Linear(width, prefix_size * width))
        self.words = nn.Embedding(len(vocabulary), width)
        self.position = nn.Embedding(prefix_size + captions.size(1), width)
        self.block = nn.TransformerEncoderLayer(
            d_model=width, nhead=4, dim_feedforward=48, dropout=0, batch_first=True,
        )
        self.output = nn.Linear(width, len(vocabulary))

    def forward(self, image, previous_tokens):
        prefix = self.map_image(image).reshape(-1, prefix_size, width)
        sequence = torch.cat((prefix, self.words(previous_tokens)), dim=1)
        length = sequence.size(1)
        causal = torch.ones(length, length, dtype=torch.bool).triu(diagonal=1)
        hidden = self.block(sequence + self.position(torch.arange(length)), src_mask=causal)
        return self.output(hidden)


model = CaptionModel()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
for _ in range(120):
    # The last prefix position predicts the first real caption token.
    logits = model(features, captions[:, :-1])[:, prefix_size - 1:]
    loss = F.cross_entropy(
        logits.reshape(-1, len(vocabulary)), captions.flatten(), ignore_index=pad_id,
    )
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

model.eval()
with torch.no_grad():
    # Changing future caption inputs cannot change the first prediction.
    first = model(features, captions[:, :-1])[:, prefix_size - 1]
    changed = model(features, captions[:, :-1].flip(0))[:, prefix_size - 1]
    torch.testing.assert_close(first, changed)

    aligned = model(features, captions[:, :-1])[:, prefix_size - 1:]
    valid = captions != pad_id
    masked_loss = F.cross_entropy(
        aligned.flatten(0, 1), captions.flatten(), ignore_index=pad_id,
    )
    torch.testing.assert_close(masked_loss, F.cross_entropy(aligned[valid], captions[valid]))
    assert int(valid.sum()) == 14 and int((captions[valid] == eos_id).sum()) == 4

    for image, target in zip(features, captions):
        generated = torch.empty((1, 0), dtype=torch.long)
        for _ in range(captions.size(1)):
            chosen = model(image.unsqueeze(0), generated)[:, -1:].argmax(-1)
            generated = torch.cat((generated, chosen), dim=1)
            if chosen.item() == eos_id:
                break

        assert torch.equal(generated[0], target[target != pad_id])
        assert generated[0, -1].item() == eos_id
        print(" ".join(vocabulary[token] for token in generated[0].tolist()))
    print("验证通过：未来输入被遮罩，跳过补齐位置计损失，四条变长图注均在结束符停止。")
