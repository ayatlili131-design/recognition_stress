import torch
import torch.nn as nn
import torch.nn.functional as F


class NTXentLoss(nn.Module):

    def __init__(self, temperature=0.5):
        super().__init__()

        self.temperature = temperature

    def forward(self, z1, z2):

        # ------------------------------------------------
        # 1. Normalize the embeddings
        # ------------------------------------------------

        z1 = F.normalize(z1, p=2, dim=1)
        z2 = F.normalize(z2, p=2, dim=1)

        # ------------------------------------------------
        # 2. Combine the two views
        # ------------------------------------------------

        z = torch.cat([z1, z2], dim=0)

        # ------------------------------------------------
        # 3. Compute all pairwise cosine similarities
        # ------------------------------------------------

        similarity = torch.matmul(z, z.T)

        # ------------------------------------------------
        # 4. Scale similarities with temperature
        # ------------------------------------------------

        similarity = similarity / self.temperature

        # ------------------------------------------------
        # 5. Remove self-similarities
        # ------------------------------------------------

        batch_size = z1.shape[0]

        mask = torch.eye(
            2 * batch_size,
            dtype=torch.bool,
            device=z.device
        )

        similarity = similarity.masked_fill(mask, -float("inf"))

        # ------------------------------------------------
        # 6. Create positive-pair labels
        # ------------------------------------------------

        labels = torch.arange(
            2 * batch_size,
            device=z.device
        )

        labels = (labels + batch_size) % (2 * batch_size)

        # ------------------------------------------------
        # 7. Cross-entropy loss
        # ------------------------------------------------

        loss = F.cross_entropy(similarity, labels)

        return loss