import torch


class GaussianNoise:

    def __init__(self, sigma=0.01):
        self.sigma = sigma

    def __call__(self, x):

        noise = self.sigma * torch.randn_like(x)

        return x + noise



class Permutation:

    def __init__(self, num_segments=4):
        self.num_segments = num_segments

    def __call__(self, x):

        batch_size, channels, time_length = x.shape

        segment_length = time_length // self.num_segments

        output = x.clone()

        for i in range(batch_size):

            segments = []

            for j in range(self.num_segments):

                start = j * segment_length
                end = (j + 1) * segment_length

                segments.append(x[i, :, start:end])

            order = torch.randperm(self.num_segments)

            permuted = torch.cat(
                [segments[j] for j in order],
                dim=1
            )

            output[i] = permuted

        return output
class TwoViewAugmentation:

    def __init__(self, sigma=0.01, num_segments=4):
        self.noise = GaussianNoise(sigma=sigma)
        self.permutation = Permutation(num_segments=num_segments)

    def __call__(self, x):

        x1 = self.noise(x)
        x2 = self.permutation(x)

        return x1, x2