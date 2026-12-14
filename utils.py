import numpy as np
import torch
from stable_pretraining import data as dt
from lightning.pytorch.callbacks import Callback

def get_img_preprocessor(source: str, target: str, img_size: int = 224):
    imagenet_stats = dt.dataset_stats.ImageNet
    to_image = dt.transforms.ToImage(**imagenet_stats, source=source, target=target)
    resize = dt.transforms.Resize(img_size, source=source, target=target)
    return dt.transforms.Compose(to_image, resize)


class ZScoreNormalizer:
    """Picklable z-score normalizer — uses a class instead of a closure so it
    survives pickle when DataLoader workers are spawned (required by LanceDataset)."""

    def __init__(self, mean, std):
        self.mean = mean
        self.std = std

    def __call__(self, x):
        return ((x - self.mean) / self.std).float()


def get_column_normalizer(dataset, source: str, target: str):
    """Get normalizer for a specific column in the dataset."""
    col_data = dataset.get_col_data(source)
    data = torch.from_numpy(np.array(col_data))
    data = data[~torch.isnan(data).any(dim=1)]
    mean = data.mean(0, keepdim=True).clone()
    std = data.std(0, keepdim=True).clone()
    return dt.transforms.WrapTorchTransform(ZScoreNormalizer(mean, std), source=source, target=target)

class SyntheticWorldModelDataset(torch.utils.data.Dataset):
    """Deterministic synthetic trajectory dataset for dry runs when real data is unavailable."""

    def __init__(
        self,
        num_samples: int = 256,
        num_steps: int = 4,
        img_size: int = 224,
        action_dim: int = 10,
        discrete: bool = False,
        seed: int = 0,
    ):
        super().__init__()
        self.num_samples = num_samples
        self.num_steps = num_steps
        self.img_size = img_size
        self.action_dim = action_dim
        self.discrete = discrete
        self.seed = seed

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        gen = torch.Generator().manual_seed(self.seed + idx)
        if self.discrete:
            actions = torch.randint(
                0, self.action_dim, (self.num_steps,), generator=gen
            )
        else:
            actions = torch.randn(self.num_steps, self.action_dim, generator=gen)

        # Generate smooth transitions where pixels[t+1] depends on pixels[t] and action[t]
        pixels = torch.zeros(
            self.num_steps, 3, self.img_size, self.img_size, dtype=torch.float32
        )
        base = torch.randn(3, self.img_size, self.img_size, generator=gen) * 0.5
        pixels[0] = base
        for t in range(self.num_steps - 1):
            if self.discrete:
                delta = (actions[t].float() / max(self.action_dim, 1)) - 0.5
            else:
                delta = actions[t].mean() * 0.1
            noise = torch.randn(3, self.img_size, self.img_size, generator=gen) * 0.05
            pixels[t + 1] = pixels[t] + delta + noise

        return {"pixels": pixels, "action": actions}


class SaveCkptCallback(Callback):
    """Callback to save model checkpoint after each epoch using save_pretrained."""

    def __init__(self, run_name, cfg, epoch_interval: int = 1):
        super().__init__()
        self.run_name = run_name
        self.cfg = cfg
        self.epoch_interval = epoch_interval

    def on_train_epoch_end(self, trainer, pl_module):
        super().on_train_epoch_end(trainer, pl_module)

        if trainer.is_global_zero:
            if (trainer.current_epoch + 1) % self.epoch_interval == 0:
                self._save(pl_module.model, trainer.current_epoch + 1)

            if (trainer.current_epoch + 1) == trainer.max_epochs:
                self._save(pl_module.model, trainer.current_epoch + 1)

    def _save(self, model, epoch):
        from stable_worldmodel.wm.utils import save_pretrained
        save_pretrained(
            model,
            run_name=self.run_name,
            config=self.cfg,
            filename=f'weights_epoch_{epoch}.pt',
        )