"""학습할 때만 쓰는 증강. x는 (B, L, 96). 좌우 반전은 넣지 않는다."""
import math

import torch


def augment(x, scale=0.1, degrees=8.0, noise=0.01, speed=0.15):
    B, L, D = x.shape
    xy = x.reshape(B, L, D // 2, 2)
    angle = (torch.rand(B, device=x.device) * 2 - 1) * math.radians(degrees)
    cos, sin = angle.cos(), angle.sin()
    rot = torch.stack([cos, -sin, sin, cos], dim=1).reshape(B, 2, 2)
    size = 1 + (torch.rand(B, 1, 1, 1, device=x.device) * 2 - 1) * scale
    flat = (torch.einsum("bljk,bik->blji", xy, rot) * size).reshape(B, L, D)
    # 속도: 가운데를 중심으로 시간 축을 늘이거나 줄인다 (범위 밖은 끝 프레임을 반복)
    rate = 1 + (torch.rand(B, 1, device=x.device) * 2 - 1) * speed
    mid = (L - 1) / 2
    pos = ((torch.arange(L, device=x.device) - mid) * rate + mid).clamp(0, L - 1)
    low = pos.floor().long()
    high = (low + 1).clamp(max=L - 1)

    def take(i):
        return flat.gather(1, i[..., None].expand(-1, -1, D))

    out = torch.lerp(take(low), take(high), (pos - low)[..., None])
    return out + torch.randn_like(out) * noise
